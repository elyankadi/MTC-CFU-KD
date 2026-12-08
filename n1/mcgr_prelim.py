"""MCGR preliminary go/no-go evaluation (n1/MCGR_SPEC.md). Exploratory; Stage 2 seeds only.

  python -m n1.mcgr_prelim            (no arguments; refuses without the authorization file)

Seeds 401-405 (alpha 0.5) and 426-430 (alpha 1.0) only. Start states are read (hash-verified)
from the sealed RC-1 S run (Block A M0/A100/B100) and the Stage 2 Block A / C run directories;
nothing is written there. GPU budget: hard cap CAP_S over all items (incl. evaluation); items
run in the frozen priority order and any item that would exceed the cap is recorded as SKIPPED.
"""

import json
import sys
import time
import traceback
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import n1  # noqa: F401
import torch

from src.checkpoint import weights_sha256
from src.config import load_config
from src.data import CIFAR10Local
from src.env import configure_determinism
from src import retrain as rt
from src.retrain import load_retrain_config

from rc1 import integrity, metrics, store
from rc1.registry import Registry, accepted_gate_view, sha256_file

from n1 import mcgr, pga, recovery_baselines as rb
from n1.registry import N1Registry, load_locked_manifest as n1_manifest
from n1.stage2 import SEALED_S, LOG_DIR, T_L, T_U, hash_tree

SPEC = Path("n1/MCGR_SPEC.md")
SPEC_SHA256 = "ce98e18a974138de2e9060b3123d20b9cac5f10001b85948346736402a4cfd58"
AUTH = Path("n1/authorizations/mcgr_prelim.json")
OUT_ROOT = Path("outputs/n1")
STAGE2_A = OUT_ROOT / "stage2_A_2026-11-24T115820Z"
STAGE2_C = OUT_ROOT / "stage2_C_2026-11-24T165941Z"
SEEDS = {0.5: (401, 402, 403, 404, 405), 1.0: (426, 427, 428, 429, 430)}
FORBIDDEN = set(range(441, 461)) | set(range(201, 211))
CAP_S = 1.5 * 3600 - 60        # 60 s reserved for the GPU timing pilot (41 s measured)
EST = {"recovery": 65.0, "mcgr": 75.0, "memprune": 70.0, "eval": 3.0}

FULL = mcgr.MCGRConfig()          # frozen values are those in MCGR_SPEC.md (checked below)
ARMS = OrderedDict([              # name: (start, kind, config)
    ("PLAIN", ("PGA_r0", "mcgr", replace(FULL, gate=False, restore=False))),   # sanity
    ("MCGR_P", ("PGA_r0", "mcgr", FULL)),
    ("MCGR_W", ("w_ref", "mcgr", FULL)),
    ("B_FEDOSD", ("PGA_r0", "fedosd", None)),
    ("B_FEDCARE", ("PGA_r0", "fedcare", None)),
    ("B_MEMPRUNE", ("M0", "memprune", None)),
    ("AB_NOGATE", ("PGA_r0", "mcgr", replace(FULL, gate=False))),
    ("AB_GATEONLY", ("PGA_r0", "mcgr", replace(FULL, restore=False))),
    ("AB_NOCW", ("PGA_r0", "mcgr", replace(FULL, class_reweight=False))),
    ("AB_NOBOUND", ("PGA_r0", "mcgr", replace(FULL, bounded=False))),
])


def plan():
    """Frozen priority order: (alpha, seed, arm)."""
    items = [(0.5, 401, "PLAIN")]
    for arm in ("MCGR_P", "MCGR_W", "B_FEDOSD", "B_FEDCARE", "B_MEMPRUNE"):
        for a in (0.5, 1.0):
            items += [(a, s, arm) for s in SEEDS[a]]
    for arm in ("AB_NOGATE", "AB_GATEONLY", "AB_NOCW", "AB_NOBOUND"):
        items += [(0.5, s, arm) for s in SEEDS[0.5]]
    return items


class Refused(RuntimeError):
    pass


class StopIntegrity(RuntimeError):
    pass


def preflight(root):
    if SPEC_SHA256 is None or sha256_file(root / SPEC) != SPEC_SHA256:
        raise Refused("MCGR_SPEC.md hash does not match the frozen value")
    if not (root / AUTH).exists():
        raise Refused(f"{AUTH} missing: the preliminary evaluation is not authorized")
    auth = json.loads((root / AUTH).read_text("utf-8"))
    if auth.get("spec_sha256") != SPEC_SHA256:
        raise Refused("authorization does not name the frozen spec")
    for a, ss in SEEDS.items():
        if set(ss) & FORBIDDEN:
            raise Refused("reserved seed in plan")
    import subprocess
    if subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                      text=True).stdout.strip():
        raise Refused("repository is dirty")
    return {"spec_sha256": SPEC_SHA256, "auth": auth,
            "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                   text=True).stdout.strip()}


def load_cell(root, train, alpha, s):
    def ld(p, nm):
        st, side = store.load_state(p)
        if side.get("seed") not in (None, s):
            raise StopIntegrity(f"s{s} {nm}: sidecar seed mismatch")
        return OrderedDict((k, v.cpu()) for k, v in st.items()), side
    st = {}
    if alpha == 0.5:
        reg = Registry(root=root)
        with accepted_gate_view(s, reg):
            m, minfo = integrity.load_locked_manifest(s, train, root)
        a = root / STAGE2_A / f"a0.5_s{s}"
        for nm in ("M0", "A100", "B100"):
            st[nm], side = ld(SEALED_S / f"seed_{s}" / f"{nm}.pt", nm)
            if side["manifest_sha256"] != minfo["manifest_sha256"]:
                raise StopIntegrity(f"s{s} {nm}: manifest mismatch")
        files = {"C100": "C100", "L100": "L100", "PGA_r0": "PGA_P_k2_r0", "PGA_r20": "PGA_P_k2_r20"}
    else:
        reg = N1Registry(root=root)
        with accepted_gate_view(s, reg):
            m, minfo = n1_manifest(s, train, reg, root)
        a = root / STAGE2_C / f"a1_s{s}"
        files = {"M0": "M0", "A100": "A100", "B100": "B100", "C100": "C100", "L100": "L100",
                 "PGA_r0": "PGA_P_r0", "PGA_r20": "PGA_P_r20"}
    for nm, f in files.items():
        st[nm], side = ld(a / f"{f}.pt", nm)
        if side.get("manifest_sha256", minfo["manifest_sha256"]) != minfo["manifest_sha256"]:
            raise StopIntegrity(f"s{s} {nm}: manifest mismatch")
    st["w_ref"] = pga.reference_model(st["M0"], st["L100"], float(m["leaver"]["p_u"]))
    return {"m": m, "minfo": minfo, "reg": reg, "st": st, "alpha": alpha, "seed": s}


def run_arm(ctx, cell, arm):
    start, kind, cfg = ARMS[arm]
    m, dev = cell["m"], ctx.dev
    rt.check_retrain_seed(ctx.rt_cfg, int(m["seed"]))
    participants, weights = rt.retained_participants(m), rt.retrain_weights(m)
    log = {"arm": arm, "start": start, "kind": kind,
           "config": cfg.as_dict() if cfg is not None else None, "rounds": []}
    if kind == "memprune":
        from rc1.metrics import eval_indices
        state, info = rb.memprune_reset(cell["st"]["M0"], ctx.train,
                                        eval_indices(m)["r_train"], cell["seed"], dev)
        log["reset"] = info
        state = OrderedDict((k, v.to(dev)) for k, v in state.items())
    else:
        state = OrderedDict((k, v.to(dev)) for k, v in cell["st"][start].items())
    m0 = OrderedDict((k, v.to(dev)) for k, v in cell["st"]["M0"].items())
    L = None
    gen = torch.Generator().manual_seed(int(cell["seed"]))
    if kind == "mcgr" and (cfg.gate or cfg.restore):
        L = mcgr.LeaverData(ctx.train, m, cell["seed"], dev, cfg.class_reweight)
        log["leaver_sizes"] = L.sizes()
    for k in range(1, T_U + 1):
        t = T_L + k
        if kind == "fedcare":
            new = rb.head_only_round(state, t, participants, weights, ctx.train, m, ctx.fed_cfg,
                                     dev)
        else:
            new, _, _ = rt.retrain_round(state, t, participants, weights, ctx.train, m,
                                         ctx.fed_cfg, dev)
        rec = {}
        if kind == "mcgr" and L is not None:
            new, rec = mcgr.mcgr_round(state, new, L, cfg, dev, gen)
        elif kind == "fedosd":
            new, rec = rb.fedosd_style(state, new, m0)
        elif kind == "fedcare":
            new, rec = rb.fedcare_style_filter(state, new, m0)
        if not all(bool(torch.isfinite(v).all()) for v in new.values()):
            raise FloatingPointError(f"{arm} round {t}: non-finite state")
        if L is not None and k in (1, 5, 10, 20):
            rec["gap_after"] = mcgr.gap(new, L, dev, cfg.n_boot, gen)
        log["rounds"].append({"round": t, **rec})
        state = new
    return OrderedDict((k, v.detach().cpu()) for k, v in state.items()), log


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        raise Refused("usage: python -m n1.mcgr_prelim (no arguments)")
    root = Path(".").resolve()
    pre = preflight(root)
    configure_determinism()

    class Ctx:
        pass
    ctx = Ctx()
    ctx.dev = "cuda"
    ctx.fed_cfg, _ = load_config(root / "configs/fedavg.json")
    ctx.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
    ctx.train = CIFAR10Local(integrity.DATA_DIR, train=True)
    ctx.test = CIFAR10Local(integrity.DATA_DIR, train=False)
    run_dir = root / OUT_ROOT / f"mcgr_prelim_{store.now_utc().replace(':', '')}"
    run_dir.mkdir(parents=False, exist_ok=False)
    lg = store.Log(LOG_DIR / f"{run_dir.name}.log", run_dir / "ledger.jsonl")
    inputs = {"sealed_S": SEALED_S, "stage2_A": root / STAGE2_A, "stage2_C": root / STAGE2_C}
    before = {k: hash_tree(v) for k, v in inputs.items()}
    store.write_json(run_dir / "inputs_hashes_before.json", before)
    store.write_json(run_dir / "run.json", {"preflight": pre, "cap_s": CAP_S, "plan": plan(),
                                            "arms": {a: [v[0], v[1], v[2].as_dict() if v[2]
                                                         else None] for a, v in ARMS.items()},
                                            "gpu": torch.cuda.get_device_name(0),
                                            "torch": torch.__version__,
                                            "started_utc": store.now_utc()})
    spent, done, skipped, failures = 0.0, [], [], {}
    cells = {}
    summary = {"completed": False}
    try:
        for alpha, s, arm in plan():
            est = EST["memprune" if arm == "B_MEMPRUNE" else
                      "mcgr" if ARMS[arm][1] == "mcgr" else "recovery"] + EST["eval"]
            if spent + est > CAP_S:
                skipped.append([alpha, s, arm])
                lg.line(f"SKIP a{alpha:g} s{s} {arm}: budget ({spent:.0f}s spent)")
                continue
            if (alpha, s) not in cells:
                cells[(alpha, s)] = load_cell(root, ctx.train, alpha, s)
            c = cells[(alpha, s)]
            lg.line(f"start a{alpha:g} s{s} {arm}")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                with accepted_gate_view(s, c["reg"]):
                    final, alog = run_arm(ctx, c, arm)
                    ev = metrics.evaluate_state(final, ctx.train, ctx.test, c["m"], ctx.dev)
            except FloatingPointError as exc:
                failures[f"a{alpha:g}_s{s}/{arm}"] = str(exc)
                final, alog, ev = None, None, None
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            spent += dt
            lg.ledger({"item": f"a{alpha:g}_s{s}/{arm}", "seconds": dt,
                       "end_utc": store.now_utc()})
            d = run_dir / f"a{alpha:g}_s{s}"
            d.mkdir(exist_ok=True)
            if final is not None:
                store.save_state(d / f"{arm}.pt", final,
                                 {"seed": s, "alpha": alpha, "arm": arm,
                                  "manifest_sha256": c["minfo"]["manifest_sha256"]})
                store.write_json(d / f"{arm}.log.json", json.loads(json.dumps(alog,
                                                                              default=float)))
                store.write_json(d / f"{arm}.eval.json", ev)
            if arm == "PLAIN":
                ref = weights_sha256(c["st"]["PGA_r20"])
                got = weights_sha256(final)
                store.write_json(run_dir / "sanity_plain.json", {"ref_PGA_r20": ref, "got": got,
                                                                 "equal": ref == got})
                if ref != got:
                    raise StopIntegrity("PLAIN does not reproduce PGA r20: recovery loop differs")
            done.append([alpha, s, arm, dt])
            lg.line(f"done a{alpha:g} s{s} {arm} {dt:.1f}s (spent {spent:.0f}s)")
        after = {k: hash_tree(v) for k, v in inputs.items()}
        store.write_json(run_dir / "inputs_hashes_after.json", after)
        if before != after:
            raise StopIntegrity("a read-only input directory changed")
        summary.update(completed=True, inputs_unchanged=True)
    except BaseException as exc:
        summary.update(stopped={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        summary.update(gpu_seconds=spent, gpu_hours=spent / 3600, done=done, skipped=skipped,
                       failures=failures, finished_utc=store.now_utc())
        store.write_json(run_dir / "summary.json", json.loads(json.dumps(summary, default=str)))
        lg.line(f"MCGR prelim end: completed={summary['completed']} GPU {spent:.0f}s")
    print(f"MCGR prelim completed: {run_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"MCGR PRELIM STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
              file=sys.stderr)
        sys.exit(3)
