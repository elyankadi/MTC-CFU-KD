"""VeriFi vEM feasibility pilot on CFU (n1/VEM_PILOT_SPEC.md, frozen before any run).

    python -m n1.vem_pilot          (no arguments; refuses without the authorization file)

Seeds 401, 402 (alpha 0.5), 421 (alpha 0.1), 426 (alpha 1.0): Stage 2 development data only.
Read-only inputs: the Stage 2 cells (M0_r99, M0, L100, A100/B100/C100) and the sealed RC-1
Stage S states. GPU cap 0.75 h (prior stopped runs counted).

Order:
  1. per seed: manifest + inputs (hash-checked); round-100 uploads from M0_r99 must re-aggregate
     to the stored M0 bit for bit and the leaver upload must equal L100 (VS22, P0);
  2. per seed, all nine preregistered marking candidates (marking only; P1 checks M1-M9, P2 cost);
  3. selection: the first candidate (preregistered order) passing P1 and P2 on all four seeds;
     none -> VEM-INFEASIBLE, stop (no CFU/RO is run);
  4. per seed: CFU (c01) and retained-only (RO) from the marked M0, checkpoints 5/10/15/20;
  5. evaluation of every state: utility, offline label (markers excluded from ACC_u), Gamma
     (markers excluded), marker evidence on V_ctrl (decision set) and V_audit (report-only);
  6. P3/P4 decision and the preregistered descriptive complementarity tables.
"""

import json
import math
import shutil
import subprocess
import sys
import traceback
from collections import OrderedDict
from pathlib import Path

import n1  # noqa: F401
import numpy as np
import torch

from src.checkpoint import code_version, weights_sha256
from src.config import load_config
from src.data import CIFAR10Local
from src.env import configure_determinism
from src.retrain import load_retrain_config

from rc1 import cells, integrity, metrics, store, trajectories as tj
from rc1.registry import Registry, accepted_gate_view, sha256_file

from n1 import mcgr, stage2, vem
from n1.mnse_dev import Budget
from n1.pga import n1_derive_seed
from n1.registry import N1Registry, load_locked_manifest as n1_manifest
from n1.vem_registry import SEEDS, VEMPilotRegistry

SPEC = Path("n1/VEM_PILOT_SPEC.md")
SPEC_SHA256 = "cac8dd2816ed12b79e0ca2f43822cd685066398e0dfbdb367556226ab628d972"
AUTH = Path("n1/authorizations/vem_pilot.json")
OUT_ROOT = Path("outputs/n1")
T_L, T_U = 100, 20
CKPTS = (5, 10, 15, 20)
CAP_S = 0.75 * 3600 - 60
EST = {"UPLOADS": 15.0, "MPRE": 5.0, "CAND": 20.0, "CFU": 105.0, "RO": 60.0, "EVAL": 8.0}
S2 = {401: "stage2_A_2026-11-24T115820Z/a0.5_s401", 402: "stage2_A_2026-11-24T115820Z/a0.5_s402",
      421: "stage2_B_2026-11-24T144614Z/a0.1_s421", 426: "stage2_C_2026-11-24T165941Z/a1_s426"}
SEALED_S = stage2.SEALED_S
P2_TOL = 0.03                         # marking cost: test and retained-val drop vs unmarked M0
P3_VON, P3_L = 0.8, 0.5               # Retrain* positive control
P4_MIN = 3                            # of 4 manifests
DESC_VON, DESC_Z = 0.8, 2.0           # descriptive pass marks (no decision)


class Refused(RuntimeError):
    pass


class StopIntegrity(RuntimeError):
    pass


# --- preflight -----------------------------------------------------------------------------------
def preflight(root):
    for repo in (root, stage2.VALIDATED_REPO):
        if (repo / ".claude" / "settings.local.json").exists():
            raise Refused(f"{repo}/.claude/settings.local.json exists: stop and report")
    if SPEC_SHA256 is None or sha256_file(root / SPEC) != SPEC_SHA256:
        raise Refused("VEM_PILOT_SPEC.md is not frozen or its hash differs")
    if not (root / AUTH).exists():
        raise Refused(f"{AUTH} missing: the pilot is not authorized")
    auth = json.loads((root / AUTH).read_text("utf-8"))
    if (auth.get("spec_sha256") != SPEC_SHA256 or auth.get("seeds") != list(SEEDS)
            or float(auth.get("gpu_cap_hours", 0)) != 0.75):
        raise Refused("authorization does not name the frozen spec, the four seeds and 0.75 h")
    cv = code_version(root)
    if cv["git_dirty"] is not False:
        raise Refused("repository is not committed and clean")
    tests = subprocess.run([sys.executable, "-m", "unittest", "-q", "tests.test_n1_vem"],
                           cwd=root, capture_output=True, text=True)
    if tests.returncode != 0:
        raise Refused(f"unit tests fail:\n{tests.stderr[-2000:]}")
    prior = prior_runs(root)
    checks = {"gpu": integrity.check_gpu(), "reboot": integrity.check_no_reboot_pending(),
              "data": str(integrity.check_data()),
              "free_gb": round(shutil.disk_usage(root).free / 1e9, 1)}
    return {"auth": auth, "spec_sha256": SPEC_SHA256, "code": cv, "checks": checks,
            "prior_runs": prior, "unit_tests": "pass"}


def prior_runs(root):
    """A re-run is allowed only after an engineering stop with no pilot measurement."""
    out = []
    for d in sorted((root / OUT_ROOT).glob("vem_pilot_*")):
        sp = d / "summary.json"
        sm = json.loads(sp.read_text("utf-8")) if sp.is_file() else {}
        if sm.get("completed") or (d / "marking.json").exists() or (d / "pilot.json").exists():
            raise Refused(f"{d.name} produced pilot measurements or completed: no re-run")
        if not sm.get("stopped"):
            raise Refused(f"{d.name} has no recorded stop: refusing")
        out.append({"dir": d.name, "gpu_seconds": float(sm.get("gpu_seconds", 0.0)),
                    "stopped": sm["stopped"]})
    return out


def input_dirs(root):
    d = [root / OUT_ROOT / p for p in S2.values()]
    return d + [SEALED_S / f"seed_{s}" for s in (401, 402)]


# --- helpers -------------------------------------------------------------------------------------
def load_cell(ctx, s):
    a = SEEDS[s]
    if s in (401, 402):
        with accepted_gate_view(s, Registry(root=ctx.root)):
            m, minfo = integrity.load_locked_manifest(s, ctx.train, ctx.root)
    else:
        reg = N1Registry(root=ctx.root)
        with accepted_gate_view(s, reg):
            m, minfo = n1_manifest(s, ctx.train, reg, ctx.root)
    src = ctx.root / OUT_ROOT / S2[s]
    st, side = {}, {}
    names = {"M0_r99": src, "L100": src, "C100": src}
    for nm in ("M0", "A100", "B100"):
        names[nm] = (SEALED_S / f"seed_{s}") if s in (401, 402) else src
    for nm, d in names.items():
        st[nm], side[nm] = store.load_state(d / f"{nm}.pt")
        if side[nm]["seed"] != s or side[nm]["manifest_sha256"] != minfo["manifest_sha256"]:
            raise StopIntegrity(f"s{s} {nm}: sidecar seed/manifest mismatch")
    return {"seed": s, "alpha": a, "m": m, "minfo": minfo, "dir": f"a{a:g}_s{s}", "st": st,
            "side": side}


def run_item(ctx, s, label, est, fn):
    res, dt = stage2.run_item(ctx, s, ctx.reg, label, est, fn)
    return res


@torch.no_grad()
def losses_preds(state, x, y, dev):
    m = mcgr._model(state, dev, False)
    ls, ps = [], []
    for i in range(0, len(y), 2000):
        o = m(x[i:i + 2000])
        ls.append(torch.nn.functional.cross_entropy(o.double(), y[i:i + 2000], reduction="none"))
        ps.append(o.argmax(1))
    return torch.cat(ls).cpu().numpy(), torch.cat(ps).cpu().numpy()


@torch.no_grad()
def acc_on(state, x, y, dev):
    if len(y) == 0:
        return {"n": 0, "correct": 0, "acc": None}
    m = mcgr._model(state, dev, False)
    c = sum(int((m(x[i:i + 2000]).argmax(1) == y[i:i + 2000]).sum()) for i in range(0, len(y), 2000))
    return {"n": int(len(y)), "correct": c, "acc": c / len(y)}


def cfu_checkpoints(ctx, c, start):
    refs = tj.make_refs(start, f"n1/vem/s{c['seed']}/M0m", c["m"], ctx.dev)
    state = tj._to(start, ctx.dev)
    prev = weights_sha256(state)
    out, hashes = {}, []
    for t in range(1, T_U + 1):
        o = tj.cr.cfu_round(state, t, T_L, refs, ctx.train, c["m"], ctx.cfg, ctx.fed_cfg,
                            device=ctx.dev, expected_prev_sha256=prev)
        state = o.next_state()
        if not tj._finite(state):
            raise StopIntegrity(f"s{c['seed']}: CFU round {t} non-finite")
        prev = o.record["post_sha256"]
        hashes.append(prev)
        if t in CKPTS:
            out[t] = tj._cpu(state)
    return out, hashes


# --- decision (pure) -------------------------------------------------------------------------------
def select_candidate(per_seed):
    """First candidate (preregistered order) with P1 (M1-M9 ok) and P2 on every seed."""
    for k in [f"k{a:g}_t{b}" for a, b in vem.CANDIDATES]:
        if all(per_seed[s][k]["p1_ok"] and per_seed[s][k]["p2_ok"] for s in per_seed):
            return k
    return None


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def decide(rows):
    """rows[seed][state] = {"ctrl": evidence, "gamma": {...}, "label": {...}}."""
    p3, p4, desc = {}, {}, {"pairs": [], "by_state": {}}
    for s, R in rows.items():
        e = R["A100"]["ctrl"]
        p3[s] = bool(e["V_on"] >= P3_VON and e["L"] >= P3_L)
        unacc = [nm for nm in R if nm.startswith(("CFU_", "RO_")) and not R[nm]["label"]["R"]]
        if unacc:
            mx = max(R[nm]["ctrl"]["U"] for nm in unacc)
            p4[s] = {"evaluable": True, "max_U_unacceptable": mx, "L_A100": e["L"],
                     "pass": bool(mx < e["L"]), "n_unacceptable": len(unacc)}
        else:
            p4[s] = {"evaluable": False, "pass": False, "n_unacceptable": 0}
        for nm in R:
            if nm.startswith(("CFU_", "RO_")):
                r = R[nm]
                mk, gz = r["ctrl"]["V_on"], r["gamma"]["z"]
                desc["pairs"].append((s, nm, mk, gz, r["label"]["R"]))
    n4 = sum(v["pass"] for v in p4.values())
    if not all(p3.values()):
        outcome = "VEM-NOT-VALID"
    elif n4 >= P4_MIN:
        outcome = "VEM-VALID"
    else:
        outcome = "VEM-CONFOUNDED"
    pr = desc["pairs"]
    cnt = {"marker_pass_gamma_pass": 0, "marker_pass_gamma_fail": 0,
           "marker_fail_gamma_pass": 0, "marker_fail_gamma_fail": 0}
    fa = {"marker_only": 0, "gamma_only": 0, "both": 0, "n_unacceptable": 0}
    for s, nm, mk, gz, ok in pr:
        mp, gp = mk >= DESC_VON, gz <= DESC_Z
        cnt[f"marker_{'pass' if mp else 'fail'}_gamma_{'pass' if gp else 'fail'}"] += 1
        if not ok:
            fa["n_unacceptable"] += 1
            fa["marker_only"] += mp
            fa["gamma_only"] += gp
            fa["both"] += mp and gp
    desc.update(agreement=cnt, false_accepts_descriptive=fa,
                spearman_Von_vs_z=spearman([p[2] for p in pr], [p[3] for p in pr]))
    return {"P3": p3, "P4": p4, "P4_pass_count": n4, "outcome": outcome, "descriptive": desc}


# --- run -------------------------------------------------------------------------------------------
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        raise Refused("usage: python -m n1.vem_pilot (no arguments)")
    root = Path(".").resolve()
    pre = preflight(root)
    configure_determinism()
    ctx = stage2.Ctx()
    ctx.root, ctx.dev, ctx.cv, ctx.reg = root, "cuda", pre["code"], VEMPilotRegistry()
    ctx.budget = Budget(CAP_S)
    ctx.budget.spent = sum(p["gpu_seconds"] for p in pre["prior_runs"])
    ctx.fed_cfg, _ = load_config(root / "configs/fedavg.json")
    ctx.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
    base_cfg, base_info = cells.load_base_config(root)
    ctx.cfg = cells.cell_config(base_cfg, "c01")
    if cells.describe(ctx.cfg)["cfu_config_sha256"] != stage2.C01_SHA256:
        raise StopIntegrity("c01 config hash differs")
    ctx.train = CIFAR10Local(integrity.DATA_DIR, train=True)
    ctx.test = CIFAR10Local(integrity.DATA_DIR, train=False)
    before = {str(d): stage2.hash_tree(d) for d in input_dirs(root)}
    with integrity.InstanceLock(root / OUT_ROOT):
        ctx.run_dir = root / OUT_ROOT / f"vem_pilot_{store.now_utc().replace(':', '')}"
        ctx.run_dir.mkdir(parents=False, exist_ok=False)
        ctx.log = store.Log(stage2.LOG_DIR / f"{ctx.run_dir.name}.log",
                            ctx.run_dir / "ledger.jsonl")
        store.write_json(ctx.run_dir / "run.json", {
            "preflight": pre, "cap_s": CAP_S, "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cfu_config": cells.describe(ctx.cfg),
            "base_cfu_config": base_info, "started_utc": store.now_utc()})
        summary = {"completed": False}
        try:
            summary.update(run(ctx))
            after = {str(d): stage2.hash_tree(d) for d in input_dirs(root)}
            if after != before:
                raise StopIntegrity("a read-only input directory changed during the run")
            summary.update(completed=True, inputs_unchanged=True)
        except BaseException as exc:
            summary["stopped"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            prior_s = sum(p["gpu_seconds"] for p in pre["prior_runs"])
            summary.update(gpu_seconds=ctx.budget.spent - prior_s,
                           gpu_seconds_cumulative_incl_prior=ctx.budget.spent,
                           peak_gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9
                                            if torch.cuda.is_available() else None),
                           finished_utc=store.now_utc())
            store.write_json(ctx.run_dir / "summary.json",
                             clean(json.loads(json.dumps(summary, default=str))))
            ctx.log.line(f"vEM pilot end: {summary.get('outcome')} GPU {ctx.budget.spent:.0f}s")
    print(f"vEM pilot finished: {ctx.run_dir}")
    return 0


def run(ctx):
    cellsd, integ, marking = OrderedDict(), {}, {}
    # 1. inputs + P0 (VS22)
    for s in SEEDS:
        c = load_cell(ctx, s)
        (ctx.run_dir / c["dir"]).mkdir()
        ups, w, agg = run_item(ctx, s, "uploads", EST["UPLOADS"], lambda: stage2.round_uploads(
            c["st"]["M0_r99"], T_L, c["m"], ctx.train, ctx.fed_cfg, ctx.dev))
        leaver = str(c["m"]["leaver"]["client_id"])
        ok_m0 = weights_sha256(agg) == c["side"]["M0"]["weights_sha256"]
        ok_l = weights_sha256(ups[leaver]) == c["side"]["L100"]["weights_sha256"]
        integ[s] = {"unmarked_round100_equals_M0": ok_m0, "leaver_upload_equals_L100": ok_l,
                    "manifest": c["minfo"]}
        if not (ok_m0 and ok_l):
            raise StopIntegrity(f"s{s}: P0 failed (unmarked control does not reproduce M0/L100)")
        c["ups"], c["w"], c["leaver"] = ups, w, leaver
        c["train_idx"] = list(c["m"]["clients"][leaver]["train"])
        c["xu"], c["yu"] = mcgr._tensors(ctx.train, c["train_idx"], ctx.dev)
        cellsd[s] = c
    ctx.log.line("P0 passed on all seeds")

    # 2. marking candidates
    for s, c in cellsd.items():
        ev0 = run_item(ctx, s, "eval_M0", EST["EVAL"], lambda: metrics.evaluate_state(
            c["st"]["M0"], ctx.train, ctx.test, c["m"], ctx.dev))
        lp, pp = run_item(ctx, s, "M_pre_losses", EST["MPRE"], lambda: losses_preds(
            c["st"]["M0_r99"], c["xu"], c["yu"], ctx.dev))
        y_np = c["yu"].cpu().numpy()
        marking[s], c["cand"] = OrderedDict(), {}
        for kp, tf in vem.CANDIDATES:
            key = f"k{kp:g}_t{tf}"
            cfg = vem.VEMConfig(kappa_pct=kp, t_ft=tf)

            def go():
                sel = vem.select_markers(lp, pp, y_np, c["train_idx"], kp)
                rec = {"config": cfg.as_dict(), "pool": len(sel["pool"]),
                       "m": len(sel["markers"]), "cls": sel["cls"], "y_tilde": sel["y_tilde"]}
                if sel["codes"]:
                    rec.update(p1_ok=False, p2_ok=False, codes=sel["codes"], structural_ok=False)
                    return rec, None
                ctrl, audit = vem.split_markers(sel["marker_idx"], s)
                st_m, mstats = vem.mark_update(c["st"]["M0_r99"], c["xu"], c["yu"],
                                               sel["markers"], sel["y_tilde"], tf,
                                               ctx.fed_cfg["local_training"], s, ctx.dev)
                m0m = tj._cpu(vem.marked_aggregate(c["ups"], c["w"], c["leaver"], st_m))
                xc, _ = mcgr._tensors(ctx.train, ctx_sorted(ctrl), ctx.dev)
                xa, _ = mcgr._tensors(ctx.train, ctx_sorted(audit), ctx.dev)
                l = {}
                for nm, st in (("pre", c["st"]["M0_r99"]), ("m0", m0m)):
                    l[f"c_{nm}"], _ = vem.marker_losses(st, xc, sel["y_tilde"], ctx.dev)
                    l[f"a_{nm}"] = (vem.marker_losses(st, xa, sel["y_tilde"], ctx.dev)[0]
                                    if audit else None)
                gen = torch.Generator().manual_seed(n1_derive_seed(s, "n1_vem_depth", kp, tf))
                chk = vem.marking_checks(sel, ctrl, audit, l["c_pre"], l["c_m0"], l["a_pre"],
                                         l["a_m0"], cfg, gen)
                evm = metrics.evaluate_state(m0m, ctx.train, ctx.test, c["m"], ctx.dev)
                cost = {"d_test": evm["test"]["acc"] - ev0["test"]["acc"],
                        "d_r_val": evm["r_val"]["acc"] - ev0["r_val"]["acc"]}
                rec.update(marking_stats=mstats, checks=chk, cost=cost, p1_ok=chk["ok"],
                           p2_ok=bool(cost["d_test"] >= -P2_TOL and cost["d_r_val"] >= -P2_TOL),
                           m_ctrl=len(ctrl), m_audit=len(audit),
                           m0m_sha256=weights_sha256(m0m))
                return rec, {"m0m": m0m, "sel": sel, "ctrl": ctrl, "audit": audit, "l": l,
                             "upload": tj._cpu(st_m)}
            rec, keep = run_item(ctx, s, f"cand_{key}", EST["CAND"], go)
            marking[s][key] = rec
            c["cand"][key] = keep
    sel_key = select_candidate(marking)
    store.write_json(ctx.run_dir / "marking.json", clean(
        {"per_seed": marking, "selected": sel_key, "order": [f"k{a:g}_t{b}" for a, b in
                                                             vem.CANDIDATES]}))
    if sel_key is None:
        ctx.log.line("no candidate passes P1 and P2 on all seeds: VEM-INFEASIBLE")
        return {"outcome": "VEM-INFEASIBLE", "integrity": integ, "selected": None}
    ctx.log.line(f"selected marking candidate {sel_key}")

    # 3-5. CFU / RO from the marked M0, evaluation
    rows, extra = OrderedDict(), OrderedDict()
    for s, c in cellsd.items():
        k = c["cand"][sel_key]
        m0m = k["m0m"]
        stage2.save(ctx, c, "M0m", m0m, {"global_round": T_L, "marking": sel_key})
        stage2.save(ctx, c, "L100m", k["upload"], {"global_round": T_L, "kind": "marked_upload"})
        cfu, cfu_h = run_item(ctx, s, "CFU", EST["CFU"], lambda: cfu_checkpoints(ctx, c, m0m))
        ro = run_item(ctx, s, "RO", EST["RO"], lambda: tj.retained_only(
            m0m, T_L, T_U, set(CKPTS), c["m"], ctx.train, ctx.fed_cfg, ctx.rt_cfg, ctx.dev))
        states = OrderedDict([("M0", c["st"]["M0"]), ("M0m", m0m)])
        for t in CKPTS:
            states[f"CFU_{t}"] = cfu[t]
        for t in CKPTS:
            states[f"RO_{t}"] = ro[t]
        for nm in ("A100", "B100", "C100"):
            states[nm] = c["st"][nm]
        for nm, st in states.items():
            if nm.startswith(("CFU_", "RO_")):
                stage2.save(ctx, c, nm, st)
        rows[s], extra[s] = evaluate_all(ctx, c, k, states), {"cfu_round_hashes": cfu_h}
    dec = decide(rows)
    out = {"selected": sel_key, "integrity": integ, "decision": dec, "rows": rows,
           "extra": extra}
    store.write_json(ctx.run_dir / "pilot.json", clean(out))
    return {"outcome": dec["outcome"], "selected": sel_key, "P3": dec["P3"],
            "P4_pass_count": dec["P4_pass_count"], "integrity": integ}


def clean(obj):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to strings."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else str(f)
    return obj


def ctx_sorted(idx):
    return sorted(int(i) for i in idx)


def evaluate_all(ctx, c, k, states):
    s = c["seed"]
    sel, ctrl, audit, l = k["sel"], k["ctrl"], k["audit"], k["l"]
    base = vem.VEMConfig(kappa_pct=0, t_ft=0)           # level and B do not depend on kappa/T_ft
    level, nboot = base.level, base.n_boot
    xc, _ = mcgr._tensors(ctx.train, ctx_sorted(ctrl), ctx.dev)
    xa, _ = mcgr._tensors(ctx.train, ctx_sorted(audit), ctx.dev)
    mk = set(sel["marker_idx"])
    keep = torch.as_tensor([i not in mk for i in c["train_idx"]], device=c["yu"].device)
    xnm, ynm = c["xu"][keep], c["yu"][keep]
    xmt, ymt = mcgr._tensors(ctx.train, ctx_sorted(mk), ctx.dev)
    L = vem.leaver_data_without(ctx.train, c["m"], s, ctx.dev, mk)
    evs, out = OrderedDict(), OrderedDict()

    def one(i, nm, st):
        ev = metrics.evaluate_state(st, ctx.train, ctx.test, c["m"], ctx.dev)
        ev["u_train_nm"] = acc_on(st, xnm, ynm, ctx.dev)
        ev["markers_true"] = acc_on(st, xmt, ymt, ctx.dev)
        lc, acc_t = vem.marker_losses(st, xc, sel["y_tilde"], ctx.dev)
        gc = torch.Generator().manual_seed(n1_derive_seed(s, "n1_vem_boot", i, 0))
        e_c = vem.evidence(l["c_pre"], l["c_m0"], lc, level, nboot, gc)
        e_c["acc_to_y_tilde"] = acc_t
        e_a = None
        if audit:
            la, _ = vem.marker_losses(st, xa, sel["y_tilde"], ctx.dev)
            ga = torch.Generator().manual_seed(n1_derive_seed(s, "n1_vem_boot", i, 1))
            e_a = vem.evidence(l["a_pre"], l["a_m0"], la, level, nboot, ga)
        gg = torch.Generator().manual_seed(n1_derive_seed(s, "n1_vem_gamma", i))
        gm = mcgr.gap(st, L, ctx.dev, n_boot=200, gen=gg)
        gm["z"] = gm["Gamma"] / gm["SE"] if gm["SE"] > 0 else float("inf")
        return ev, {"ctrl": e_c, "audit": e_a, "gamma": gm}

    for i, (nm, st) in enumerate(states.items()):
        evs[nm], out[nm] = run_item(ctx, s, f"eval_{nm}", EST["EVAL"],
                                    lambda: one(i, nm, st))
    for nm in out:
        out[nm]["label"] = vem.label_row(evs[nm], evs["A100"], evs["B100"], evs["C100"])
        out[nm]["eval"] = evs[nm]
    return out


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"vEM PILOT STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
              file=sys.stderr)
        sys.exit(3)
