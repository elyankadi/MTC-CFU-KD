"""N1 Stage 2 runner (n1/STAGE2_PREREGISTRATION.md, frozen at commit 266250c).

    python -m n1.stage2 A | B | C        (from the FU-WATFA-n1 clone root)

Refuses to start unless ALL of these hold (fails closed, nothing is computed):
  * n1/authorizations/stage2_<block>.json exists (committed), names this block and the frozen
    preregistration SHA-256 (written only after the user approves execution of that block);
  * the preregistration file still has its frozen SHA-256;
  * no .claude/settings.local.json; clone committed and clean; one GPU, no other Python GPU
    process; no reboot pending; CIFAR-10 files verified; disk space;
  * no earlier run directory of this block exists (no resume, no retry);
  * block order: B needs a completed Block A (kappa* frozen); C needs completed A and B;
  * budget: the block's projected cost fits its cap and the 7.5 GPU-h Stage 2 total
    (GPU seconds already spent by every earlier Stage 2 run directory are counted).
During the run an item whose estimate would exceed the remaining block cap or the remaining
Stage 2 total is not started and the run stops (BudgetStop).
"""

import json
import shutil
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import n1  # noqa: F401

import torch

from src.checkpoint import code_version, weights_sha256
from src.client import local_train
from src.config import load_config
from src.data import CIFAR10Local, retained_client_ids
from src.env import configure_determinism
from src.fedavg import client_weights, fedavg_aggregate
from src.retrain import load_retrain_config, theta_init

from rc1 import cells, integrity, metrics, store, trajectories as tj
from rc1.registry import Registry, accepted_gate_view, sha256_file
from rc1.views import OrderSeedView

from n1 import analyze_stage2 as an, arms, pga
from n1.registry import N1Registry, load_locked_manifest as n1_manifest

PREREG = Path("n1/STAGE2_PREREGISTRATION.md")
PREREG_SHA256 = "567902f1e0cb7925dea70f0fe07cebef74c454e586e6f126eab44c8d1791cb22"
C01_SHA256 = "b164237619358cdcab766109e6608dd3d594929ecab88aacbf662161bdd9dc28"
SEALED_S = Path(r"C:\Users\HPZ4-05-Adm01\Desktop\FU-WATFA-rc1\outputs\rc1\runs"
                r"\S_2026-11-20T214408Z")
STAGE1_RUN = Path("outputs/n1/stage1_2026-11-23T145535Z")
OUT_ROOT = Path("outputs/n1")
LOG_DIR = Path(r"C:\Users\HPZ4-05-Adm01\Desktop\n1_logs")
VALIDATED_REPO = Path(r"C:\Users\HPZ4-05-Adm01\Desktop\FU-WATFA")
AUTH_DIR = Path("n1/authorizations")
AUTH_KEYS = ("schema", "stage", "block", "prereg_sha256", "authorized_by", "authorized_on",
             "note")
BLOCKS = {"A": {"alpha": 0.5, "seeds": (401, 402, 403, 404, 405)},
          "B": {"alpha": 0.1, "seeds": (421, 422, 423, 424, 425)},
          "C": {"alpha": 1.0, "seeds": (426, 427, 428, 429, 430)}}
T_L, T_U = 100, 20
PGA_SAVE = (1, 5, 10, 20)
REF_REL_TOL = 1e-6
DISK_MIN_GB = 3.0

# Budget (preregistration section 9). Unit estimates in GPU seconds (RTX A4500 ledgers).
EST = {"M0": 346.0, "UPLOADS": 10.0, "RETRAIN": 325.0, "RO": 52.0, "A1": 97.0, "A2": 91.0,
       "A3_10": 32.0, "A3_5": 49.0, "PGA": 70.0, "EVAL_STATE": 2.0}
CAP_S = {"A": 2.0 * 3600, "B": 2.75 * 3600, "C": 2.75 * 3600}
TOTAL_CAP_S = 7.5 * 3600
EVAL_STATES = {"A_grid": 25, "A_deltaC": 5, "BC": 21}     # per seed

# sealed / Stage 1 evaluation keys -> canonical arm names
SEALED_EVAL_MAP = {"M0": "M0", "A100": "A100", "B100": "B100", "RO": "A0", "CFU:c01": "A1"}
STAGE1_EVAL_MAP = {"A2": "A2", "A3": "A3_10", "A3_mid": "A3_10_mid"}


class StopIntegrity(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    pass


class Refused(RuntimeError):
    pass


# --- budget ----------------------------------------------------------------------------------
def plan_items(block):
    """[(label, estimated seconds)] of a whole block, in execution order."""
    seeds = BLOCKS[block]["seeds"]
    it = []
    if block == "A":
        it.append(("A3_10_determinism/s401", EST["A3_10"]))
        for s in seeds:
            it += [(f"s{s}/M0_recompute", EST["M0"]), (f"s{s}/uploads", EST["UPLOADS"])]
        it += [(f"s{s}/C100", EST["RETRAIN"]) for s in seeds]
        it += [(f"s{s}/A3_5", EST["A3_5"]) for s in seeds]
        it += [(f"s{s}/PGA_P_k{k:g}", EST["PGA"]) for s in seeds for k in pga.KAPPA_GRID]
        it += [(f"s{s}/EVAL_grid", EVAL_STATES["A_grid"] * EST["EVAL_STATE"]) for s in seeds]
        it += [(f"s{s}/PGA_C", EST["PGA"]) for s in seeds]
        it += [(f"s{s}/EVAL_deltaC", EVAL_STATES["A_deltaC"] * EST["EVAL_STATE"]) for s in seeds]
    else:
        for s in seeds:
            it += [(f"s{s}/M0", EST["M0"]), (f"s{s}/uploads", EST["UPLOADS"]),
                   (f"s{s}/A100", EST["RETRAIN"]), (f"s{s}/B100", EST["RETRAIN"]),
                   (f"s{s}/C100", EST["RETRAIN"]), (f"s{s}/RO", EST["RO"]),
                   (f"s{s}/A1", EST["A1"]), (f"s{s}/A2", EST["A2"]),
                   (f"s{s}/A3_10", EST["A3_10"]), (f"s{s}/A3_5", EST["A3_5"]),
                   (f"s{s}/PGA_P", EST["PGA"]), (f"s{s}/PGA_C", EST["PGA"]),
                   (f"s{s}/EVAL", EVAL_STATES["BC"] * EST["EVAL_STATE"])]
    return it


def plan_seconds(block):
    return sum(e for _, e in plan_items(block))


def spent_by_previous_runs(out_root=OUT_ROOT):
    """GPU seconds in the ledgers of every earlier Stage 2 run directory (any block, any state)."""
    total = 0.0
    for d in sorted(Path(out_root).glob("stage2_*")):
        led = d / "ledger.jsonl"
        if led.is_file():
            for ln in led.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    total += float(json.loads(ln).get("seconds", 0.0))
    return total


class Budget:
    def __init__(self, block, prior_s):
        self.block, self.cap, self.prior, self.spent = block, CAP_S[block], float(prior_s), 0.0
        proj = plan_seconds(block)
        if proj > self.cap:
            raise BudgetStop(f"block {block} projection {proj:.0f}s exceeds its cap {self.cap:.0f}s")
        if self.prior + proj > TOTAL_CAP_S:
            raise BudgetStop(f"block {block} projection {proj:.0f}s + earlier Stage 2 runs "
                             f"{self.prior:.0f}s exceeds the 7.5 GPU-h total")

    def before(self, what, est):
        if self.spent + est > self.cap:
            raise BudgetStop(f"{what} (est {est:.0f}s) would exceed block {self.block} cap "
                             f"{self.cap:.0f}s (spent {self.spent:.0f}s)")
        if self.prior + self.spent + est > TOTAL_CAP_S:
            raise BudgetStop(f"{what} (est {est:.0f}s) would exceed the 7.5 GPU-h Stage 2 total "
                             f"(spent {self.prior + self.spent:.0f}s)")

    def add(self, dt):
        self.spent += float(dt)


# --- preflight ---------------------------------------------------------------------------------
def load_authorization(block, root="."):
    p = Path(root) / AUTH_DIR / f"stage2_{block}.json"
    if not p.is_file():
        raise Refused(f"execution of Block {block} is not authorized: {p.as_posix()} does not exist")
    a = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(a, dict) or tuple(sorted(a)) != tuple(sorted(AUTH_KEYS)):
        raise Refused(f"authorization keys must be exactly {sorted(AUTH_KEYS)}")
    if a["schema"] != 1 or a["stage"] != "N1-stage2" or a["block"] != block:
        raise Refused("authorization names another stage or block")
    if a["prereg_sha256"] != PREREG_SHA256:
        raise Refused("authorization does not name the frozen preregistration")
    if not a["authorized_by"] or not a["authorized_on"]:
        raise Refused("authorization lacks authorized_by / authorized_on")
    return {"file": p.as_posix(), "sha256": sha256_file(p), **a}


def check_prereg(root="."):
    got = sha256_file(Path(root) / PREREG)
    if got != PREREG_SHA256:
        raise Refused(f"preregistration changed: {got} != frozen {PREREG_SHA256}")
    return got


def run_dirs(block, out_root=OUT_ROOT):
    return sorted(Path(out_root).glob(f"stage2_{block}_*"))


def completed_run(block, out_root=OUT_ROOT):
    ds = run_dirs(block, out_root)
    if len(ds) != 1:
        raise Refused(f"Block {block}: expected exactly one run directory, found {len(ds)}")
    sp = ds[0] / "summary.json"
    s = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
    if not (s.get("completed") is True and s.get("integrity_ok") is True):
        raise Refused(f"Block {block} run {ds[0].name} is not completed with integrity")
    return ds[0], s


def check_order(block, out_root=OUT_ROOT):
    if run_dirs(block, out_root):
        raise Refused(f"Block {block} already has a run directory (no resume, no retry)")
    if block == "A":
        return {}
    a_dir, _ = completed_run("A", out_root)
    sel_p = a_dir / "kappa_selection.json"
    sel = json.loads(sel_p.read_text(encoding="utf-8"))
    req = {"A": a_dir.name, "kappa_selection_sha256": sha256_file(sel_p),
           "kappa_star": float(sel["kappa_star"])}
    if block == "C":
        b_dir, _ = completed_run("B", out_root)
        req["B"] = b_dir.name
    return req


def preflight(root, block):
    root = Path(root)
    for repo in (root, VALIDATED_REPO):
        if (repo / ".claude" / "settings.local.json").exists():
            raise Refused(f"{repo}/.claude/settings.local.json exists: stop and report")
    auth = load_authorization(block, root)
    prereg = check_prereg(root)
    cv = code_version(root)
    if cv["git_dirty"] is not False:
        raise Refused("FU-WATFA-n1 clone is not committed and clean")
    order = check_order(block, root / OUT_ROOT)
    checks = {"gpu": integrity.check_gpu(), "reboot": integrity.check_no_reboot_pending(),
              "data": str(integrity.check_data())}
    free = shutil.disk_usage(root).free / 1e9
    if free < DISK_MIN_GB:
        raise Refused(f"free disk {free:.1f} GB < {DISK_MIN_GB} GB")
    checks["free_gb"] = round(free, 1)
    return {"authorization": auth, "prereg_sha256": prereg, "code": cv, "order": order,
            "checks": checks}


def hash_tree(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


# --- building blocks ---------------------------------------------------------------------------
class Ctx:
    pass


def run_item(ctx, seed, registry, label, est, fn):
    ctx.budget.before(f"s{seed}/{label}", est)
    ctx.log.line(f"start s{seed}/{label}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with accepted_gate_view(seed, registry):
        res = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ctx.budget.add(dt)
    ctx.log.ledger({"item": f"s{seed}/{label}", "seconds": dt, "end_utc": store.now_utc()})
    return res, dt


def round_uploads(prev_state, t, manifest, train, fed_cfg, dev):
    """All 10 clients' round-t uploads from prev_state and their FedAvg (as in fedavg_all)."""
    weights = client_weights(manifest)
    state = tj._to(prev_state, dev)
    uploads = OrderedDict()
    for cid in weights:
        uploads[cid], st = local_train(state, train, manifest, cid, t, fed_cfg, device=dev)
        if st["num_examples"] != weights[cid] or st["round"] != t:
            raise StopIntegrity(f"round {t}: client {cid} stats do not match")
    return uploads, weights, fedavg_aggregate(uploads, dict(weights))


def pga_setup(m0_state, uploads, weights, manifest, seed):
    """w_u^T, w_ref (weighted) with the direct-aggregate check, radii, d0 (preregistration 1.3)."""
    leaver = manifest["leaver"]["client_id"]
    p_u = float(manifest["leaver"]["p_u"])
    if weights[leaver] / sum(weights.values()) != p_u:
        raise StopIntegrity("manifest p_u differs from n_u / n")
    w_u = OrderedDict((k, v.detach().cpu().clone()) for k, v in uploads[leaver].items())
    m0 = OrderedDict((k, v.detach().cpu()) for k, v in m0_state.items())
    w_ref = pga.reference_model(m0, w_u, p_u)
    ret = retained_client_ids(manifest)
    direct = fedavg_aggregate(OrderedDict((c, uploads[c]) for c in ret),
                              {c: weights[c] for c in ret})
    direct = OrderedDict((k, v.detach().cpu()) for k, v in direct.items())
    zero = OrderedDict((k, torch.zeros_like(v)) for k, v in direct.items())
    rel = pga.l2(w_ref, direct) / pga.l2(direct, zero)
    if not rel <= REF_REL_TOL:
        raise StopIntegrity(f"w_ref differs from the retained aggregate: rel L2 {rel:.3e}")
    dists = pga.random_distances(w_ref, seed)
    rad = pga.radii(dists)
    info = {"p_u": p_u, "leaver": leaver, "w_u_sha256": weights_sha256(w_u),
            "w_ref_sha256": weights_sha256(w_ref), "ref_vs_direct_rel_l2": rel,
            "random_distances": dists, "d0": pga.l2(w_ref, w_u), **rad}
    return w_u, w_ref, info


def run_pga(ctx, cell, seed, registry, label, kappa, delta_key):
    s = cell["setup"]
    tau, delta = kappa * s["d0"], s[delta_key]

    def go():
        try:
            unl, info = pga.pga_unlearn(cell["w_ref"], cell["w_u"], ctx.train, cell["m"], T_L,
                                        delta, tau, ctx.dev)
            saved = tj.retained_only(unl, T_L, T_U, set(PGA_SAVE), cell["m"], ctx.train,
                                     ctx.fed_cfg, ctx.rt_cfg, ctx.dev)
        except (pga.PGANumericalFailure, FloatingPointError, tj.IntegrityStop) as exc:
            return None, {"failed": {"type": type(exc).__name__, "message": str(exc)}}
        return {0: unl, **saved}, info
    (states, info), dt = run_item(ctx, seed, registry, label, EST["PGA"], go)
    info = dict(info, kappa=kappa, delta_rule=delta_key, seconds=dt)
    out = {}
    if states is not None:
        prefix = label.split("/")[-1]
        for r, st in states.items():
            out[f"{prefix}_r{r}"] = st
    return out, info


def save(ctx, cell, name, state, extra=None):
    meta = {"seed": cell["seed"], "alpha": cell["alpha"], "arm": name,
            "manifest_sha256": cell["minfo"]["manifest_sha256"], "code": ctx.cv}
    meta.update(extra or {})
    return store.save_state(ctx.run_dir / cell["dir"] / f"{name}.pt", state, meta)


def evaluate(ctx, cell, registry, label, states):
    def go():
        return {nm: metrics.evaluate_state(st, ctx.train, ctx.test, cell["m"], ctx.dev)
                for nm, st in states.items()}
    est = len(states) * EST["EVAL_STATE"]
    res, _ = run_item(ctx, cell["seed"], registry, label, est, go)
    return res


def retrain_c(ctx, cell, registry, init_hashes):
    view = OrderSeedView(cell["m"], part=2)
    init = theta_init(int(view.base_seed))
    prov = dict(view.provenance, theta_init_sha256=weights_sha256(init))
    if prov["theta_init_sha256"] in init_hashes:
        raise StopIntegrity(f"s{cell['seed']}: Retrain-C init equals Retrain* or Retrain-B init")

    def go():
        return tj.retained_only(init, 0, 100, {100}, cell["m"], ctx.train, ctx.fed_cfg,
                                ctx.rt_cfg, ctx.dev, view=view)
    saved, _ = run_item(ctx, cell["seed"], registry, "C100", EST["RETRAIN"], go)
    return saved[100], prov


# --- blocks ------------------------------------------------------------------------------------
def block_a(ctx):
    reg = Registry(root=ctx.root)
    seeds = BLOCKS["A"]["seeds"]
    cells_, integ, failures, pga_info = {}, {}, {}, {}
    for s in seeds:                                           # sealed + Stage 1 inputs
        with accepted_gate_view(s, reg):
            m, minfo = integrity.load_locked_manifest(s, ctx.train, ctx.root)
        c = {"seed": s, "alpha": 0.5, "m": m, "minfo": minfo, "dir": f"a0.5_s{s}", "st": {}}
        for nm in ("M0", "A100", "B100", "RO", "CFU_c01"):
            st, side = store.load_state(SEALED_S / f"seed_{s}" / f"{nm}.pt")
            if side["seed"] != s or side["manifest_sha256"] != minfo["manifest_sha256"]:
                raise StopIntegrity(f"s{s} {nm}: sealed sidecar seed/manifest mismatch")
            c["st"][nm], c[f"side_{nm}"] = st, side
        for nm in ("A2", "A3", "A3_mid"):
            st, side = store.load_state(ctx.root / STAGE1_RUN / f"seed_{s}" / f"{nm}.pt")
            if side["seed"] != s or side["manifest_sha256"] != minfo["manifest_sha256"]:
                raise StopIntegrity(f"s{s} {nm}: Stage 1 sidecar seed/manifest mismatch")
            c[f"side_{nm}"] = side
        rec = json.loads((SEALED_S / f"seed_{s}" / "M0.record.json").read_text("utf-8"))
        c["m0_hashes"] = rec["round_weights_sha256"]
        if len(c["m0_hashes"]) != 101 or c["m0_hashes"][-1] != c["side_M0"]["weights_sha256"]:
            raise StopIntegrity(f"s{s}: sealed M0 record is not 101 round hashes ending at M0")
        c["sealed_evals"] = json.loads((SEALED_S / f"seed_{s}" / "evals.json")
                                       .read_text("utf-8"))["evals"]
        c["stage1_evals"] = json.loads((ctx.root / STAGE1_RUN / f"seed_{s}" / "evals.json")
                                       .read_text("utf-8"))["evals"]
        cells_[s] = c
        integ[s] = {"manifest": minfo}
    ctx.log.line("Block A inputs loaded and hash-verified")

    def refs(c):
        return tj.make_refs(c["st"]["M0"], f"rc1/S/s{c['seed']}/M0", c["m"], ctx.dev)

    # 1. A3(10+10) determinism on seed 401
    c = cells_[401]
    res, _ = run_item(ctx, 401, reg, "A3_10_determinism", EST["A3_10"], lambda: arms.separated_trajectory(
        c["st"]["M0"], T_L, 10, 10, refs(c), ctx.train, c["m"], ctx.cfg, ctx.fed_cfg, ctx.rt_cfg,
        ctx.dev))
    ok = (res["failed"] is None
          and weights_sha256(res["final_state"]) == c["side_A3"]["weights_sha256"]
          and weights_sha256(res["after_forget_state"]) == c["side_A3_mid"]["weights_sha256"])
    integ[401]["A3_10_determinism"] = ok
    ctx.log.line(f"A3(10+10) determinism s401: {'EQUAL' if ok else 'MISMATCH'}")
    if not ok:
        raise StopIntegrity("A3(10+10) re-run differs from Stage 1 A3 on seed 401")

    # 2. M0 recompute (all 101 round hashes), round-100 uploads, PGA setup
    for s in seeds:
        c = cells_[s]
        h = []
        saved, _ = run_item(ctx, s, reg, "M0_recompute", EST["M0"], lambda: tj.fedavg_all(
            c["m"], ctx.train, ctx.fed_cfg, T_L, {T_L - 1, T_L}, ctx.dev, hashes_out=h))
        ok = h == c["m0_hashes"] and weights_sha256(saved[T_L]) == c["side_M0"]["weights_sha256"]
        integ[s]["M0_recompute_equal"] = ok
        ctx.log.line(f"M0 recompute s{s}: {'EQUAL' if ok else 'MISMATCH'}")
        if not ok:
            raise StopIntegrity(f"M0 recompute differs from the sealed record on seed {s}")
        (ups, w, agg), _ = run_item(ctx, s, reg, "uploads", EST["UPLOADS"], lambda: round_uploads(
            saved[T_L - 1], T_L, c["m"], ctx.train, ctx.fed_cfg, ctx.dev))
        if weights_sha256(agg) != c["side_M0"]["weights_sha256"]:
            raise StopIntegrity(f"s{s}: round-100 uploads do not re-aggregate to M0")
        c["w_u"], c["w_ref"], c["setup"] = pga_setup(c["st"]["M0"], ups, w, c["m"], s)
        integ[s]["uploads_reaggregate_equal"] = True
        save(ctx, c, "M0_r99", saved[T_L - 1], {"global_round": T_L - 1})
        save(ctx, c, "L100", c["w_u"], {"global_round": T_L, "kind": "leaver_upload"})
        store.write_json(ctx.run_dir / c["dir"] / "pga_setup.json", c["setup"])

    # 3. Retrain-C   4. A3(5+15)
    new = {s: {} for s in seeds}
    for s in seeds:
        c = cells_[s]
        inits = {c["side_A100"]["provenance"]["theta_init_sha256"],
                 c["side_B100"]["provenance"]["theta_init_sha256"]}
        new[s]["C100"], prov = retrain_c(ctx, c, reg, inits)
        save(ctx, c, "C100", new[s]["C100"], {"global_round": 100, "provenance": prov})
        integ[s]["init_distinct"] = True
    for s in seeds:
        c = cells_[s]
        res, _ = run_item(ctx, s, reg, "A3_5", EST["A3_5"], lambda: arms.separated_trajectory(
            c["st"]["M0"], T_L, 5, 15, refs(c), ctx.train, c["m"], ctx.cfg, ctx.fed_cfg,
            ctx.rt_cfg, ctx.dev))
        if res["failed"]:
            failures[f"s{s}/A3_5"] = res["failed"]
        else:
            new[s]["A3_5"], new[s]["A3_5_mid"] = res["final_state"], res["after_forget_state"]

    # 5. PGA kappa grid with delta_P
    grid_failed = set()
    for s in seeds:
        c = cells_[s]
        pga_info[s] = {}
        for k in pga.KAPPA_GRID:
            st, info = run_pga(ctx, c, s, reg, f"PGA_P_k{k:g}", k, "delta_P")
            pga_info[s][f"P_k{k:g}"] = info
            if "failed" in info:
                failures[f"s{s}/PGA_P_k{k:g}"] = info["failed"]
                grid_failed.add(k)
            new[s].update(st)

    # 6. evaluation (grid) + re-evaluation of sealed A100 / B100
    evals = {}
    for s in seeds:
        c = cells_[s]
        re_ = evaluate(ctx, c, reg, "EVAL_grid", {**new[s], "A100": c["st"]["A100"],
                                                    "B100": c["st"]["B100"]})
        for k in ("A100", "B100"):
            if json.dumps(re_[k], sort_keys=True) != json.dumps(c["sealed_evals"][k], sort_keys=True):
                raise StopIntegrity(f"s{s}: re-evaluation of {k} differs from sealed evals.json")
        evals[s] = re_
    # 7. kappa selection (preregistration 1.4)
    scores = {k: [metrics.tow_variant(evals[s][f"PGA_P_k{k:g}_r20"], evals[s]["A100"], "A")
                  for s in seeds if f"PGA_P_k{k:g}_r20" in evals[s]]
              for k in pga.KAPPA_GRID if k not in grid_failed}
    sel = an.select_kappa(scores, failed=sorted(grid_failed))
    store.write_json(ctx.run_dir / "kappa_selection.json", sel)
    ks = sel["kappa_star"]
    ctx.log.line(f"kappa* = {ks:g} (medians {sel['median_scores']})")

    # 8. PGA(kappa*, delta_C) + evaluation
    for s in seeds:
        c = cells_[s]
        st, info = run_pga(ctx, c, s, reg, "PGA_C", ks, "delta_C")
        pga_info[s]["C"] = info
        if "failed" in info:
            failures[f"s{s}/PGA_C"] = info["failed"]
        new[s].update(st)
        evals[s].update(evaluate(ctx, c, reg, "EVAL_deltaC", st) if st else {})

    # 9. save states and canonical evals
    for s in seeds:
        c = cells_[s]
        for nm, st in new[s].items():
            if nm != "C100":                             # saved with provenance in step 3
                save(ctx, c, nm, st)
        canon = {SEALED_EVAL_MAP[k]: v for k, v in c["sealed_evals"].items() if k in SEALED_EVAL_MAP}
        canon.update({STAGE1_EVAL_MAP[k]: v for k, v in c["stage1_evals"].items()
                      if k in STAGE1_EVAL_MAP})
        canon.update(evals[s])
        for r in (0,) + PGA_SAVE:
            src_nm = f"PGA_P_k{ks:g}_r{r}"
            if src_nm in evals[s]:
                canon[f"PGA_P_r{r}"] = evals[s][src_nm]
        store.write_json(ctx.run_dir / c["dir"] / "evals.json",
                         {"seed": s, "alpha": 0.5, "kappa_star": ks, "evals": canon})
        store.write_json(ctx.run_dir / c["dir"] / "pga_runs.json", pga_info[s])
    return {"integrity": integ, "failures": failures, "kappa_star": ks}


def block_bc(ctx, block, kappa_star):
    reg = N1Registry(root=ctx.root)
    alpha = BLOCKS[block]["alpha"]
    integ, failures = {}, {}
    for s in BLOCKS[block]["seeds"]:
        if reg.alpha_of(s) != alpha:
            raise StopIntegrity(f"seed {s} is not an alpha {alpha} seed")
        with accepted_gate_view(s, reg):
            m, minfo = n1_manifest(s, ctx.train, reg, ctx.root)
        c = {"seed": s, "alpha": alpha, "m": m, "minfo": minfo, "dir": f"a{alpha:g}_s{s}"}
        integ[s] = {"manifest": minfo}
        st = {}
        h = []
        saved, _ = run_item(ctx, s, reg, "M0", EST["M0"], lambda: tj.fedavg_all(
            m, ctx.train, ctx.fed_cfg, T_L, {T_L - 1, T_L}, ctx.dev, hashes_out=h))
        st["M0"] = saved[T_L]
        save(ctx, c, "M0", st["M0"], {"global_round": T_L})
        save(ctx, c, "M0_r99", saved[T_L - 1], {"global_round": T_L - 1})
        store.write_json(ctx.run_dir / c["dir"] / "M0.record.json", {"round_weights_sha256": h})
        (ups, w, agg), _ = run_item(ctx, s, reg, "uploads", EST["UPLOADS"], lambda: round_uploads(
            saved[T_L - 1], T_L, m, ctx.train, ctx.fed_cfg, ctx.dev))
        if weights_sha256(agg) != weights_sha256(st["M0"]):
            raise StopIntegrity(f"s{s}: round-100 uploads do not re-aggregate to M0")
        integ[s]["uploads_reaggregate_equal"] = True
        c["w_u"], c["w_ref"], c["setup"] = pga_setup(st["M0"], ups, w, m, s)
        save(ctx, c, "L100", c["w_u"], {"global_round": T_L, "kind": "leaver_upload"})
        store.write_json(ctx.run_dir / c["dir"] / "pga_setup.json", c["setup"])
        inits = set()
        for nm, replica in (("A100", False), ("B100", True)):
            (saved_r, prov), _ = run_item(ctx, s, reg, nm, EST["RETRAIN"], lambda: tj.retrain(
                m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, (100,), ctx.dev, replica=replica))
            st[nm] = saved_r[100]
            if prov["theta_init_sha256"] in inits:
                raise StopIntegrity(f"s{s}: {nm} init equals an earlier replica's init")
            inits.add(prov["theta_init_sha256"])
            save(ctx, c, nm, st[nm], {"global_round": 100, "provenance": prov})
        st["C100"], prov = retrain_c(ctx, c, reg, inits)
        save(ctx, c, "C100", st["C100"], {"global_round": 100, "provenance": prov})
        integ[s]["init_distinct"] = True
        saved_ro, _ = run_item(ctx, s, reg, "RO", EST["RO"], lambda: tj.retained_only(
            st["M0"], T_L, T_U, {T_U}, m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, ctx.dev))
        st["A0"] = saved_ro[T_U]

        def refs():
            return tj.make_refs(st["M0"], f"n1/S2/a{alpha:g}/s{s}/M0", m, ctx.dev)
        r1, _ = run_item(ctx, s, reg, "A1", EST["A1"], lambda: tj.cfu_trajectory(
            st["M0"], T_L, T_U, refs(), ctx.train, m, ctx.cfg, ctx.fed_cfg, ctx.dev))
        store.write_json(ctx.run_dir / c["dir"] / "A1.record.json",
                         {"failed": r1.failed, "round_post_sha256": r1.round_hashes})
        if r1.failed:
            failures[f"s{s}/A1"] = r1.failed
        else:
            st["A1"] = r1.final_state
        r2, _ = run_item(ctx, s, reg, "A2", EST["A2"], lambda: arms.weighted_cfu_trajectory(
            st["M0"], T_L, T_U, refs(), ctx.train, m, ctx.cfg, ctx.fed_cfg, ctx.dev, "full"))
        if r2["failed"]:
            failures[f"s{s}/A2"] = r2["failed"]
        else:
            st["A2"] = r2["final_state"]
        for nm, tf, tr in (("A3_10", 10, 10), ("A3_5", 5, 15)):
            r3, _ = run_item(ctx, s, reg, nm, EST[nm], lambda: arms.separated_trajectory(
                st["M0"], T_L, tf, tr, refs(), ctx.train, m, ctx.cfg, ctx.fed_cfg, ctx.rt_cfg,
                ctx.dev))
            if r3["failed"]:
                failures[f"s{s}/{nm}"] = r3["failed"]
            else:
                st[nm], st[f"{nm}_mid"] = r3["final_state"], r3["after_forget_state"]
        info_all = {}
        for nm, key in (("PGA_P", "delta_P"), ("PGA_C", "delta_C")):
            out, info = run_pga(ctx, c, s, reg, nm, kappa_star, key)
            info_all[nm] = info
            if "failed" in info:
                failures[f"s{s}/{nm}"] = info["failed"]
            st.update(out)
        store.write_json(ctx.run_dir / c["dir"] / "pga_runs.json", info_all)
        for nm, state in st.items():
            if nm not in ("M0", "A100", "B100", "C100"):
                save(ctx, c, nm, state)
        ev = evaluate(ctx, c, reg, "EVAL", st)
        store.write_json(ctx.run_dir / c["dir"] / "evals.json",
                         {"seed": s, "alpha": alpha, "kappa_star": kappa_star, "evals": ev})
    return {"integrity": integ, "failures": failures, "kappa_star": kappa_star}


# --- main --------------------------------------------------------------------------------------
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in BLOCKS:
        raise Refused("usage: python -m n1.stage2 A|B|C (no other arguments)")
    block = argv[0]
    root = Path(".").resolve()
    t_start = time.perf_counter()
    pre = preflight(root, block)
    prior = spent_by_previous_runs(root / OUT_ROOT)
    ctx = Ctx()
    ctx.root, ctx.cv, ctx.dev = root, pre["code"], "cuda"
    ctx.budget = Budget(block, prior)
    with integrity.InstanceLock(root / OUT_ROOT):
        ctx.run_dir = root / OUT_ROOT / f"stage2_{block}_{store.now_utc().replace(':', '')}"
        if ctx.run_dir.exists():
            raise Refused(f"{ctx.run_dir} exists")
        ctx.log = store.Log(LOG_DIR / f"{ctx.run_dir.name}.log", ctx.run_dir / "ledger.jsonl")
        inputs = {"sealed_S": SEALED_S, "stage1": root / STAGE1_RUN}
        before = {k: hash_tree(v) for k, v in inputs.items()}
        store.write_json(ctx.run_dir / "inputs_hashes_before.json", before)
        configure_determinism()
        ctx.fed_cfg, _ = load_config(root / "configs/fedavg.json")
        ctx.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
        base_cfg, base_info = cells.load_base_config(root)
        ctx.cfg = cells.cell_config(base_cfg, "c01")
        desc = cells.describe(ctx.cfg)
        if desc["cfu_config_sha256"] != C01_SHA256:
            raise StopIntegrity("c01 config hash differs from the sealed CFU_c01 sidecar")
        ctx.train = CIFAR10Local(integrity.DATA_DIR, train=True)
        ctx.test = CIFAR10Local(integrity.DATA_DIR, train=False)
        header = {"stage": "N1-stage2", "block": block, "alpha": BLOCKS[block]["alpha"],
                  "seeds": list(BLOCKS[block]["seeds"]), "preflight": pre,
                  "budget": {"block_cap_s": CAP_S[block], "total_cap_s": TOTAL_CAP_S,
                             "block_projection_s": plan_seconds(block),
                             "earlier_stage2_runs_s": prior},
                  "cfu_config": desc, "base_cfu_config": base_info,
                  "n1_registry_sha256": N1Registry(root=root).sha256,
                  "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                  "started_utc": store.now_utc()}
        store.write_json(ctx.run_dir / "run.json", header)
        ctx.log.line(f"N1 stage 2 block {block} started in {ctx.run_dir}")
        summary = {"completed": False, "integrity_ok": False}
        try:
            if block == "A":
                res = block_a(ctx)
            else:
                res = block_bc(ctx, block, pre["order"]["kappa_star"])
            after = {k: hash_tree(v) for k, v in inputs.items()}
            store.write_json(ctx.run_dir / "inputs_hashes_after.json", after)
            unchanged = before == after
            if not unchanged:
                raise StopIntegrity("a read-only input directory changed during the run")
            summary.update(res, completed=True, integrity_ok=True, inputs_unchanged=True)
        except BaseException as exc:
            summary.update(stopped={"type": type(exc).__name__, "message": str(exc)})
            raise
        finally:
            summary.update(gpu_seconds=ctx.budget.spent, gpu_hours=ctx.budget.spent / 3600.0,
                           process_wall_seconds=time.perf_counter() - t_start,
                           finished_utc=store.now_utc())
            store.write_json(ctx.run_dir / "summary.json", json.loads(json.dumps(
                summary, default=str)))
            ctx.log.line(f"N1 stage 2 block {block} end: completed={summary['completed']} "
                         f"GPU {ctx.budget.spent:.0f}s")
    print(f"N1 stage 2 block {block} completed: {ctx.run_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"N1 STAGE 2 STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
              file=sys.stderr)
        sys.exit(3)
