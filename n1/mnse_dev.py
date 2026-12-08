"""MNSE development stage: dev reference cells + frozen kill tests K0 and K1 (n1/MNSE_SPEC.md).

    python -m n1.mnse_dev           (no arguments; refuses without the authorization file)

Seeds 406 (alpha 0.5) and 407 (alpha 1.0) ONLY, through n1.mnse_registry. GPU cap 1.5 h.
Order (cheapest kill first): M0 for both seeds -> K0 at M0 (stop on failure) -> eta rule ->
reference cells (uploads, Retrain*, Retrain-B, Retrain-C, RO, PGA_P kappa*=2) -> K1 (one full
MNSE run per seed: erasure from M0 + 20 plain FedAvg rounds) -> evaluation and K1 decision.
K0 uses a class-matched sample of RETAINED-client validation data as unseen leaver-class data
(never used by MNSE); the CIFAR-10 test split is used only in the final evaluation.
"""

import json
import shutil
import statistics as stt
import subprocess
import sys
import time
import traceback
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import n1  # noqa: F401
import numpy as np
import torch

from src.checkpoint import code_version, weights_sha256
from src.config import load_config
from src.data import CIFAR10Local
from src.env import configure_determinism
from src.retrain import load_retrain_config

from rc1 import integrity, metrics, store, trajectories as tj
from rc1.metrics import eval_indices
from rc1.registry import accepted_gate_view, sha256_file

from n1 import mcgr, mnse, stage2
from n1.analyze_mcgr import member_stats, test_nonmembers
from n1.analyze_stage2 import refs as band_refs
from n1.mnse_registry import MNSERegistry, load_locked_manifest
from n1.pga import n1_derive_seed

SPEC = Path("n1/MNSE_SPEC.md")
SPEC_SHA256 = "315d7f4b21836270f8ee1a04eb7725caf6263ef3aec5d3f23066b67d866d7db9"
AUTH = Path("n1/authorizations/mnse_dev.json")
OUT_ROOT = Path("outputs/n1")
SEEDS = OrderedDict([(406, 0.5), (407, 1.0)])
FORBIDDEN = set(range(431, 461)) | set(range(201, 211)) | set(range(401, 406)) \
    | set(range(421, 431))
T_L, T_U = 100, 20
KAPPA_STAR = 2.0
KAPPA_FILE = Path("outputs/n1/stage2_A_2026-11-24T115820Z/kappa_selection.json")
CAP_S = 1.5 * 3600 - 120
EST = {"M0": 340.0, "UPLOADS": 10.0, "RETRAIN": 300.0, "RO": 60.0, "PGA": 70.0,
       "K0": 150.0, "K1": 400.0, "EVAL": 60.0}
ETA_GRID = (0.05, 0.1, 0.2)
M_GRID = (7, 14, 28)            # minibatch gradients per retained client -> r = 63, 126, 252
K0_LAMBDA = 0.05


class Refused(RuntimeError):
    pass


class StopIntegrity(RuntimeError):
    pass


class Budget:
    def __init__(self, cap):
        self.cap, self.spent = cap, 0.0

    def before(self, what, est):
        if self.spent + est > self.cap:
            raise stage2.BudgetStop(f"{what} (est {est:.0f}s) would exceed the cap "
                                    f"{self.cap:.0f}s (spent {self.spent:.0f}s)")

    def add(self, dt):
        self.spent += float(dt)


def preflight(root):
    for repo in (root, stage2.VALIDATED_REPO):
        if (repo / ".claude" / "settings.local.json").exists():
            raise Refused(f"{repo}/.claude/settings.local.json exists: stop and report")
    if SPEC_SHA256 is None or sha256_file(root / SPEC) != SPEC_SHA256:
        raise Refused("MNSE_SPEC.md hash does not match the frozen value")
    if not (root / AUTH).exists():
        raise Refused(f"{AUTH} missing: the development stage is not authorized")
    auth = json.loads((root / AUTH).read_text("utf-8"))
    if auth.get("spec_sha256") != SPEC_SHA256 or auth.get("seeds") != list(SEEDS):
        raise Refused("authorization does not name the frozen spec and the development seeds")
    if set(SEEDS) & FORBIDDEN:
        raise Refused("forbidden seed in plan")
    cv = code_version(root)
    if cv["git_dirty"] is not False:
        raise Refused("repository is not committed and clean")
    prior = prior_runs(root)
    reg = MNSERegistry(root)
    for s, a in SEEDS.items():
        if reg.alpha_of(s) != a:
            raise Refused(f"seed {s} is not the alpha {a} development seed")
    if json.loads((root / KAPPA_FILE).read_text("utf-8"))["kappa_star"] != KAPPA_STAR:
        raise Refused("Stage 2 kappa* differs")
    checks = {"gpu": integrity.check_gpu(), "reboot": integrity.check_no_reboot_pending(),
              "data": str(integrity.check_data()),
              "free_gb": round(shutil.disk_usage(root).free / 1e9, 1)}
    return {"auth": auth, "spec_sha256": SPEC_SHA256, "code": cv, "registry_sha256": reg.sha256,
            "checks": checks, "prior_runs": prior}, reg


def prior_runs(root):
    """Earlier mnse_dev run directories. A re-run is allowed only after an engineering stop
    that produced NO kill-test measurement (no k0.json / k1.json, not completed); their GPU
    seconds count against the same cap, and their M0 round hashes must be reproduced."""
    out = []
    for d in sorted((root / OUT_ROOT).glob("mnse_dev_*")):
        sp = d / "summary.json"
        sm = json.loads(sp.read_text("utf-8")) if sp.is_file() else {}
        if sm.get("completed") or (d / "k0.json").exists() or (d / "k1.json").exists():
            raise Refused(f"{d.name} produced kill-test results or completed: no re-run")
        if not sm.get("stopped"):
            raise Refused(f"{d.name} has no recorded stop: refusing")
        m0 = {}
        for s, a in SEEDS.items():
            rp = d / f"a{a:g}_s{s}" / "M0.record.json"
            if rp.is_file():
                m0[s] = json.loads(rp.read_text("utf-8"))["round_weights_sha256"]
        out.append({"dir": d.name, "gpu_seconds": float(sm.get("gpu_seconds", 0.0)),
                    "stopped": sm["stopped"], "m0_round_hashes": m0})
    return out


def class_matched(pool_idx, labels, yD, seed, purpose, n_max=3000):
    """Class-matched sample (leaver training class shares) from a pool of indices."""
    rng = np.random.default_rng(n1_derive_seed(int(seed), purpose))
    lab = np.asarray(labels)[np.asarray(pool_idx)]
    pool_idx = np.asarray(pool_idx)
    n = min(n_max, len(yD))
    out = []
    for k in range(10):
        nk = int(round(n * float((yD == k).float().mean())))
        pk = pool_idx[lab == k]
        if nk and len(pk):
            out.extend(rng.choice(pk, min(nk, len(pk)), replace=False).tolist())
    return sorted(out)


# --- K0 ------------------------------------------------------------------------------------------
def _dot(a, b):
    return float((a * b).sum())


@torch.no_grad()
def _set_losses(state, sets, dev):
    m = mcgr._model(state, dev, False)
    out = {}
    for nm, (x, y, w) in sets.items():
        l, c = mcgr.per_sample(m, x, y)
        out[nm] = {"loss": float((w * l).sum()), "acc": float((w * c).sum())}
    return out


def k0(state, L, R, xU, yU, dev):
    state = OrderedDict((k, v.to(dev)) for k, v in state.items())
    names = mnse._names_shapes(state)
    nU, nR = len(yU), len(R.yg)
    uU = torch.full((nU,), 1.0 / nU, dtype=torch.float64, device=dev)
    uR = torch.full((nR,), 1.0 / nR, dtype=torch.float64, device=dev)
    gD = mnse.weighted_grad(state, L.xD, L.yD, L.wD, dev)
    gU = mnse.weighted_grad(state, xU, yU, uU, dev)
    gR = mnse.weighted_grad(state, R.xg, R.yg, uR, dev)
    lD, lV = mnse._losses(state, L, dev)
    wq = mnse.member_weights(lD, L.wD, lV, "quantile")
    hq = mnse.weighted_grad(state, L.xD, L.yD, wq, dev)
    G = R.sketch(state, max(M_GRID), 32, "k0")
    nC = len(R.ids)
    bases = {}
    for mm in M_GRID:
        cols = [c * max(M_GRID) + b for c in range(nC) for b in range(mm)]
        U, info = mnse.basis(G[:, cols], 1e-4)
        bases[mm * nC] = (U, info)
    del G
    dirs = OrderedDict([("RAW", (gD, gD)), ("NOPROJ", (hq, hq))])
    for r, (U, _) in bases.items():
        dirs[f"UNIFORM_r{r}"] = (mnse.project_out(gD, U), gD)
        dirs[f"MNSE_r{r}"] = (mnse.project_out(hq, U), hq)
    first = OrderedDict()
    for nm, (d, src) in dirs.items():
        dD = _dot(d, gD)
        first[nm] = {"s_U": _dot(d, gU) / dD if dD else None,
                     "s_R": _dot(d, gR) / dD if dD else None,
                     "dot_gD_sign": 1 if dD > 0 else -1,
                     "norm_ratio": float(d.norm() / src.norm()),
                     "cos_d_gD": dD / float(d.norm() * gD.norm())}
    ws = float(wq.sum())
    top = torch.sort(wq, descending=True).values
    conc = {"active_frac": float((wq > 0).double().mean()),
            "neff_frac": ws * ws / float((wq * wq).sum()) / len(wq),
            "top10pct_mass": float(top[: max(1, len(top) // 10)].sum()) / ws,
            "uniform_neff_frac": float(L.wD.sum()) ** 2 / float((L.wD ** 2).sum()) / len(L.wD)}
    sets = {"D": (L.xD, L.yD, L.wD), "U": (xU, yU, uU), "R": (R.xg, R.yg, uR),
            "Vchk": (L.xVc, L.yVc, torch.full((len(L.yVc),), 1.0 / len(L.yVc),
                                              dtype=torch.float64, device=dev))}
    base = _set_losses(state, sets, dev)
    x0 = mnse.flat(state, names)
    finite = OrderedDict()
    rest = OrderedDict()
    for nm in ("RAW", "NOPROJ", "UNIFORM_r252", "MNSE_r252"):
        d = dirs[nm][0]
        u = d / d.norm()
        finite[nm] = {}
        for lam in ETA_GRID:
            st = mnse.unflat(x0 + lam * u, names, state)
            ls = _set_losses(st, sets, dev)
            dL = {k: ls[k]["loss"] - base[k]["loss"] for k in ls}
            dA = {k: ls[k]["acc"] - base[k]["acc"] for k in ls}
            finite[nm][str(lam)] = {
                "dL": dL, "dAcc": dA,
                "s_fin_U": dL["U"] / dL["D"] if dL["D"] != 0 else None,
                "dGamma_U": dL["U"] - dL["D"],
                "guard_ok": (dA["Vchk"] >= -0.02) and (dL["R"] <= 0.01)}
        if nm in ("RAW", "UNIFORM_r252", "MNSE_r252"):
            st = mnse.unflat(x0 + K0_LAMBDA * u, names, state)
            g1 = mnse.weighted_grad(st, R.xg, R.yg, uR, dev)
            rest[nm] = {"curv_along_u": _dot(g1 - gR, u) / K0_LAMBDA,
                        "restoring_norm": float((g1 - gR).norm()) / K0_LAMBDA}
    gp = mcgr.gap(state, L, dev, 200, torch.Generator().manual_seed(0))
    return {"first_order": first, "finite": finite, "restoring": rest, "concentration": conc,
            "bases": {str(r): info for r, (_, info) in bases.items()},
            "gap_M0": gp, "n_unseen": nU, "n_rguard": nR}


def k0_decide(res):
    """Frozen K0 kill criteria (MNSE_SPEC.md section 5), MNSE_r252 at lambda = 0.05."""
    out = {}
    for s, r in res.items():
        f = r["first_order"]["MNSE_r252"]
        fin = r["finite"]["MNSE_r252"][str(K0_LAMBDA)]
        dLD = fin["dL"]["D"]
        c = {"K0a_first_order_sU_le_0.5": f["s_U"] is not None and f["dot_gD_sign"] > 0
             and f["s_U"] <= 0.5,
             "K0b_finite_dLD_pos_and_sfin_le_0.5": dLD > 0 and fin["s_fin_U"] <= 0.5,
             "K0c_norm_ratio_ge_0.05": f["norm_ratio"] >= 0.05,
             "K0d_dLR_le_0.25_dLD": dLD > 0 and fin["dL"]["R"] <= 0.25 * dLD}
        c["pass"] = all(c.values())
        out[str(s)] = c
    return {"per_seed": out, "pass": all(v["pass"] for v in out.values())}


def eta_rule(res):
    """Largest lambda in ETA_GRID whose single MNSE_r252 step from M0 passes both guards on both
    development seeds; 0.05 if none (frozen rule, MNSE_SPEC.md section 4)."""
    ok = [lam for lam in ETA_GRID
          if all(r["finite"]["MNSE_r252"][str(lam)]["guard_ok"] for r in res.values())]
    return max(ok) if ok else ETA_GRID[0]


# --- main ----------------------------------------------------------------------------------------
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        raise Refused("usage: python -m n1.mnse_dev (no arguments)")
    root = Path(".").resolve()
    pre, reg = preflight(root)
    configure_determinism()
    ctx = stage2.Ctx()
    ctx.root, ctx.dev, ctx.cv = root, "cuda", pre["code"]
    ctx.budget = Budget(CAP_S)
    ctx.budget.spent = sum(p["gpu_seconds"] for p in pre["prior_runs"])
    ctx.prior = pre["prior_runs"]
    ctx.fed_cfg, _ = load_config(root / "configs/fedavg.json")
    ctx.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
    ctx.train = CIFAR10Local(integrity.DATA_DIR, train=True)
    ctx.test = CIFAR10Local(integrity.DATA_DIR, train=False)
    with integrity.InstanceLock(root / OUT_ROOT):
        ctx.run_dir = root / OUT_ROOT / f"mnse_dev_{store.now_utc().replace(':', '')}"
        ctx.run_dir.mkdir(parents=False, exist_ok=False)
        ctx.log = store.Log(stage2.LOG_DIR / f"{ctx.run_dir.name}.log",
                            ctx.run_dir / "ledger.jsonl")
        store.write_json(ctx.run_dir / "run.json", {"preflight": pre, "cap_s": CAP_S,
                                                    "gpu": torch.cuda.get_device_name(0),
                                                    "torch": torch.__version__,
                                                    "started_utc": store.now_utc()})
        summary = {"completed": False}
        try:
            summary.update(run(ctx, reg))
            summary["completed"] = True
        except BaseException as exc:
            summary["stopped"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            prior_s = sum(p["gpu_seconds"] for p in ctx.prior)
            summary.update(gpu_seconds=ctx.budget.spent - prior_s,
                           gpu_seconds_cumulative_incl_prior=ctx.budget.spent,
                           gpu_hours=ctx.budget.spent / 3600,
                           finished_utc=store.now_utc())
            store.write_json(ctx.run_dir / "summary.json",
                             json.loads(json.dumps(summary, default=str)))
            ctx.log.line(f"MNSE dev end: {summary.get('decision')} GPU {ctx.budget.spent:.0f}s")
    print(f"MNSE dev finished: {ctx.run_dir}")
    return 0


def _save(ctx, cell, name, state, extra=None):
    meta = {"seed": cell["seed"], "alpha": cell["alpha"], "arm": name,
            "manifest_sha256": cell["minfo"]["manifest_sha256"], "code": ctx.cv}
    meta.update(extra or {})
    return store.save_state(ctx.run_dir / cell["dir"] / f"{name}.pt", state, meta)


def run(ctx, reg):
    cells = OrderedDict()
    # 1. M0 for both seeds
    for s, a in SEEDS.items():
        with accepted_gate_view(s, reg):
            m, minfo = load_locked_manifest(s, ctx.train, reg, ctx.root)
        c = {"seed": s, "alpha": a, "m": m, "minfo": minfo, "dir": f"a{a:g}_s{s}", "st": {}}
        (ctx.run_dir / c["dir"]).mkdir()
        h = []
        saved, _ = stage2.run_item(ctx, s, reg, "M0", EST["M0"], lambda: tj.fedavg_all(
            m, ctx.train, ctx.fed_cfg, T_L, {T_L - 1, T_L}, ctx.dev, hashes_out=h))
        c["st"]["M0"], c["M0_r99"] = saved[T_L], saved[T_L - 1]
        for p in getattr(ctx, "prior", []):
            if s in p["m0_round_hashes"] and p["m0_round_hashes"][s] != h:
                raise StopIntegrity(f"s{s}: M0 differs from the earlier stopped run {p['dir']}")
        _save(ctx, c, "M0", c["st"]["M0"], {"global_round": T_L})
        store.write_json(ctx.run_dir / c["dir"] / "M0.record.json", {"round_weights_sha256": h})
        cells[s] = c

    # 2. K0 at M0
    k0res = {}
    for s, c in cells.items():
        def go():
            L = mcgr.LeaverData(ctx.train, c["m"], s, ctx.dev, True)
            R = mnse.RetainedData(ctx.train, c["m"], s, ctx.dev)
            idx = eval_indices(c["m"])
            un = class_matched(idx["r_val"], ctx.train.labels, L.yD.cpu(), s, "n1_mnse_k0_unseen")
            xU, yU = mcgr._tensors(ctx.train, un, ctx.dev)
            return k0(c["st"]["M0"], L, R, xU, yU, ctx.dev)
        k0res[s], _ = stage2.run_item(ctx, s, reg, "K0", EST["K0"], go)
    dec0 = k0_decide(k0res)
    eta = eta_rule(k0res)
    store.write_json(ctx.run_dir / "k0.json", json.loads(json.dumps(
        {"results": k0res, "decision": dec0, "eta_selected": eta}, default=float)))
    ctx.log.line(f"K0 {'PASS' if dec0['pass'] else 'FAIL'}; eta = {eta}")
    if not dec0["pass"]:
        return {"decision": "K0_FAIL", "k0": dec0, "eta_selected": eta}

    # 3. reference cells
    for s, c in cells.items():
        m = c["m"]
        (ups, w, agg), _ = stage2.run_item(ctx, s, reg, "uploads", EST["UPLOADS"],
                                           lambda: stage2.round_uploads(
                                               c["M0_r99"], T_L, m, ctx.train, ctx.fed_cfg,
                                               ctx.dev))
        if weights_sha256(agg) != weights_sha256(c["st"]["M0"]):
            raise StopIntegrity(f"s{s}: round-100 uploads do not re-aggregate to M0")
        c["w_u"], c["w_ref"], c["setup"] = stage2.pga_setup(c["st"]["M0"], ups, w, m, s)
        inits = set()
        for nm, replica in (("A100", False), ("B100", True)):
            (sv, prov), _ = stage2.run_item(ctx, s, reg, nm, EST["RETRAIN"], lambda: tj.retrain(
                m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, (100,), ctx.dev, replica=replica))
            if prov["theta_init_sha256"] in inits:
                raise StopIntegrity(f"s{s}: {nm} init equals an earlier replica's init")
            inits.add(prov["theta_init_sha256"])
            c["st"][nm] = sv[100]
            _save(ctx, c, nm, sv[100], {"global_round": 100, "provenance": prov})
        c["st"]["C100"], prov = stage2.retrain_c(ctx, c, reg, inits)
        _save(ctx, c, "C100", c["st"]["C100"], {"global_round": 100, "provenance": prov})
        sv, _ = stage2.run_item(ctx, s, reg, "RO", EST["RO"], lambda: tj.retained_only(
            c["st"]["M0"], T_L, T_U, {T_U}, m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, ctx.dev))
        c["st"]["RO"] = sv[T_U]
        out, info = stage2.run_pga(ctx, c, s, reg, "PGA_P", KAPPA_STAR, "delta_P")
        if "failed" in info:
            raise StopIntegrity(f"s{s}: PGA failed: {info['failed']}")
        c["st"]["PGA_r0"], c["st"]["PGA_r20"] = out["PGA_P_r0"], out["PGA_P_r20"]
        for nm in ("RO", "PGA_r0", "PGA_r20"):
            _save(ctx, c, nm, c["st"][nm])

    # 4. K1: MNSE from M0, then 20 plain FedAvg rounds
    cfg = replace(mnse.MNSEConfig(), eta=eta)
    k1 = {}
    for s, c in cells.items():
        def go():
            L = mcgr.LeaverData(ctx.train, c["m"], s, ctx.dev, True)
            R = mnse.RetainedData(ctx.train, c["m"], s, ctx.dev, cfg.n_rguard)
            gen = torch.Generator().manual_seed(int(s))
            t0 = time.perf_counter()
            st_e, elog = mnse.erase(c["st"]["M0"], L, R, cfg, ctx.dev, gen)
            elog["erase_seconds"] = time.perf_counter() - t0
            elog["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            sv = tj.retained_only(st_e, T_L, T_U, {1, 5, 10, 20}, c["m"], ctx.train,
                                  ctx.fed_cfg, ctx.rt_cfg, ctx.dev)
            traj = {"e": mcgr.gap(st_e, L, ctx.dev, 200, gen)}
            for r in (1, 5, 10, 20):
                traj[f"r{r}"] = mcgr.gap(sv[r], L, ctx.dev, 200, gen)
            return st_e, sv[20], elog, traj
        torch.cuda.reset_peak_memory_stats()
        (st_e, st_20, elog, traj), dt = stage2.run_item(ctx, s, reg, "K1_MNSE", EST["K1"], go)
        c["st"]["MNSE_e"], c["st"]["MNSE_r20"] = st_e, st_20
        _save(ctx, c, "MNSE_e", st_e)
        _save(ctx, c, "MNSE_r20", st_20)
        store.write_json(ctx.run_dir / c["dir"] / "MNSE.log.json",
                         json.loads(json.dumps({"erase": elog, "gamma_traj": traj,
                                                "seconds": dt}, default=float)))
        k1[s] = {"status": elog["status"], "steps": elog["steps"], "gamma_traj": traj,
                 "comm": elog["comm"], "erase_seconds": elog["erase_seconds"],
                 "peak_gpu_mem_gb": elog["peak_gpu_mem_gb"], "item_seconds": dt}

    dec1, ev_all = evaluate_and_decide(ctx, cells, k1, reg)
    store.write_json(ctx.run_dir / "k1.json", json.loads(json.dumps(
        {"k1": k1, "eval": ev_all, "decision": dec1, "eta": eta}, default=float)))
    return {"decision": "K0_PASS_K1_PASS" if dec1["pass"] else "K1_FAIL", "k0": dec0,
            "k1": dec1, "eta_selected": eta}


def evaluate_and_decide(ctx, cells, k1, reg):
    # 5. evaluation (test split used here only)
    ev_all = {}
    for s, c in cells.items():
        def go():
            names = ("M0", "A100", "B100", "C100", "RO", "PGA_r20", "MNSE_e", "MNSE_r20")
            ev = {nm: metrics.evaluate_state(c["st"][nm], ctx.train, ctx.test, c["m"], ctx.dev)
                  for nm in names}
            idx = eval_indices(c["m"])
            xD, yD = mcgr._tensors(ctx.train, idx["u_train"], "cpu")
            tn = test_nonmembers(ctx.test, yD, s)
            xT, yT = mcgr._tensors(ctx.test, tn, "cpu")
            d_i, c_i = mcgr.split_val(idx["u_val"], ctx.train.labels, s)
            extra = {"V_dir": mcgr._tensors(ctx.train, d_i, "cpu"),
                     "V_chk": mcgr._tensors(ctx.train, c_i, "cpu")}
            ms = {nm: member_stats(OrderedDict((k, v.cpu()) for k, v in c["st"][nm].items()),
                                   xD, yD, xT, yT, extra) for nm in names}
            return ev, ms
        (ev, ms), _ = stage2.run_item(ctx, s, reg, "EVAL", EST["EVAL"], go)
        store.write_json(ctx.run_dir / c["dir"] / "evals.json", {"seed": s, "evals": ev})
        rf = band_refs(ev)
        mem = ms["M0"][0] & ~ms["A100"][0] & ~ms["B100"][0]
        ref = ev["A100"]
        rows = {}
        for nm in ("M0", "RO", "PGA_r20", "MNSE_e", "MNSE_r20"):
            e_ = ev[nm]
            rows[nm] = {"g": e_["u_train"]["acc"] - ref["u_train"]["acc"],
                        "U_val": e_["r_val"]["acc"] - ref["r_val"]["acc"],
                        "U_test": e_["test"]["acc"] - ref["test"]["acc"],
                        "mem_minus_C": float(ms[nm][0][mem].mean())
                        - float(ms["C100"][0][mem].mean()),
                        "mia": ms[nm][1], "mia_ref_A100": ms["A100"][1],
                        "ldist": ms[nm][2]["acc_test_leaverdist"]
                        - ms["A100"][2]["acc_test_leaverdist"], **ms[nm][2]}
        ev_all[s] = {"bands": rf, "mem_size": int(mem.sum()), "rows": rows,
                     "ref_extras_A100": ms["A100"][2]}

    # 6. K1 decision (frozen, MNSE_SPEC.md section 5)
    per = {}
    for s in cells:
        r20, tr = ev_all[s]["rows"]["MNSE_r20"], k1[s]["gamma_traj"]["r20"]
        cc = {"K1a_erasure_within_tolerance": k1[s]["status"] == "within_tolerance",
              "K1b_persistence_Gamma_r20_le_tau": tr["Gamma"] <= 2 * tr["SE"],
              "K1c_utility_r20": r20["U_val"] >= -0.02 and r20["U_test"] >= -0.02,
              "K1d_ldist_r20_ge_-0.03": r20["ldist"] >= -0.03}
        cc["pass"] = all(cc.values())
        per[str(s)] = cc
    dec1 = {"per_seed": per, "pass": all(v["pass"] for v in per.values())}
    return dec1, ev_all


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"MNSE DEV STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
              file=sys.stderr)
        sys.exit(3)
