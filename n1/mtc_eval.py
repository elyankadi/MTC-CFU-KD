"""MTC-CFU runner (n1/MTC_CFU_SPEC.md).

    python -m n1.mtc_eval dev            development reproduction on 401 / 426 (MTC-CFU + 4 ablations)
    python -m n1.mtc_eval eval <seed>    one independent-evaluation cell (seeds 431-440 only)

Order inside an eval cell guarantees that no retraining or oracle quantity can reach the algorithm:
  1. M0 (FedAvg, 100 rounds; states kept at the logging rounds and round 99)
  2. leaver confidence history (algorithm input), MTC-CFU and its ablations (round 101 + 20 rounds)
  3. retraining references A100, B100, C100 and the baselines (CFU, RO, A2, PGA, FedOSD, FedMemPrune)
  4. evaluation of every state (only here are retraining models and oracle sets used).
Refuses without the frozen spec hash and the authorization file; never overwrites a cell; GPU seconds of
all MTC run directories count against the 10 GPU-h cap.
"""

import json
import shutil
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import n1  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from src.checkpoint import code_version, weights_sha256
from src.config import load_config
from src.data import CIFAR10Local
from src.env import configure_determinism
from src.retrain import load_retrain_config

from rc1 import cells, integrity, metrics, store, trajectories as tj
from rc1.metrics import eval_indices
from rc1.registry import Registry, accepted_gate_view, sha256_file

from n1 import arms, mcgr, mcgr_prelim, mtc_cfu as mtc, stage2
from n1.mnse_dev import Budget, class_matched
from n1.mtc_registry import EVAL, MTCRegistry, load_locked_manifest
from n1.registry import N1Registry, load_locked_manifest as n1_manifest

SPEC = Path("n1/MTC_CFU_SPEC.md")
SPEC_SHA256 = "55c65c5611f3662d46ceb242b6e4a9d8ffd267059cc31502b8416276dfbb5519"
AUTH = Path("n1/authorizations/mtc_eval.json")
OUT_ROOT = Path("outputs/n1")
LOG_DIR = stage2.LOG_DIR
CAP_TOTAL_S = 10.0 * 3600 - 300
T_L, T_U = 100, 20
SAVE_REC = (1, 2, 5, 10, 20)
KAPPA_STAR = 2.0
CFG = mtc.MTCConfig()
VARIANTS = OrderedDict([
    ("MTC", CFG),
    ("AB_NOSEL", mtc.MTCConfig(forget_set="all_correct")),
    ("AB_NOPRES", mtc.MTCConfig(preserve=False)),
    ("AB_DILUTED", mtc.MTCConfig(undiluted=False)),
    ("AB_FINALLOSS", mtc.MTCConfig(selection="final_loss")),
])
EST = {"M0": 340.0, "CONF": 20.0, "UPLOADS": 15.0, "MTC": 80.0, "RETRAIN": 300.0, "RO": 60.0,
       "CFU": 100.0, "A2": 100.0, "PGA": 80.0, "BASE": 75.0, "EVAL": 6.0}
DEV_TRAJ = Path(r"C:\Users\HPZ4-05-Adm01\Desktop\n1_diag\premise_2026-11-27\traj")


class Refused(RuntimeError):
    pass


def gpu_spent(root):
    tot = 0.0
    for d in sorted((root / OUT_ROOT).glob("mtc_*")):
        sp = d / "summary.json"
        if sp.is_file():
            tot += float(json.loads(sp.read_text("utf-8")).get("gpu_seconds", 0.0))
    return tot


def preflight(root, mode, seed=None):
    for repo in (root, stage2.VALIDATED_REPO):
        if (repo / ".claude" / "settings.local.json").exists():
            raise Refused(f"{repo}/.claude/settings.local.json exists: stop and report")
    auth = None
    if mode == "eval":                       # the development reproduction runs before the freeze
        if SPEC_SHA256 is None or sha256_file(root / SPEC) != SPEC_SHA256:
            raise Refused("MTC_CFU_SPEC.md is not frozen or its hash differs")
        auth = json.loads((root / AUTH).read_text("utf-8")) if (root / AUTH).exists() else None
        if not auth or auth.get("spec_sha256") != SPEC_SHA256:
            raise Refused("authorization missing or not for the frozen spec")
    if mode == "eval" and seed not in EVAL:
        raise Refused(f"seed {seed} is not an independent-evaluation seed")
    cv = code_version(root)
    if cv["git_dirty"] is not False:
        raise Refused("repository is not committed and clean")
    checks = {"gpu": integrity.check_gpu(), "reboot": integrity.check_no_reboot_pending(),
              "data": str(integrity.check_data()), "free_gb": round(shutil.disk_usage(root).free / 1e9, 1)}
    if checks["free_gb"] < 5:
        raise Refused("less than 5 GB free")
    return {"auth": auth, "spec_sha256": SPEC_SHA256, "code": cv, "checks": checks,
            "gpu_spent_before_s": gpu_spent(root)}


def make_ctx(root, pre):
    configure_determinism()
    ctx = stage2.Ctx()
    ctx.root, ctx.dev, ctx.cv = root, "cuda", pre["code"]
    ctx.budget = Budget(CAP_TOTAL_S)
    ctx.budget.spent = pre["gpu_spent_before_s"]
    ctx.fed_cfg, _ = load_config(root / "configs/fedavg.json")
    ctx.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
    base, _ = cells.load_base_config(root)
    ctx.cfg = cells.cell_config(base, "c01")
    if cells.describe(ctx.cfg)["cfu_config_sha256"] != stage2.C01_SHA256:
        raise Refused("c01 config hash differs")
    ctx.train = CIFAR10Local(integrity.DATA_DIR, train=True)
    ctx.test = CIFAR10Local(integrity.DATA_DIR, train=False)
    return ctx


def item(ctx, s, reg, label, est, fn):
    res, _ = stage2.run_item(ctx, s, reg, label, est, fn)
    return res


def cpu(st):
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in st.items())


# --- algorithm phase ------------------------------------------------------------------------------------
def run_mtc_variants(ctx, s, reg, m, M0, hist, cell_dir, variants=VARIANTS):
    """Round 101 (shared retained uploads) + 20 recovery rounds for every variant. Returns states, logs."""
    leaver = str(m["leaver"]["client_id"])
    p_u = float(m["leaver"]["p_u"])
    cu = m["clients"][leaver]
    xU, yU = mcgr._tensors(ctx.train, cu["train"], ctx.dev)
    xV, yV = mcgr._tensors(ctx.train, cu["val"], ctx.dev)
    m0_model = mcgr._model(OrderedDict((k, v.to(ctx.dev)) for k, v in M0.items()), ctx.dev, False)
    ups, w, _ = item(ctx, s, reg, "uploads_r101", EST["UPLOADS"], lambda: stage2.round_uploads(
        M0, T_L + 1, m, ctx.train, ctx.fed_cfg, ctx.dev))
    ups = OrderedDict((c, cpu(u)) for c, u in ups.items())
    M0c = cpu(M0)
    states, logs = OrderedDict(), OrderedDict()
    for name, cfg in variants.items():
        t0 = time.perf_counter()
        pl = mtc.plan(m0_model, xU, yU, xV, yV, hist, cfg)
        th_u, st = item(ctx, s, reg, f"{name}_leaver", 10.0, lambda: mtc.leaver_step(
            M0c, xU, yU, pl, cfg, s, ctx.dev))
        th1 = mtc.aggregate(ups, w, leaver, th_u, M0c, p_u, cfg.undiluted)
        rec = item(ctx, s, reg, f"{name}_recovery", EST["MTC"], lambda: tj.retained_only(
            th1, T_L + 1, cfg.recovery_rounds, set(SAVE_REC), m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, ctx.dev))
        states[f"{name}_r0"] = th1
        for k in SAVE_REC:
            states[f"{name}_r{k}"] = rec[k]
        logs[name] = {"config": cfg.as_dict(), "k_hat": pl["k_hat"], "k_raw": pl["k_raw"], "acc_D": pl["acc_D"],
                      "acc_V": pl["acc_V"], "n_correct": pl["n_correct"], "n_selected": int(len(pl["S"])),
                      "n_preserve": int(len(pl["keep"])), "selected_sha": store.sha256_bytes(
                          np.asarray(pl["S"], dtype=np.int64).tobytes()), "leaver": st,
                      "wall_s": time.perf_counter() - t0}
        store.write_json(cell_dir / f"plan_{name}.json", {"S": [int(i) for i in pl["S"]],
                                                          "targets": pl["targets"][pl["S"]].tolist()})
    return states, logs


# --- evaluation ----------------------------------------------------------------------------------------
class Evaluator:
    """All evaluation-only sets. Oracle Mem/Typ/Amb from M0, A100, B100 (offline only)."""

    def __init__(self, ctx, m, s, st):
        self.ctx, self.m, self.s = ctx, m, s
        leaver = str(m["leaver"]["client_id"])
        cu = m["clients"][leaver]
        dev = ctx.dev
        self.xD, self.yD = mcgr._tensors(ctx.train, cu["train"], dev)
        self.xV, self.yV = mcgr._tensors(ctx.train, cu["val"], dev)
        idx = eval_indices(m)
        un = class_matched(idx["r_val"], ctx.train.labels, self.yD.cpu(), s, "n1_mtc_unseen")
        self.xUn, self.yUn = mcgr._tensors(ctx.train, un, dev)
        c = {k: self._correct(st[k], self.xD, self.yD) for k in ("M0", "A100", "B100")}
        self.mem = c["M0"] & ~c["A100"] & ~c["B100"]
        self.typ = c["M0"] & c["A100"] & c["B100"]
        self.amb = c["M0"] & (c["A100"] ^ c["B100"])
        self.L = mcgr.LeaverData(ctx.train, m, s, dev, True)

    def _model(self, st):
        return mcgr._model(OrderedDict((k, v.to(self.ctx.dev)) for k, v in st.items()), self.ctx.dev, False)

    @torch.no_grad()
    def _correct(self, st, x, y):
        mm = self._model(st)
        return torch.cat([mm(x[i:i + 2000]).argmax(1) == y[i:i + 2000] for i in range(0, len(y), 2000)])

    @torch.no_grad()
    def __call__(self, st):
        ev = metrics.evaluate_state(OrderedDict((k, v.to(self.ctx.dev)) for k, v in st.items()),
                                    self.ctx.train, self.ctx.test, self.m, self.ctx.dev)
        out = {k: v["acc"] for k, v in ev.items()}
        cD = self._correct(st, self.xD, self.yD).double()
        out["mem"] = float(cD[self.mem].mean()) if self.mem.any() else None
        out["typ"] = float(cD[self.typ].mean()) if self.typ.any() else None
        out["amb"] = float(cD[self.amb].mean()) if self.amb.any() else None
        out["unseen"] = float(self._correct(st, self.xUn, self.yUn).double().mean())
        gm = mcgr.gap(OrderedDict((k, v.to(self.ctx.dev)) for k, v in st.items()), self.L, self.ctx.dev,
                      n_boot=200, gen=torch.Generator().manual_seed(self.s))
        out["Gamma"], out["Gamma_SE"] = gm["Gamma"], gm["SE"]
        out["Gamma_z"] = gm["Gamma"] / gm["SE"] if gm["SE"] > 0 else None
        mm = self._model(st)
        lD = torch.cat([F.cross_entropy(mm(self.xD[i:i + 2000]), self.yD[i:i + 2000], reduction="none")
                        for i in range(0, len(self.yD), 2000)]).cpu().numpy()
        lV = F.cross_entropy(mm(self.xV), self.yV, reduction="none").cpu().numpy()
        sc = -np.concatenate([lD, lV])
        lab = np.r_[np.ones(len(lD)), np.zeros(len(lV))].astype(bool)
        r = sc.argsort(kind="stable").argsort() + 1
        out["mia_auc"] = float((r[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum()))
        return out


def evaluate_all(ctx, s, reg, m, states, cell_dir):
    E = Evaluator(ctx, m, s, states)
    res = OrderedDict()
    for nm, st in states.items():
        res[nm] = item(ctx, s, reg, f"eval_{nm}", EST["EVAL"], lambda: E(st))
    res["_sets"] = {"n_mem": int(E.mem.sum()), "n_typ": int(E.typ.sum()), "n_amb": int(E.amb.sum()),
                    "n_D": len(E.yD), "n_V": len(E.yV), "n_unseen": len(E.yUn)}
    store.write_json(cell_dir / "evals.json", res)
    return res


# --- modes ------------------------------------------------------------------------------------------------
def dev_mode(ctx):
    """Development reproduction on 401 / 426 from read-only inputs (M0, trajectory states)."""
    from n1.vem_pilot import load_cell as vem_load_cell
    from n1.vem_registry import VEMPilotRegistry
    out = {}
    for s in (401, 426):
        c = vem_load_cell(ctx, s)
        m, M0 = c["m"], c["st"]["M0"]
        reg = VEMPilotRegistry()
        cell_dir = ctx.run_dir / f"dev_s{s}"
        cell_dir.mkdir()
        leaver = str(m["leaver"]["client_id"])
        xU, yU = mcgr._tensors(ctx.train, m["clients"][leaver]["train"], ctx.dev)
        hist = mtc.ConfidenceHistory(len(yU))
        t0 = time.perf_counter()
        for t in mtc.logged_rounds(CFG, T_L):
            st = torch.load(DEV_TRAJ / f"s{s}_r{t:03d}.pt", weights_only=True)
            hist.update(mcgr._model(OrderedDict((k, v.to(ctx.dev)) for k, v in st.items()), ctx.dev, False),
                        xU, yU, t)
        conf_s = time.perf_counter() - t0
        ref = json.load(open(DEV_TRAJ / f"s{s}_leaver_conf.json"))
        ref_mean = np.array([ref[str(t)] for t in hist.rounds]).mean(0)
        dmax = float(np.abs(hist.mean().numpy() - ref_mean).max())
        states, logs = run_mtc_variants(ctx, s, reg, m, M0, hist.mean(), cell_dir)
        allst = OrderedDict([("M0", M0), ("A100", c["st"]["A100"]), ("B100", c["st"]["B100"]),
                             ("C100", c["st"]["C100"])])
        allst.update(states)
        ev = evaluate_all(ctx, s, reg, m, allst, cell_dir)
        out[s] = {"confidence_history_max_abs_diff_vs_dev_record": dmax, "conf_seconds": conf_s, "logs": logs,
                  "evals": ev}
        store.write_json(cell_dir / "cell.json", out[s])
    return out


def eval_mode(ctx, s):
    reg = MTCRegistry()
    m, minfo = load_locked_manifest(s, ctx.train, ctx.root)
    a = EVAL[s]
    cell_dir = ctx.run_dir / f"a{a:g}_s{s}"
    cell_dir.mkdir()
    cell = {"seed": s, "alpha": a, "m": m, "minfo": minfo, "dir": cell_dir.name}
    save = lambda nm, st, extra=None: stage2.save(ctx, cell, nm, st, extra)  # noqa: E731
    leaver = str(m["leaver"]["client_id"])
    xU, yU = mcgr._tensors(ctx.train, m["clients"][leaver]["train"], ctx.dev)
    logged = mtc.logged_rounds(CFG, T_L)
    # 1. M0
    h = []
    saved = item(ctx, s, reg, "M0", EST["M0"], lambda: tj.fedavg_all(
        m, ctx.train, ctx.fed_cfg, T_L, set(logged) | {T_L - 1, T_L}, ctx.dev, hashes_out=h))
    M0, M0r99 = saved[T_L], saved[T_L - 1]
    save("M0", M0, {"global_round": T_L})
    store.write_json(cell_dir / "M0.record.json", {"round_weights_sha256": h})
    # 2. confidence history (leaver side) + MTC-CFU and ablations
    hist = mtc.ConfidenceHistory(len(yU))

    def conf():
        for t in logged:
            hist.update(mcgr._model(OrderedDict((k, v.to(ctx.dev)) for k, v in saved[t].items()), ctx.dev,
                                    False), xU, yU, t)
        return time.perf_counter()
    t0 = time.perf_counter()
    item(ctx, s, reg, "confidence_history", EST["CONF"], conf)
    conf_s = time.perf_counter() - t0
    store.write_json(cell_dir / "confidence_history.json", {"rounds": hist.rounds, "count": hist.count,
                                                            "mean": hist.mean().tolist()})
    del saved
    mtc_states, mtc_logs = run_mtc_variants(ctx, s, reg, m, M0, hist.mean(), cell_dir)
    for nm, st in mtc_states.items():
        save(nm, st)
    # 3. references and baselines
    st = OrderedDict([("M0", M0)])
    inits = set()
    for nm, replica in (("A100", False), ("B100", True)):
        (sv, prov) = item(ctx, s, reg, nm, EST["RETRAIN"], lambda: tj.retrain(
            m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, (100,), ctx.dev, replica=replica))
        st[nm] = sv[100]
        if prov["theta_init_sha256"] in inits:
            raise stage2.StopIntegrity(f"s{s}: {nm} init equals an earlier replica")
        inits.add(prov["theta_init_sha256"])
        save(nm, st[nm], {"global_round": 100, "provenance": prov})
    ctx.log_reg = reg
    st["C100"], prov = stage2.retrain_c(ctx, {**cell, "seed": s}, reg, inits)
    save("C100", st["C100"], {"global_round": 100, "provenance": prov})
    st["RO"] = item(ctx, s, reg, "RO", EST["RO"], lambda: tj.retained_only(
        M0, T_L, T_U, {T_U}, m, ctx.train, ctx.fed_cfg, ctx.rt_cfg, ctx.dev))[T_U]

    def refs():
        return tj.make_refs(M0, f"n1/mtc/s{s}/M0", m, ctx.dev)
    r1 = item(ctx, s, reg, "CFU", EST["CFU"], lambda: tj.cfu_trajectory(
        M0, T_L, T_U, refs(), ctx.train, m, ctx.cfg, ctx.fed_cfg, ctx.dev))
    if r1.failed:
        raise stage2.StopIntegrity(f"s{s}: CFU failed {r1.failed}")
    st["CFU"] = r1.final_state
    r2 = item(ctx, s, reg, "A2", EST["A2"], lambda: arms.weighted_cfu_trajectory(
        M0, T_L, T_U, refs(), ctx.train, m, ctx.cfg, ctx.fed_cfg, ctx.dev, "full"))
    if r2["failed"]:
        raise stage2.StopIntegrity(f"s{s}: A2 failed {r2['failed']}")
    st["A2"] = r2["final_state"]
    ups, w, agg = item(ctx, s, reg, "uploads_r100", EST["UPLOADS"], lambda: stage2.round_uploads(
        M0r99, T_L, m, ctx.train, ctx.fed_cfg, ctx.dev))
    if weights_sha256(agg) != weights_sha256(M0):
        raise stage2.StopIntegrity(f"s{s}: round-100 uploads do not re-aggregate to M0")
    pc = {"seed": s, "m": m}
    pc["w_u"], pc["w_ref"], pc["setup"] = stage2.pga_setup(M0, ups, w, m, s)
    del ups
    pga_out, pga_info = stage2.run_pga(ctx, pc, s, reg, "PGA", KAPPA_STAR, "delta_P")
    if "failed" in pga_info:
        raise stage2.StopIntegrity(f"s{s}: PGA failed {pga_info['failed']}")
    for r in (0, 1, 5, 10, 20):
        st[f"PGA_r{r}"] = pga_out[f"PGA_r{r}"]
    bcell = {"m": m, "seed": s, "st": {"PGA_r0": cpu(st["PGA_r0"]), "M0": cpu(M0)}}
    for arm, nm in (("B_FEDOSD", "FedOSD"), ("B_MEMPRUNE", "FedMemPrune")):
        st[nm], lg = item(ctx, s, reg, nm, EST["BASE"], lambda: mcgr_prelim.run_arm(ctx, bcell, arm))
    for nm in ("RO", "CFU", "A2", "FedOSD", "FedMemPrune") + tuple(f"PGA_r{r}" for r in (0, 1, 5, 10, 20)):
        save(nm, st[nm])
    st.update(mtc_states)
    # 4. evaluation
    ev = evaluate_all(ctx, s, reg, m, st, cell_dir)
    out = {"seed": s, "alpha": a, "manifest": minfo, "leaver": leaver, "p_u": float(m["leaver"]["p_u"]),
           "n_u": len(yU), "confidence_seconds": conf_s, "mtc_logs": mtc_logs, "pga_info": pga_info,
           "cfu_round_hashes": r1.round_hashes}
    store.write_json(cell_dir / "cell.json", out)
    store.write_json(cell_dir / "DONE.json", {"finished_utc": store.now_utc()})
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("dev", "eval") or (argv[0] == "eval" and len(argv) != 2) or \
            (argv[0] == "dev" and len(argv) != 1):
        raise Refused("usage: python -m n1.mtc_eval dev | eval <seed>")
    mode = argv[0]
    seed = int(argv[1]) if mode == "eval" else None
    root = Path(".").resolve()
    pre = preflight(root, mode, seed)
    if mode == "eval":
        done = [d for d in (root / OUT_ROOT).glob(f"mtc_eval_s{seed}_*") if (d / f"a{EVAL[seed]:g}_s{seed}" / "DONE.json").exists()]
        if done:
            raise Refused(f"seed {seed} already completed in {done[0].name}")
    ctx = make_ctx(root, pre)
    tag = "mtc_dev" if mode == "dev" else f"mtc_eval_s{seed}"
    with integrity.InstanceLock(root / OUT_ROOT):
        ctx.run_dir = root / OUT_ROOT / f"{tag}_{store.now_utc().replace(':', '')}"
        ctx.run_dir.mkdir(parents=False, exist_ok=False)
        ctx.log = store.Log(LOG_DIR / f"{ctx.run_dir.name}.log", ctx.run_dir / "ledger.jsonl")
        store.write_json(ctx.run_dir / "run.json", {"preflight": pre, "mode": mode, "seed": seed,
                                                    "gpu": torch.cuda.get_device_name(0),
                                                    "torch": torch.__version__, "started_utc": store.now_utc()})
        summary = {"completed": False}
        start_spent = ctx.budget.spent
        torch.cuda.reset_peak_memory_stats()
        try:
            res = dev_mode(ctx) if mode == "dev" else eval_mode(ctx, seed)
            summary.update(completed=True)
        except BaseException as exc:
            summary["stopped"] = {"type": type(exc).__name__, "message": str(exc),
                                  "traceback": traceback.format_exc()[-4000:]}
            raise
        finally:
            summary.update(gpu_seconds=ctx.budget.spent - start_spent,
                           gpu_seconds_all_mtc_runs=ctx.budget.spent,
                           peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                           finished_utc=store.now_utc())
            store.write_json(ctx.run_dir / "summary.json", json.loads(json.dumps(summary, default=str)))
            ctx.log.line(f"{tag} end completed={summary['completed']} GPU {summary['gpu_seconds']:.0f}s")
    print(f"{tag} finished: {ctx.run_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"MTC STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(3)
