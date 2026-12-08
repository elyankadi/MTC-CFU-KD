"""N2 CONFIRMATORY cell runner (frozen MTC-CFU-KD; protocol N2_CONFIRM_PROTOCOL.md; spec N2_SPEC.md).

    python -m n2.confirm make             create + lock all confirmatory partitions (freeze procedure, CPU)
    python -m n2.confirm run <seed>       one confirmatory cell (dataset/alpha from the frozen seed table)

Refuses to run unless N2_SPEC.md and N2_CONFIRM_PROTOCOL.md match the SHA-256 recorded in n2/FREEZE.json and the
working tree of n2/ is clean (the frozen code is what runs). No retraining model, evaluation label or test
example reaches any algorithm arm: references and evaluation are computed after all algorithm arms.

Per cell (all arms from the same M0):
  algorithm   KD    MTC-CFU-KD (= dev arm PKD_DMP): every round t = 1..21 saved; evaluated at T = 1, 3, 21 and at the
                    AS(0.05) stop round (server signal: retained clients' training loss)
              N1    frozen MTC-CFU (R1), evaluated at T = 1, 3, 21
              ablations at T = 1 and 3: KDk (PKD, k-hat), CE (DMP, CE anchor), NOA (NOPRES_DMP, no anchor),
                    RND (PKD_SRAND, random selection)
  references  A100, B100, C100 (exact retraining, 3 replicas)
  baselines   RO_t (retained-only, t = 1, 3, 20), CFU c01 (CFU-best, faithful) and c12 (strongest in-grid,
              sensitivity), PGA (N1 settings: kappa* = 2, delta_P; r0 and r20), FedOSD* and FedMemPrune*
              (N1 adaptations, 20 rounds)
"""
import hashlib
import json
import subprocess  # noqa: F401  (used by make)
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import n2  # noqa: F401

LOCK = Path("n2/partition_lock.json")
PART_DIR = Path("n2/partitions")
OUT = Path("outputs/n2c")
FREEZE = Path("n2/FREEZE.json")
T_L, T_U = 100, 20
LOGGED = list(range(5, 101, 5))
# frozen seed table (N2_CONFIRM_PROTOCOL.md §3): seed -> (dataset, alpha)
TABLE = {}
for ds, plan in (("cifar10", ((0.1, range(811, 815)), (0.5, range(815, 819)), (1.0, range(819, 823)))),
                 ("cifar100", ((0.1, range(823, 827)), (0.5, range(827, 831)), (1.0, range(831, 835)))),
                 ("fmnist_full", ((0.05, range(835, 840)), (0.5, range(840, 845)))),
                 ("emnist_full", ((0.1, range(845, 850)), (1.0, range(850, 855))))):
    for a, seeds in plan:
        for s in seeds:
            TABLE[s] = (ds, a)
# execution order: round-robin over datasets and alpha levels so that partial results stay balanced
ORDER = []
_groups = {}
for s, (ds, a) in TABLE.items():
    _groups.setdefault((ds, a), []).append(s)
for i in range(5):
    for k in sorted(_groups):
        if i < len(_groups[k]):
            ORDER.append(_groups[k][i])


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


FROZEN_FILES = ["n2/N2_SPEC.md", "n2/N2_CONFIRM_PROTOCOL.md", "n2/confirm.py", "n2/mtc2.py", "n2/pilot.py",
                "n2/phase3.py", "n2/adapter.py", "n2/eval2.py", "n1/mtc_cfu.py", "n1/mtc_dc.py", "n1/mcgr.py",
                "n1/stage2.py", "n1/pga.py", "n1/recovery_baselines.py", "n1/mcgr_prelim.py", "n1/mtc_eval.py",
                "rc1/trajectories.py", "rc1/cells.py", "src/fedavg.py", "src/retrain.py", "src/model.py",
                "configs/fedavg.json", "configs/cfu_dev.json", "configs/retrain_dev.json"]


def check_freeze(root):
    """Every frozen file must match the SHA-256 recorded at the freeze (analysis code may change; these may not)."""
    fz = json.loads((root / FREEZE).read_text("utf-8"))
    bad = [f for f in FROZEN_FILES if sha_file(root / f) != fz["sha256"].get(f)]
    if bad:
        raise PermissionError(f"frozen files differ from the freeze: {bad}")
    return fz


def make(root):
    from rc1.registry import sha256_file
    from rc1 import store
    lock = json.loads((root / LOCK).read_text("utf-8"))
    by_ds = {}
    for s, (ds, a) in TABLE.items():
        by_ds.setdefault(ds, []).append((s, a))
    # each dataset in its own process (the adapter is applied once per process)
    for ds, items in by_ds.items():
        todo = [(s, a) for s, a in items if str(s) not in lock["manifests"]]
        if not todo:
            continue
        code = ("import json,sys\nfrom pathlib import Path\nimport n2\nfrom n2 import adapter\n"
                f"adapter.apply({ds!r})\n"
                "from src.partition import load_training_labels, make_partition, save_manifest, validate_partition\n"
                "from rc1 import integrity\n"
                "labels = load_training_labels(integrity.DATA_DIR)\nout = {}\n"
                f"for s, a in {todo!r}:\n"
                f"    p = Path('n2/partitions/{ds}_alpha%g_seed%d.json' % (a, s))\n"
                "    m = make_partition(labels, alpha=a, seed=s)\n    validate_partition(m, labels)\n"
                "    save_manifest(m, p, overwrite=False)\n"
                "    out[s] = {'path': p.as_posix(), 'manifest_sha256': m['manifest_sha256'], "
                "'leaver': m['leaver']['client_id'], 'p_u': m['leaver']['p_u'], 'n_u': m['leaver']['num_train']}\n"
                "print(json.dumps(out))\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root)
        if r.returncode:
            raise RuntimeError(r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        for s, e in out.items():
            a = TABLE[int(s)][1]
            lock["manifests"][str(s)] = {"dataset": ds, "alpha": a, "path": e["path"],
                                         "file_sha256": sha256_file(root / e["path"]),
                                         "manifest_sha256": e["manifest_sha256"], "leaver": e["leaver"],
                                         "p_u": e["p_u"], "n_u": e["n_u"], "created_utc": store.now_utc(),
                                         "role": "n2_confirmatory"}
            print(ds, a, s, "leaver", e["leaver"], "n_u", e["n_u"], "p_u", round(e["p_u"], 4))
    (root / LOCK).write_text(json.dumps(lock, indent=2, sort_keys=True), "utf-8")


SMOKE_SEEDS = {809, 810}                 # unused N2 development seeds: smoke tests of this runner only


def run(s, root, smoke=False):
    if smoke:
        if s not in SMOKE_SEEDS:
            raise PermissionError("smoke runs only on development seeds 809/810")
        e0 = json.loads((root / LOCK).read_text("utf-8"))["manifests"][str(s)]
        ds, alpha, fz = e0["dataset"], float(e0["alpha"]), {"smoke": True}
    else:
        fz = check_freeze(root)
        if s not in TABLE:
            raise PermissionError(f"{s} is not a confirmatory seed")
        ds, alpha = TABLE[s]
    from n2 import adapter
    ainfo = adapter.apply(ds)
    import numpy as np
    import torch
    from src.checkpoint import code_version, weights_sha256
    from src.config import load_config
    from src.data import CIFAR10Local, load_manifest, verify_manifest_dataset
    from src.env import configure_determinism
    from src.retrain import load_retrain_config
    from rc1 import cells, integrity, store, trajectories as tj
    from rc1.registry import GateRefused, sha256_file
    from n1 import mcgr, mtc_cfu as mtc, mtc_dc as dc, stage2, mcgr_prelim
    from n2 import pilot, mtc2, phase3
    from n2.eval2 import N2Evaluator as Evaluator
    e = json.loads((root / LOCK).read_text("utf-8"))["manifests"].get(str(s))
    if not e or e["dataset"] != ds or (not smoke and e.get("role") != "n2_confirmatory"):
        raise PermissionError(f"seed {s} has no locked confirmatory {ds} partition")
    p = root / e["path"]
    m = load_manifest(p)
    if sha256_file(p) != e["file_sha256"] or m["manifest_sha256"] != e["manifest_sha256"]:
        raise PermissionError("manifest differs from the lock")

    class Reg:
        def role(self, seed):
            if seed != s:
                raise GateRefused(f"N2 confirmatory cell admits seed {s} only")
            return "n2_confirmatory"

    A = phase3.arms()

    class Cell(phase3_P3(phase3, pilot), pilot.Run):
        def __init__(self):
            self.root, self.s, self.ds = root, s, ds
            configure_determinism()
            self.dev = "cuda"
            self.fed_cfg, _ = load_config(root / "configs/fedavg.json")
            self.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
            self.train = CIFAR10Local(integrity.DATA_DIR, train=True)
            self.test = CIFAR10Local(integrity.DATA_DIR, train=False)
            verify_manifest_dataset(m, self.train)
            self.m = m
            self.minfo = {"path": e["path"], "manifest_sha256": e["manifest_sha256"], "alpha": alpha, "dataset": ds}
            self.leaver = str(m["leaver"]["client_id"])
            self.p_u = float(m["leaver"]["p_u"])
            cu = m["clients"][self.leaver]
            self.xU, self.yU = mcgr._tensors(self.train, cu["train"], self.dev)
            self.xV, self.yV = mcgr._tensors(self.train, cu["val"], self.dev)
            self.reg = Reg()
            self.cache = {}

    pilot.CAP_S = 1e9                      # the confirmatory budget is governed by the protocol, not the dev pool
    c = Cell()
    run_dir = root / OUT / f"{'SMOKE_' if smoke else ''}c_{ds}_a{alpha:g}_s{s}_{store.now_utc().replace(':', '')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    c.log = store.Log(run_dir / "run.log", run_dir / "ledger.jsonl")
    c.ledger_s = 0.0
    store.write_json(run_dir / "run.json", {"seed": s, "dataset": ds, "alpha": alpha, "adapter": ainfo,
                                            "manifest": c.minfo, "code": code_version(root), "freeze": fz,
                                            "gpu": torch.cuda.get_device_name(0), "started_utc": store.now_utc()})
    failures = {}
    cost = OrderedDict()
    # 1. M0 (+ round 99 for PGA's last leaver upload) and the leaver's confidence history
    saved, cost["M0_train_s"] = c.item("M0", lambda: tj.fedavg_all(m, c.train, c.fed_cfg, T_L,
                                                                    set(LOGGED) | {T_L, T_L - 1}, c.dev))
    M0, M0r99 = saved[T_L], saved[T_L - 1]
    hist = mtc.ConfidenceHistory(len(c.yU))

    def conf():
        for t in LOGGED:
            hist.update(mcgr._model(OrderedDict((k, v.to(c.dev)) for k, v in saved[t].items()), c.dev, False),
                        c.xU, c.yU, t)
    _, cost["confidence_history_s"] = c.item("confidence_history", conf)
    del saved
    c.hist = hist.mean()
    c.st = OrderedDict([("M0", M0)])
    # 2. algorithm arms (no reference model exists yet)
    states, logs = OrderedDict(), OrderedDict()
    specs = [("KD", "PKD_DMP", 21, tuple(range(1, 22))), ("N1", "R1", 21, (1, 3, 21)),
             ("KDk", "PKD", 3, (1, 3)), ("CE", "DMP", 3, (1, 3)), ("NOA", "NOPRES_DMP", 3, (1, 3)),
             ("RND", "PKD_SRAND", 3, (1, 3))]
    from dataclasses import replace
    signals = {}
    for nm, dev_arm, total, save in specs:
        try:
            pilot.SAVE = save
            v = replace(A[dev_arm], total=total)
            torch.cuda.reset_peak_memory_stats()
            st_v, lg, sec = c.run_variant(v)
            sec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            logs[nm] = {"dev_arm": dev_arm, "variant": v.as_dict(), "rounds_log": lg, "seconds": sec}
            if nm == "KD":
                signals["KD"], logs[nm]["signals_s"] = c.item("signals_KD", lambda: phase3.server_signals(c, st_v))
            for t, x in st_v.items():
                if nm != "KD" or t in (1, 3, 21):
                    states[f"{nm}_T{t}"] = x
            if nm == "KD":
                Ls = [signals["KD"][t]["ret_train_loss"] for t in range(1, 22)]
                B = np.minimum.accumulate(Ls)
                t_as = next((t for t in range(6, 22) if B[t - 1] >= 0.95 * B[t - 4]), 21)
                logs[nm]["T_AS"] = int(t_as)
                states["KD_TAS"] = st_v[t_as]
        except Exception as exc:
            failures[nm] = {"exception": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            print(f"arm {nm} raised {type(exc).__name__}: {exc}", flush=True)
    # 3. references (exact retraining, 3 replicas) -- after every algorithm arm
    inits = set()
    for nm, replica in (("A100", False), ("B100", True)):
        (sv, prov), dt = c.item(nm, lambda: tj.retrain(m, c.train, c.fed_cfg, c.rt_cfg, (100,), c.dev, replica=replica))
        c.st[nm] = sv[100]; cost[f"{nm}_s"] = dt
        if prov["theta_init_sha256"] in inits:
            raise RuntimeError("retraining replicas share an init")
        inits.add(prov["theta_init_sha256"])
    view = stage2.OrderSeedView(m, part=2)
    init = stage2.theta_init(int(view.base_seed))
    if weights_sha256(init) in inits:
        raise RuntimeError("Retrain-C init equals another replica")
    sv, cost["C100_s"] = c.item("C100", lambda: tj.retained_only(init, 0, 100, {100}, m, c.train, c.fed_cfg,
                                                                  c.rt_cfg, c.dev, view=view))
    c.st["C100"] = sv[100]
    # 4. baselines
    sv, cost["RO_s"] = c.item("RO", lambda: tj.retained_only(M0, T_L, T_U, {1, 3, T_U}, m, c.train, c.fed_cfg,
                                                              c.rt_cfg, c.dev))
    for t in (1, 3):
        states[f"RO_T{t}"] = sv[t]
    states["RO_T20"] = sv[T_U]
    base, _ = cells.load_base_config(root)
    for cid in ("c01", "c12"):
        cfg = cells.cell_config(base, cid)
        try:
            r, dt = c.item(f"CFU_{cid}", lambda: tj.cfu_trajectory(
                M0, T_L, T_U, tj.make_refs(M0, f"n2c/{ds}/s{s}/M0", m, c.dev), c.train, m, cfg, c.fed_cfg, c.dev))
            if r.failed:
                failures[f"CFU_{cid}"] = {"failed": r.failed}
            else:
                states[f"CFU_{cid}"] = r.final_state; cost[f"CFU_{cid}_s"] = dt
        except Exception as exc:
            failures[f"CFU_{cid}"] = {"exception": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    try:
        (ups, w, agg), _ = c.item("uploads_r100", lambda: stage2.round_uploads(M0r99, T_L, m, c.train, c.fed_cfg, c.dev))
        if weights_sha256(agg) != weights_sha256(M0):
            raise RuntimeError("round-100 uploads do not re-aggregate to M0")
        pc = {"seed": s, "m": m}
        pc["w_u"], pc["w_ref"], pc["setup"] = stage2.pga_setup(M0, ups, w, m, s)
        del ups
        from n1 import pga
        stp = pc["setup"]
        (unl, pinfo), dt = c.item("PGA_unlearn", lambda: pga.pga_unlearn(pc["w_ref"], pc["w_u"], c.train, m, T_L,
                                                                          stp["delta_P"], 2.0 * stp["d0"], c.dev))
        sv, dt2 = c.item("PGA_recovery", lambda: tj.retained_only(unl, T_L, T_U, {T_U}, m, c.train, c.fed_cfg,
                                                                   c.rt_cfg, c.dev))
        states["PGA_r0"], states["PGA_r20"] = unl, sv[T_U]
        cost["PGA_s"] = dt + dt2
        logs["PGA"] = {"setup": {k: v for k, v in stp.items() if k != "random_distances"}, "info": pinfo}

        class Ctx:
            pass
        ctx = Ctx()
        ctx.dev, ctx.train, ctx.fed_cfg, ctx.rt_cfg = c.dev, c.train, c.fed_cfg, c.rt_cfg
        bcell = {"m": m, "seed": s, "st": {"PGA_r0": unl, "M0": M0}}
        for arm, nm in (("B_FEDOSD", "FedOSD"), ("B_MEMPRUNE", "FedMemPrune")):
            (stb, lgb), dt = c.item(nm, lambda: mcgr_prelim.run_arm(ctx, bcell, arm))
            states[nm] = stb; cost[f"{nm}_s"] = dt
    except Exception as exc:
        failures["PGA_family"] = {"exception": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(f"PGA family raised {type(exc).__name__}: {exc}", flush=True)
    # 5. evaluation (the only place retraining models are used)
    E = Evaluator(c, m, s, c.st)
    ev = OrderedDict()
    for nm, x in list(c.st.items()) + list(states.items()):
        r, _ = c.item(f"eval_{nm}", lambda: E(x))
        bad = [k for k, v in r.items() if isinstance(v, float) and not np.isfinite(v)]
        if bad:
            failures[f"eval_{nm}"] = {"nonfinite": bad}
        ev[nm] = r
    ev["_sets"] = {"n_mem": int(E.mem.sum()), "n_typ": int(E.typ.sum()), "n_D": len(E.yD), "n_V": len(E.yV)}
    store.write_json(run_dir / "evals.json", json.loads(json.dumps(ev, default=float)))
    store.write_json(run_dir / "arms.json", json.loads(json.dumps(logs, default=float)))
    store.write_json(run_dir / "signals.json", json.loads(json.dumps(signals, default=float)))
    store.write_json(run_dir / "cost.json", cost)
    store.write_json(run_dir / "state_sha256.json", {k: weights_sha256(v) for k, v in
                                                       list(c.st.items()) + list(states.items())})
    for nm in ("M0", "A100", "B100", "C100"):
        store.save_state(run_dir / f"{nm}.pt", c.st[nm], {"seed": s, "dataset": ds, "arm": nm})
    for nm, key in (("KD_T3", "KD_T3"), ("KD_T1", "KD_T1"), ("N1_T21", "N1_T21"), ("RO", "RO_T20"),
                    ("CFU_c01", "CFU_c01")):
        if key in states:
            store.save_state(run_dir / f"{nm}.pt", states[key], {"seed": s, "dataset": ds, "arm": key})
    store.write_json(run_dir / "confidence_history.json", {"rounds": hist.rounds, "mean": hist.mean().tolist()})
    store.write_json(run_dir / "failures.json", failures)
    store.write_json(run_dir / "DONE.json", {"finished_utc": store.now_utc(), "gpu_seconds": c.ledger_s,
                                             "complete": not failures})
    print("done", run_dir, f"{c.ledger_s:.0f} GPU-s", "failures:", list(failures))
    if failures:
        sys.exit(5)


def phase3_P3(phase3, pilot):
    """The Phase-3 plan logic (k_mix, final-loss) as a mixin, without phase3's dev-seed runner."""
    import numpy as np
    from n1 import mcgr, mtc_cfu as mtc, mtc_dc as dc

    class Mix:
        def m0_plan(self, kind_):
            if kind_ in self.cache:
                return self.cache[kind_]
            if kind_ in ("m0", "dc", "random"):
                return pilot.Run.m0_plan(self, kind_)
            M0 = OrderedDict((k, v.to(self.dev)) for k, v in self.st["M0"].items())
            m0m = mcgr._model(M0, self.dev, False)
            t0 = time.perf_counter()
            cfg = mtc.MTCConfig(selection="final_loss" if kind_.endswith("_fl") else "history")
            base = mtc.plan(m0m, self.xU, self.yU, self.xV, self.yV, self.hist, cfg)
            if kind_ in ("mix", "mix_fl"):
                lab = np.asarray(self.train.labels)
                Nc = np.bincount(np.concatenate([lab[np.asarray(cl["train"])] for cl in self.m["clients"].values()]),
                                 minlength=dc.NUM_CLASSES).astype(float)
                d = dc.plan(m0m, self.xU, self.yU, self.xV, self.yV, self.hist, Nc, cfg, dc.DCConfig())
                k_mix = int(round(0.5 * (base["k_hat"] + d["k_DC"])))
                lg = mtc.m0_predictions(m0m, self.xU, self.yU).cpu()
                correct = (lg.argmax(1) == self.yU.cpu()).numpy()
                S = mtc.select(base["scores"], correct, k_mix)
                pl = dict(base, S=S, keep=np.setdiff1d(np.arange(len(self.yU)), S), k_hat=int(len(S)),
                          k_frozen=int(base["k_hat"]), k_DC=int(d["k_DC"]), k_mix=k_mix)
            elif kind_ == "m0_fl":
                pl = base
            else:
                raise ValueError(kind_)
            pl = dict(pl, plan_s=time.perf_counter() - t0)
            self.cache[kind_] = pl
            return pl

        def run_variant(self, v):
            self.cache = {k: x for k, x in self.cache.items() if not (isinstance(k, tuple) and k[0] == "ups")}
            return pilot.Run.run_variant(self, v)
    return Mix


def main(argv):
    root = Path(".").resolve()
    if (root / ".claude" / "settings.local.json").exists():
        raise PermissionError(".claude/settings.local.json exists: stop and report")
    if argv[0] == "make":
        check_freeze(root)
        make(root)
    elif argv[0] == "run":
        run(int(argv[1]), root)
    elif argv[0] == "smoke":
        run(int(argv[1]), root, smoke=True)
    elif argv[0] == "order":
        print(" ".join(map(str, ORDER)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as exc:
        print(f"N2 CONFIRM STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(3)
