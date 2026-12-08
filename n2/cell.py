"""N2 full cell on any adapter dataset (exploratory until the N2 freeze).

    python -m n2.cell make <dataset> <alpha> <seed> ...     create + lock partitions (CPU)
    python -m n2.cell run <dataset> <seed> [variant ...]     one full cell

Order inside a cell (no retraining or oracle quantity can reach an algorithm):
  1. M0 = FedAvg 100 rounds; the leaver's confidence history is accumulated at rounds 5, 10, ..., 100
     (timed separately: this is the pre-request overhead of MTC-CFU);
  2. MTC-CFU variants (n2/mtc2.py schedules, via n2.pilot.Run.run_variant);
  3. references A100, B100, C100 (100 retained-only rounds from three inits/orders), RO (20 rounds from M0),
     reconstructed CFU at calibration cells c01 (frozen N1 choice) and c12 (gamma 0.8, lr 0.01, 500 steps);
  4. evaluation of every state (n1.mtc_eval.Evaluator) -- the only place retraining models are used.
"""
import json
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

PART_DIR = Path("n2/partitions")
LOCK = Path("n2/partition_lock.json")
OUT = Path("outputs/n2")
T_L, T_U = 100, 20
LOGGED = list(range(5, 101, 5))
# seed -> role. Pilot seeds may never enter N2 confirmatory analyses.
PILOT = set(range(801, 811))
CONFIRM = set(range(811, 900))


def part_path(ds, a, s):
    return PART_DIR / f"{ds}_alpha{a:g}_seed{s}.json"


def make(ds, a, seeds, root=Path(".")):
    from n2 import adapter
    adapter.apply(ds)
    from src.partition import load_training_labels, make_partition, save_manifest, validate_partition
    from rc1 import integrity, store
    from rc1.registry import sha256_file
    lock = json.loads((root / LOCK).read_text("utf-8")) if (root / LOCK).exists() else {"manifests": {}}
    labels = load_training_labels(integrity.DATA_DIR)
    for s in seeds:
        if str(s) in lock["manifests"]:
            raise PermissionError(f"seed {s} already has a locked partition")
        if s in CONFIRM:
            raise PermissionError("confirmatory partitions are created only by the N2 freeze procedure")
        p = root / part_path(ds, a, s)
        m = make_partition(labels, alpha=a, seed=s)
        validate_partition(m, labels)
        save_manifest(m, p, overwrite=False)
        lock["manifests"][str(s)] = {"dataset": ds, "alpha": a, "path": part_path(ds, a, s).as_posix(),
                                     "file_sha256": sha256_file(p), "manifest_sha256": m["manifest_sha256"],
                                     "leaver": m["leaver"]["client_id"], "p_u": m["leaver"]["p_u"],
                                     "n_u": m["leaver"]["num_train"], "created_utc": store.now_utc()}
        print(ds, a, s, "leaver", m["leaver"]["client_id"], "n_u", m["leaver"]["num_train"], "p_u",
              round(m["leaver"]["p_u"], 4))
    (root / LOCK).write_text(json.dumps(lock, indent=2, sort_keys=True), "utf-8")


def run(ds, s, names, root=Path(".")):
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
    from n1 import mcgr, mtc_cfu as mtc, stage2
    from n1.mtc_eval import Evaluator
    from n2 import pilot, mtc2

    e = json.loads((root / LOCK).read_text("utf-8"))["manifests"].get(str(s))
    if not e or e["dataset"] != ds:
        raise PermissionError(f"seed {s} has no locked {ds} partition")
    if s not in PILOT:
        raise PermissionError("only N2 pilot seeds may run before the N2 freeze")
    p = root / e["path"]
    m = load_manifest(p)
    if sha256_file(p) != e["file_sha256"] or m["manifest_sha256"] != e["manifest_sha256"]:
        raise PermissionError("manifest differs from the N2 lock")

    class Reg:
        def role(self, seed):
            if seed != s:
                raise GateRefused(f"N2 cell admits seed {s} only")
            return "n2_pilot_cell"

    class Cell(pilot.Run):
        def __init__(self):
            self.root, self.s = root, s
            configure_determinism()
            self.dev = "cuda"
            self.fed_cfg, _ = load_config(root / "configs/fedavg.json")
            self.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
            self.train = CIFAR10Local(integrity.DATA_DIR, train=True)
            self.test = CIFAR10Local(integrity.DATA_DIR, train=False)
            verify_manifest_dataset(m, self.train)
            self.m, self.minfo = m, {"path": e["path"], "manifest_sha256": e["manifest_sha256"], "alpha": e["alpha"],
                                     "dataset": ds}
            self.leaver = str(m["leaver"]["client_id"])
            self.p_u = float(m["leaver"]["p_u"])
            cu = m["clients"][self.leaver]
            self.xU, self.yU = mcgr._tensors(self.train, cu["train"], self.dev)
            self.xV, self.yV = mcgr._tensors(self.train, cu["val"], self.dev)
            self.reg = Reg()
            self.cache = {}

    pilot.CAP_S = 60.0 * 3600                       # N2 development pool; aligned with phase3.CAP_S (decision D-N2)
    c = Cell()
    run_dir = root / OUT / f"cell_{ds}_s{s}_{store.now_utc().replace(':', '')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    c.log = store.Log(run_dir / "run.log", run_dir / "ledger.jsonl")
    c.ledger_s = 0.0
    store.write_json(run_dir / "run.json", {"seed": s, "dataset": ds, "adapter": ainfo, "manifest": c.minfo,
                                            "code": code_version(root), "variants": names,
                                            "gpu": torch.cuda.get_device_name(0), "started_utc": store.now_utc()})
    cost = OrderedDict()
    # 1. M0 with the logged states; the confidence history is accumulated afterwards from those states
    saved, cost["M0_train_s"] = c.item("M0", lambda: tj.fedavg_all(
        m, c.train, c.fed_cfg, T_L, set(LOGGED) | {T_L}, c.dev))
    M0 = saved[T_L]
    hist = mtc.ConfidenceHistory(len(c.yU))

    def conf():
        for t in LOGGED:
            hist.update(mcgr._model(OrderedDict((k, v.to(c.dev)) for k, v in saved[t].items()), c.dev, False),
                        c.xU, c.yU, t)
    _, cost["confidence_history_s"] = c.item("confidence_history", conf)
    cost["confidence_history_bytes"] = 8 * len(c.yU)
    cost["model_bytes"] = int(sum(v.numel() * v.element_size() for v in M0.values()))
    del saved
    c.hist = hist.mean()
    c.st = OrderedDict([("M0", M0)])
    # 2. algorithm variants
    out = OrderedDict()
    var_states = OrderedDict()
    for n in names:
        v = pilot.VARIANTS[n]
        torch.cuda.reset_peak_memory_stats()
        st_v, logs, sec = c.run_variant(v)
        sec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        out[n] = {"variant": v.as_dict(), "rounds_log": logs, "seconds": sec,
                  "state_sha256": {t: weights_sha256(x) for t, x in st_v.items()}}
        for t, x in st_v.items():
            var_states[f"{n}_t{t}"] = x
    # 3. references and baselines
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
    sv, cost["RO_s"] = c.item("RO", lambda: tj.retained_only(M0, T_L, T_U, {T_U}, m, c.train, c.fed_cfg, c.rt_cfg,
                                                              c.dev))
    c.st["RO"] = sv[T_U]
    base, _ = cells.load_base_config(root)
    for cid in ("c01", "c12"):
        cfg = cells.cell_config(base, cid)
        r, dt = c.item(f"CFU_{cid}", lambda: tj.cfu_trajectory(M0, T_L, T_U, tj.make_refs(M0, f"n2/{ds}/s{s}/M0", m, c.dev),
                                                                c.train, m, cfg, c.fed_cfg, c.dev))
        if r.failed:
            raise RuntimeError(f"CFU {cid} failed: {r.failed}")
        c.st[f"CFU_{cid}"] = r.final_state; cost[f"CFU_{cid}_s"] = dt
    # 4. evaluation
    E = Evaluator(c, m, s, c.st)
    ev = OrderedDict()
    for nm, x in list(c.st.items()) + list(var_states.items()):
        ev[nm], _ = c.item(f"eval_{nm}", lambda: E(x))
    ev["_sets"] = {"n_mem": int(E.mem.sum()), "n_typ": int(E.typ.sum()), "n_amb": int(E.amb.sum()),
                   "n_D": len(E.yD), "n_V": len(E.yV)}
    store.write_json(run_dir / "variants.json", out)
    store.write_json(run_dir / "evals.json", ev)
    store.write_json(run_dir / "cost.json", cost)
    for nm, x in c.st.items():                      # keep references for later pilot re-use
        store.save_state(run_dir / f"{nm}.pt", x, {"seed": s, "dataset": ds, "arm": nm})
    store.write_json(run_dir / "confidence_history.json", {"rounds": hist.rounds, "mean": hist.mean().tolist()})
    store.write_json(run_dir / "DONE.json", {"finished_utc": store.now_utc(), "gpu_seconds": c.ledger_s})
    print("done", run_dir, f"{c.ledger_s:.0f} GPU-s")


def main(argv):
    root = Path(".").resolve()
    if (root / ".claude" / "settings.local.json").exists():
        raise PermissionError(".claude/settings.local.json exists: stop and report")
    if argv[0] == "make":
        make(argv[1], float(argv[2]), [int(x) for x in argv[3:]], root)
    elif argv[0] == "run":
        run(argv[1], int(argv[2]), argv[3:] or ["R1"], root)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as exc:
        print(f"N2 CELL STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(3)
