"""N2 clean efficiency benchmark (decision D-N1): timings for efficiency claims come ONLY from this script,
run with no other job on the GPU (the GPU process list is recorded). Accuracy is not evaluated here.

  python -m n2.timing_bench c10 <dev seed> [repeats] [noA100]
  python -m n2.timing_bench cell <completed cell run_dir> [repeats] [noA100]
  ("noA100" skips the retraining timing; smoke tests only)

Decomposition (every post-request cost in N2 is built from these measured parts):
  * arm-specific part = everything up to and including the last departing-client round: plan(s), teacher logits
    (KD), the leaver-round retained uploads, the leaver's local unlearning and aggregation. Measured per arm as
    synchronised wall time of run_variant with `total` = last leaver round (no recovery), plus its components;
  * recovery rounds: retained-only FedAvg rounds, the identical computation as the RO baseline, so the per-round
    recovery cost = RO_s / 20 (RO runs 20 retained-only rounds from M0);
  * CFU (c01, 20 rounds, incl. generator distillation and calibration), exact retraining A100 (100 rounds);
  * pre-request: confidence history for ALL ten potential departing clients + one 10-client FedAvg round.
Cost(arm, T) = arm_specific + (T - last_leaver_round) * RO_s / 20.
"""
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import n2  # noqa: F401
import torch


def gpu_apps():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        return [x.strip() for x in out.splitlines() if "python" in x.lower()]   # other ML jobs on the GPU
    except Exception as e:                       # recorded, not hidden
        return [f"nvidia-smi failed: {e}"]


def main(argv):
    root = Path(".").resolve()
    if (root / ".claude" / "settings.local.json").exists():
        raise PermissionError(".claude/settings.local.json exists: stop and report")
    from n2 import phase3, pilot
    reps = int(argv[2]) if len(argv) > 2 and argv[2].isdigit() else 5
    r = phase3.make_runner(argv[0], argv[1], root)
    from src.checkpoint import code_version
    from rc1 import cells, store, trajectories as tj
    A = phase3.arms()
    run_dir = root / "outputs/n2" / f"timing_{r.ds}_s{r.s}_{store.now_utc().replace(':', '')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    r.log = store.Log(run_dir / "run.log", run_dir / "ledger.jsonl")
    r.ledger_s = 0.0
    info = {"seed": r.s, "dataset": r.ds, "source": r.src_desc, "code": code_version(root), "repeats": reps,
            "gpu": torch.cuda.get_device_name(0), "started_utc": store.now_utc(), "gpu_apps_at_start": gpu_apps(),
            "model_bytes": int(sum(v.numel() * v.element_size() for v in r.st["M0"].values())),
            "n_clients": len(r.m["clients"]), "arms": list(A), "own_pid": os.getpid()}
    store.write_json(run_dir / "run.json", info)
    base, _ = cells.load_base_config(root)
    cfg = cells.cell_config(base, "c01")
    res = OrderedDict()
    for k in range(reps):
        rep = OrderedDict()
        rep["prerequest"], _ = r.item(f"prerequest_rep{k}", lambda: phase3.prerequest_all_clients(r))
        rep["arms"] = OrderedDict()
        for n, v in A.items():
            r.cache = {}                                   # plans and uploads re-computed in every repeat
            vv = replace(v, total=max(v.rounds))           # stop after the last departing-client round
            pilot.SAVE = (vv.total,)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _, logs, sec = r.run_variant(vv)
            torch.cuda.synchronize()
            rep["arms"][n] = {"wall_s": time.perf_counter() - t0, "components": sec,
                              "last_leaver_round": vv.total, "leaver_rounds": len(v.rounds), "steps": list(v.steps),
                              "k": [lg["k_hat"] for lg in logs]}
        # direct end-to-end measurements (added 5 Dec; protocol §3): complete runs, not assembled from components
        rep["e2e"] = OrderedDict()
        for lab, arm, total in (("KD_T3", "PKD_DMP", 3), ("KD_T1", "PKD_DMP", 1), ("N1_T21", "R1", 21)):
            if arm not in A:
                continue
            r.cache = {}
            pilot.SAVE = (total,)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r.run_variant(replace(A[arm], total=total))
            torch.cuda.synchronize()
            rep["e2e"][lab] = time.perf_counter() - t0
        _, rep["CFU_c01_s"] = r.item(f"CFU_rep{k}", lambda: tj.cfu_trajectory(
            r.st["M0"], pilot.T_L, 20, tj.make_refs(r.st["M0"], f"n2/timing/{r.ds}/s{r.s}/M0", r.m, r.dev),
            r.train, r.m, cfg, r.fed_cfg, r.dev))
        _, rep["RO_s"] = r.item(f"RO_rep{k}", lambda: tj.retained_only(
            r.st["M0"], pilot.T_L, 20, {20}, r.m, r.train, r.fed_cfg, r.rt_cfg, r.dev))
        rep["gpu_apps"] = gpu_apps()
        res[f"rep{k}"] = rep
        store.write_json(run_dir / f"timings_rep{k}.json", json.loads(json.dumps(rep, default=float)))
    if "noA100" not in argv:
        _, res["A100_s"] = r.item("A100", lambda: tj.retrain(r.m, r.train, r.fed_cfg, r.rt_cfg, (100,), r.dev))
    res["gpu_apps_at_end"] = gpu_apps()
    store.write_json(run_dir / "timings.json", json.loads(json.dumps(res, default=float)))
    store.write_json(run_dir / "DONE.json", {"finished_utc": store.now_utc(), "gpu_seconds": r.ledger_s})
    print("done", run_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
