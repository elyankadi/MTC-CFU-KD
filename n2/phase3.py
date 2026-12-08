"""N2 Phase-3 refinement runner (DEVELOPMENT, exploratory; never confirmatory seeds).

  python -m n2.phase3 c10 <seed> [arm ...]        CIFAR-10 cells not used by the Phase-2 pilot (DEV_C10)
  python -m n2.phase3 cell <run_dir> [arm ...]    a completed N2 full-dataset pilot cell (outputs/n2/cell_*)

Differences from the Phase-2 pilot runner (n2/pilot.py), by design:
  * single departing-client round for every candidate; multi-round arms are controls only;
  * every total round t = 1..21 is saved and evaluated (fixed shorter budgets and adaptive stopping are then
    evaluated post hoc from the same trajectory; a checkpoint at t IS the algorithm stopped after t rounds);
  * per-round SERVER-SIDE signals are logged for adaptive stopping (no leaver data, no test set, no
    retraining reference):  ret_train_loss = mean CE of the received global model on retained clients'
    own training data (what clients compute before local training and report), upd_norm = ||theta_t - theta_t-1||;
  * NO uploads cache: every arm pays its own leaver-round retained training (fixes the Phase-2 timing artefact);
  * the pre-request cost of the confidence history is measured for ALL potential departing clients.

Arms (estimator x preservation x selection; all one leaver round, K = 400):
  R1          frozen MTC-CFU                     (k-hat,  CE,  history)
  FL          final-loss selection               (k-hat,  CE,  M0 loss)
  PKD         KD preservation                    (k-hat,  KD,  history)
  DMP         damped estimator                   (k_mix,  CE,  history)   k_mix = round((k-hat + k_DC) / 2)
  PKD_DMP, PKD_FL, DMP_FL, PKD_DMP_FL           combinations
  DC          corrected estimator (reference)    (k_DC,   CE,  history)
  controls:   SRAND (random selection), R1_K800 (1 round, 800 steps), R2_DOUBLE (2 rounds x 400)
k_mix is declared a priori (midpoint of a downward-biased and an upward-biased estimate; N1 V-6 / X-H4),
not tuned.
"""
import json
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import n2  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

DEV_C10 = {434, 435, 439, 440, 444, 445, 446, 447, 448}      # pilot-pool seeds NOT used in Phase 2
DEV_CELLS = set(range(801, 811))
CONFIRM = set(range(811, 900))
TOTAL = 21
CAP_S = 60.0 * 3600       # N2 development pool (pilot + CFU study + cells + Phase 3), GPU-s


def arms():
    from n2.mtc2 import Variant as V
    return OrderedDict((v.name, v) for v in [
        V("R1", note="frozen MTC-CFU"),
        V("FL", plans=("m0_fl",), note="final-loss selection"),
        V("PKD", preserve="kd", note="KD preservation"),
        V("DMP", plans=("mix",), note="damped estimator k_mix"),
        V("PKD_DMP", plans=("mix",), preserve="kd"),
        V("PKD_FL", plans=("m0_fl",), preserve="kd"),
        V("DMP_FL", plans=("mix_fl",)),
        V("PKD_DMP_FL", plans=("mix_fl",), preserve="kd"),
        V("DC", plans=("dc",), note="corrected estimator (reference)"),
        V("SRAND", plans=("random",), note="control: random selection"),
        V("R1_K800", steps=(800,), note="control: compute"),
        V("R2_DOUBLE", rounds=(1, 2), steps=(400, 400), plans=("m0", "m0"), note="control: participation"),
        # added 4 Dec 23:10 UTC (decision D-N11), run only via N2_P3_PREFIX=p3x into separate directories:
        V("PKD_SRAND", plans=("random",), preserve="kd", note="ablation: random selection under KD preservation"),
        # added 5 Dec 14:50 UTC (decision D-N15): is the KD anchor needed, or only the absence of CE re-fitting?
        V("NOPRES", preserve="none", note="ablation: no preservation term (forget term only)"),
        V("NOPRES_DMP", plans=("mix",), preserve="none", note="ablation: no preservation, damped estimator"),
    ])


SUPP = {"PKD_SRAND", "NOPRES", "NOPRES_DMP"}        # supplementary arms: only via N2_P3_PREFIX=p3x


def make_runner(kind, arg, root):
    from n2 import pilot
    pilot.SAVE = tuple(range(1, TOTAL + 1))
    pilot.CAP_S = CAP_S
    from n1 import mcgr, mtc_cfu as mtc, mtc_dc as dc

    class P3:
        def m0_plan(self, kind_):
            if kind_ in self.cache:
                return self.cache[kind_]
            if kind_ in ("m0", "dc", "random"):
                return pilot.Run.m0_plan(self, kind_)
            M0 = OrderedDict((k, v.to(self.dev)) for k, v in self.st["M0"].items())
            m0m = mcgr._model(M0, self.dev, False)
            t0 = time.perf_counter()
            sel = "final_loss" if kind_.endswith("_fl") else "history"
            cfg = mtc.MTCConfig(selection=sel)
            base = mtc.plan(m0m, self.xU, self.yU, self.xV, self.yV, self.hist, cfg)
            if kind_ == "m0_fl":
                pl = base
            elif kind_ in ("mix", "mix_fl"):
                lab = np.asarray(self.train.labels)
                Nc = np.bincount(np.concatenate([lab[np.asarray(c["train"])] for c in self.m["clients"].values()]),
                                 minlength=dc.NUM_CLASSES).astype(float)
                d = dc.plan(m0m, self.xU, self.yU, self.xV, self.yV, self.hist, Nc, cfg, dc.DCConfig())
                k_mix = int(round(0.5 * (base["k_hat"] + d["k_DC"])))
                lg = mtc.m0_predictions(m0m, self.xU, self.yU).cpu()
                correct = (lg.argmax(1) == self.yU.cpu()).numpy()
                S = mtc.select(base["scores"], correct, k_mix)
                pl = dict(base, S=S, keep=np.setdiff1d(np.arange(len(self.yU)), S), k_hat=int(len(S)),
                          k_frozen=int(base["k_hat"]), k_DC=int(d["k_DC"]), k_mix=k_mix)
            else:
                raise ValueError(kind_)
            pl = dict(pl, plan_s=time.perf_counter() - t0)
            self.cache[kind_] = pl
            return pl

        def run_variant(self, v):
            self.cache = {k: x for k, x in self.cache.items() if not (isinstance(k, tuple) and k[0] == "ups")}
            return pilot.Run.run_variant(self, v)

    if kind == "c10":
        s = int(arg)
        if s not in DEV_C10:
            raise PermissionError(f"{s} is not a Phase-3 CIFAR-10 development seed")

        class R(P3, pilot.Run):
            pass
        r = R(root, s)
        r.ds = "cifar10"
        r.src_desc = r.src.as_posix()
        return r

    # full-dataset N2 pilot cell
    rd = Path(arg)
    info = json.loads((rd / "run.json").read_text("utf-8"))
    if not (rd / "DONE.json").exists():
        raise PermissionError(f"{rd} is not a completed cell")
    s, ds = int(info["seed"]), info["dataset"]
    if s not in DEV_CELLS or s in CONFIRM:
        raise PermissionError(f"{s} is not an N2 development cell")
    from n2 import adapter
    adapter.apply(ds)
    from src.config import load_config
    from src.data import CIFAR10Local, load_manifest, verify_manifest_dataset
    from src.env import configure_determinism
    from src.retrain import load_retrain_config
    from rc1 import integrity, store
    from rc1.registry import GateRefused, sha256_file
    from n2.cell import LOCK
    e = json.loads((root / LOCK).read_text("utf-8"))["manifests"][str(s)]
    p = root / e["path"]
    m = load_manifest(p)
    if sha256_file(p) != e["file_sha256"] or m["manifest_sha256"] != e["manifest_sha256"]:
        raise PermissionError("manifest differs from the N2 lock")

    class Reg:
        def role(self, seed):
            if seed != s:
                raise GateRefused(f"Phase-3 cell admits seed {s} only")
            return "n2_dev_cell"

    class R(P3, pilot.Run):
        def __init__(self):
            self.root, self.s, self.ds = root, s, ds
            configure_determinism()
            self.dev = "cuda"
            self.fed_cfg, _ = load_config(root / "configs/fedavg.json")
            self.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
            self.train = CIFAR10Local(integrity.DATA_DIR, train=True)
            self.test = CIFAR10Local(integrity.DATA_DIR, train=False)
            verify_manifest_dataset(m, self.train)
            self.m, self.minfo = m, {"path": e["path"], "manifest_sha256": e["manifest_sha256"], "alpha": e["alpha"],
                                     "dataset": ds}
            self.src = rd
            self.src_desc = rd.as_posix()
            ld = lambda nm: store.load_state(rd / f"{nm}.pt")[0]  # noqa: E731
            self.st = OrderedDict((k, ld(k)) for k in ("M0", "A100", "B100", "C100", "RO", "CFU_c01"))
            self.st["CFU"] = self.st.pop("CFU_c01")
            h = json.loads((rd / "confidence_history.json").read_text("utf-8"))
            self.hist = torch.tensor(h["mean"], dtype=torch.float64)
            self.leaver = str(m["leaver"]["client_id"])
            self.p_u = float(m["leaver"]["p_u"])
            cu = m["clients"][self.leaver]
            self.xU, self.yU = mcgr._tensors(self.train, cu["train"], self.dev)
            self.xV, self.yV = mcgr._tensors(self.train, cu["val"], self.dev)
            self.reg = Reg()
            self.cache = {}
    return R()


@torch.no_grad()
def server_signals(r, states):
    """Per-round signals the server can obtain without leaver data, test data or retraining references."""
    from n1 import mcgr
    if not hasattr(r, "_ret"):
        r._ret = []
        for c, cl in r.m["clients"].items():
            if c != r.leaver:
                r._ret.append(mcgr._tensors(r.train, cl["train"], r.dev))
    prev = r.st["M0"]
    out = OrderedDict()
    for t in sorted(states):
        st = states[t]
        model = mcgr._model(OrderedDict((k, v.to(r.dev)) for k, v in st.items()), r.dev, False)
        tot, n = 0.0, 0
        for x, y in r._ret:
            for i in range(0, len(y), 4000):
                tot += float(F.cross_entropy(model(x[i:i + 4000]).double(), y[i:i + 4000], reduction="sum"))
            n += len(y)
        un = float(torch.sqrt(sum(((st[k].double() - prev[k].double().cpu()) ** 2).sum()
                                  for k in st if st[k].is_floating_point())))
        out[t] = {"ret_train_loss": tot / n, "upd_norm": un}
        prev = st
    return out


def prerequest_all_clients(r):
    """20 forward passes over EVERY client's training data (each potential leaver scores its own data at the
    20 logged checkpoints) + per-round FedAvg cost, to express the history cost as a fraction of M0 training."""
    from n1 import mcgr, stage2
    model = mcgr._model(OrderedDict((k, v.to(r.dev)) for k, v in r.st["M0"].items()), r.dev, False)
    data = [mcgr._tensors(r.train, cl["train"], r.dev) for cl in r.m["clients"].values()]
    n_all = sum(len(y) for _, y in data)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            for x, y in data:
                for i in range(0, len(y), 4000):
                    torch.softmax(model(x[i:i + 4000]).double(), 1).gather(1, y[i:i + 4000, None])
    torch.cuda.synchronize(); hist_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    stage2.round_uploads(r.st["M0"], 101, r.m, r.train, r.fed_cfg, r.dev)       # one full 10-client round
    torch.cuda.synchronize(); round_s = time.perf_counter() - t0
    return {"history_all_clients_s": hist_s, "n_train_all_clients": n_all, "history_bytes_all_clients": 8 * n_all,
            "fedavg_round_s": round_s, "M0_train_est_s": 100 * round_s,
            "history_fraction_of_M0": hist_s / (100 * round_s)}


def main(argv):
    root = Path(".").resolve()
    if (root / ".claude" / "settings.local.json").exists():
        raise PermissionError(".claude/settings.local.json exists: stop and report")
    from src.checkpoint import code_version, weights_sha256
    from rc1 import store
    from n2.eval2 import N2Evaluator as Evaluator      # N1 metrics + typA/memA (retrain-relative)
    A = arms()
    r = make_runner(argv[0], argv[1], root)
    import os
    prefix = os.environ.get("N2_P3_PREFIX", "p3")          # "p3x": supplementary arms, separate directories
    names = argv[2:] or [n for n in A if n not in SUPP]
    if prefix == "p3" and SUPP & set(names):
        raise PermissionError("supplementary arms run only with N2_P3_PREFIX=p3x")
    run_dir = root / "outputs/n2" / f"{prefix}_{r.ds}_s{r.s}_{store.now_utc().replace(':', '')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    r.log = store.Log(run_dir / "run.log", run_dir / "ledger.jsonl")
    r.ledger_s = 0.0
    store.write_json(run_dir / "run.json", {"seed": r.s, "dataset": r.ds, "source": r.src_desc,
                                            "manifest": r.minfo, "code": code_version(root),
                                            "arms": {n: A[n].as_dict() for n in names},
                                            "gpu": torch.cuda.get_device_name(0), "started_utc": store.now_utc()})
    pre, _ = r.item("prerequest_all_clients", lambda: prerequest_all_clients(r))
    store.write_json(run_dir / "prerequest.json", pre)
    E = Evaluator(r, r.m, r.s, r.st)
    ev = OrderedDict()
    for nm in ("M0", "A100", "B100", "C100", "RO", "CFU"):
        ev[nm], _ = r.item(f"eval_{nm}", lambda: E(r.st[nm]))
    store.write_json(run_dir / "evals_base.json", ev)
    for n in names:
        v = A[n]
        try:
            torch.cuda.reset_peak_memory_stats()
            saved, logs, sec = r.run_variant(v)
            sec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            sig, sec["signals_s"] = r.item(f"signals_{n}", lambda: server_signals(r, saved))
            evn = OrderedDict()
            t0 = time.perf_counter()
            for t, st in saved.items():
                evn[t], _ = r.item(f"eval_{n}_t{t}", lambda: E(st))
            sec["eval_s"] = time.perf_counter() - t0
            rec = {"variant": v.as_dict(), "rounds_log": logs, "seconds": sec, "signals": sig, "evals": evn,
                   "state_sha256": {t: weights_sha256(x) for t, x in saved.items()}}
            if n == "R1" and "MTC_r20" in r.st:
                rec["reproduces_frozen_MTC_r20"] = rec["state_sha256"][21] == weights_sha256(r.st["MTC_r20"])
            store.write_json(run_dir / f"arm_{n}.json", json.loads(json.dumps(rec, default=float)))
            print(f"arm {n} ok", flush=True)
        except Exception as exc:
            store.write_json(run_dir / f"arm_{n}.json", {"exception": f"{type(exc).__name__}: {exc}",
                                                         "traceback": traceback.format_exc()})
            print(f"arm {n} raised {type(exc).__name__}: {exc}", flush=True)
    store.write_json(run_dir / "DONE.json", {"finished_utc": store.now_utc(), "gpu_seconds": r.ledger_s})
    print("done", run_dir)
    raised = [n for n in names if "exception" in json.loads((run_dir / f"arm_{n}.json").read_text("utf-8"))]
    if raised:                                   # make arm failures visible to the queue (D-N16)
        print(f"N2 PHASE3 ARMS RAISED: {raised}", flush=True)
        sys.exit(5)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as exc:
        print(f"N2 PHASE3 STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(3)
