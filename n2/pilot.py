"""N2 Phase-2 pilot runner (exploratory).  python -m n2.pilot <seed> [variant ...]

Runs MTC-CFU schedule variants (n2/mtc2.py) on CIFAR-10 cells that were already consumed by the frozen
N1 evaluations (431-448). Re-used read-only from those cells: M0, A100, B100, C100 and the leaver's
confidence-history mean. Nothing in outputs/n1 is written. These seeds are PILOT seeds for N2: no N2
confirmatory claim may use them. Retraining states are used only by the evaluator.

The first variant (R1) is the frozen method; its final state must hash-equal the stored MTC_r20.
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

from src.checkpoint import code_version, weights_sha256
from src.config import load_config
from src.data import CIFAR10Local
from src.env import configure_determinism
from src.retrain import load_retrain_config

from rc1 import integrity, store, trajectories as tj
from rc1.registry import GateRefused, accepted_gate_view

from n1 import mcgr, mtc_cfu as mtc, mtc_dc as dc, stage2
from n1.mtc_eval import Evaluator
from n1 import mtc_registry, val_registry
from n2 import mtc2
from n2.mtc2 import Variant as V

OUT = Path("outputs/n2")
T_L = 100
SAVE = (1, 2, 3, 6, 11, 16, 21)
PILOT_SEEDS = set(range(431, 449))
CAP_S = 6.0 * 3600            # N2 pilot cap (Phases 2-3 together), GPU-seconds measured as synchronised wall time

VARIANTS = OrderedDict((v.name, v) for v in [
    V("R1", note="frozen MTC-CFU (1 leaver round, K=400)"),
    V("R1_K800", steps=(800,), note="1 round, doubled local steps (compute control for R2_DOUBLE)"),
    V("R2_SPLIT", rounds=(1, 2), steps=(200, 200), plans=("m0", "m0"), note="2 rounds, same total steps"),
    V("R2_DOUBLE", rounds=(1, 2), steps=(400, 400), plans=("m0", "m0"), note="2 rounds, doubled steps"),
    V("R2_REPLAN", rounds=(1, 2), steps=(400, 400), plans=("m0", "replan"), note="2nd round re-estimates k, S, targets"),
    V("R2_LATE", rounds=(1, 11), steps=(400, 400), plans=("m0", "replan"), note="2nd round after 9 recovery rounds"),
    V("R3_SPLIT", rounds=(1, 2, 3), steps=(133, 133, 134), plans=("m0",) * 3, note="3 rounds, same total steps"),
    V("DC", plans=("dc",), note="k-hat_DC (corrected estimator) integrated, global allocation"),
    V("PKD", preserve="kd", note="preservation by KL to M0 on D_u minus S"),
    V("SRAND", plans=("random",), note="selection control: k-hat random members of C"),
])


class Refused(RuntimeError):
    pass


class PilotRegistry:
    def role(self, seed):
        if not isinstance(seed, int) or isinstance(seed, bool) or seed not in PILOT_SEEDS:
            raise GateRefused(f"seed {seed!r} is not an N2 pilot seed")
        return "n2_pilot"


def cell_dir(root, s):
    pat = f"mtc_eval_s{s}_*" if s <= 440 else f"val_eval_s{s}_*"
    for d in sorted((root / "outputs/n1").glob(pat)):
        for c in d.glob(f"a*_s{s}"):
            if (c / "DONE.json").exists():
                return c
    raise Refused(f"no completed N1 cell for seed {s}")


def spent(root):
    tot = 0.0
    for p in (root / OUT).glob("*/ledger.jsonl"):
        for line in p.read_text("utf-8").splitlines():
            if line.strip():
                tot += float(json.loads(line).get("seconds", 0.0))
    return tot


class Run:
    def __init__(self, root, s):
        self.root, self.s = root, s
        configure_determinism()
        self.dev = "cuda"
        self.fed_cfg, _ = load_config(root / "configs/fedavg.json")
        self.rt_cfg, _ = load_retrain_config(root / "configs/retrain_dev.json")
        self.train = CIFAR10Local(integrity.DATA_DIR, train=True)
        self.test = CIFAR10Local(integrity.DATA_DIR, train=False)
        reg = mtc_registry if s <= 440 else val_registry
        self.m, self.minfo = reg.load_locked_manifest(s, self.train, root)
        self.src = cell_dir(root, s)
        ld = lambda nm: store.load_state(self.src / f"{nm}.pt")[0]  # noqa: E731  (hash-checked)
        self.st = OrderedDict((k, ld(k)) for k in ("M0", "A100", "B100", "C100", "RO", "CFU", "MTC_r20"))
        h = json.loads((self.src / "confidence_history.json").read_text("utf-8"))
        self.hist = torch.tensor(h["mean"], dtype=torch.float64)
        self.leaver = str(self.m["leaver"]["client_id"])
        self.p_u = float(self.m["leaver"]["p_u"])
        cu = self.m["clients"][self.leaver]
        self.xU, self.yU = mcgr._tensors(self.train, cu["train"], self.dev)
        self.xV, self.yV = mcgr._tensors(self.train, cu["val"], self.dev)
        self.reg = PilotRegistry()
        self.cache = {}

    def item(self, label, fn):
        if spent(self.root) + self.ledger_s > CAP_S:
            raise Refused("N2 pilot GPU cap reached")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with accepted_gate_view(self.s, self.reg):
            r = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        self.ledger_s += dt
        self.log.ledger({"item": f"s{self.s}/{label}", "seconds": dt, "end_utc": store.now_utc()})
        return r, dt

    def m0_plan(self, kind):
        if kind in self.cache:
            return self.cache[kind]
        M0 = OrderedDict((k, v.to(self.dev)) for k, v in self.st["M0"].items())
        m0m = mcgr._model(M0, self.dev, False)
        t0 = time.perf_counter()
        base = mtc.plan(m0m, self.xU, self.yU, self.xV, self.yV, self.hist, mtc.MTCConfig())
        if kind == "m0":
            pl = base
        elif kind == "dc":
            lab = np.asarray(self.train.labels)   # federation class counts (any number of classes)
            Nc = np.bincount(np.concatenate([lab[np.asarray(c["train"])] for c in self.m["clients"].values()]),
                             minlength=dc.NUM_CLASSES).astype(float)
            pl = dc.plan(m0m, self.xU, self.yU, self.xV, self.yV, self.hist, Nc, mtc.MTCConfig(), dc.DCConfig())
        elif kind == "random":
            lg = mtc.m0_predictions(m0m, self.xU, self.yU).cpu()
            base = dict(base, C=np.flatnonzero((lg.argmax(1) == self.yU.cpu()).numpy()))
            pl = mtc2.random_plan(base, self.s)
        else:
            raise Refused(kind)
        pl = dict(pl, plan_s=time.perf_counter() - t0)
        self.cache[kind] = pl
        return pl

    def run_variant(self, v):
        cur, pos, saved, logs = OrderedDict(self.st["M0"]), 0, OrderedDict(), []
        lrounds = dict(zip(v.rounds, range(len(v.rounds))))
        m0_logits = None
        if v.preserve == "kd":
            m0_logits = mtc2._logits(self.st["M0"], self.xU, self.dev)
        sec = {"uploads": 0.0, "leaver": 0.0, "recovery": 0.0, "plan": 0.0}
        while pos < v.total:
            t = pos + 1
            if t in lrounds:
                j = lrounds[t]
                kind = v.plans[j]
                t0 = time.perf_counter()
                if kind == "replan":
                    pl = mtc2.replan(cur, self.xU, self.yU, self.xV, self.yV, (1.0 - self.hist).numpy(), self.dev)
                    pl["plan_s"] = time.perf_counter() - t0
                else:
                    pl = self.m0_plan(kind)
                sec["plan"] += pl["plan_s"]
                key = ("ups", t, weights_sha256(cur))
                if key in self.cache:
                    ups, w = self.cache[key]
                else:
                    (ups, w, _), dt = self.item(f"{v.name}_uploads_t{t}", lambda: stage2.round_uploads(
                        cur, T_L + t, self.m, self.train, self.fed_cfg, self.dev))
                    ups = OrderedDict((c, mtc2._cpu(u)) for c, u in ups.items())
                    self.cache[key] = (ups, w)
                    sec["uploads"] += dt
                skip = len(pl["S"]) == 0 and (kind == "replan" or pl.get("skip_leaver", False))
                if skip:                       # adaptive non-participation: retained-only FedAvg round
                    from src.fedavg import fedavg_aggregate
                    ret = OrderedDict((c, u) for c, u in ups.items() if c != self.leaver)
                    cur = fedavg_aggregate(ret, {c: x for c, x in w.items() if c != self.leaver})
                    lg = {"steps": 0, "skipped": True}
                else:
                    seed = self.s if j == 0 else self.s * 100 + j
                    (th_u, lg), dt = self.item(f"{v.name}_leaver_t{t}", lambda: mtc2.leaver_step(
                        cur, self.xU, self.yU, pl, v.steps[j], v.preserve, v.beta, seed, self.dev, m0_logits))
                    sec["leaver"] += dt
                    cur = mtc2.aggregate(ups, w, self.leaver, th_u, mtc2._cpu(cur), self.p_u)
                    lg["skipped"] = False
                logs.append({"t": t, "plan": kind, "k_hat": int(pl["k_hat"]), "k_raw": pl["k_raw"],
                             "acc_D": pl["acc_D"], "acc_V": pl["acc_V"], "n_selected": int(len(pl["S"])),
                             "plan_s": pl["plan_s"], "selected_sha": store.sha256_bytes(
                                 np.asarray(pl["S"], dtype=np.int64).tobytes()), **lg})
                pos = t
                if t in SAVE:
                    saved[t] = mtc2._cpu(cur)
            else:
                nxt = min([r for r in v.rounds if r > pos] + [v.total + 1]) - 1
                L = nxt - pos
                want = {k - pos for k in SAVE if pos < k <= nxt} | {L}
                rec, dt = self.item(f"{v.name}_recovery_t{pos + 1}-{nxt}", lambda: tj.retained_only(
                    cur, T_L + pos, L, want, self.m, self.train, self.fed_cfg, self.rt_cfg, self.dev))
                sec["recovery"] += dt
                for k in want:
                    if pos + k in SAVE:
                        saved[pos + k] = rec[k]
                cur, pos = rec[L], nxt
        return saved, logs, sec

    def main(self, names):
        run_dir = self.root / OUT / f"pilot_s{self.s}_{store.now_utc().replace(':', '')}"
        run_dir.mkdir(parents=True, exist_ok=False)
        self.log = store.Log(run_dir / "run.log", run_dir / "ledger.jsonl")
        self.ledger_s = 0.0
        store.write_json(run_dir / "run.json", {"seed": self.s, "source_cell": self.src.as_posix(),
                                                "manifest": self.minfo, "code": code_version(self.root),
                                                "variants": {n: VARIANTS[n].as_dict() for n in names},
                                                "gpu": torch.cuda.get_device_name(0), "started_utc": store.now_utc()})
        E = Evaluator(self, self.m, self.s, self.st)
        ev = OrderedDict()
        for nm in ("M0", "A100", "B100", "C100", "RO", "CFU"):
            ev[nm], _ = self.item(f"eval_{nm}", lambda: E(self.st[nm]))
        out = {}
        for n in names:
            v = VARIANTS[n]
            torch.cuda.reset_peak_memory_stats()
            saved, logs, sec = self.run_variant(v)
            sec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            hashes = {t: weights_sha256(st) for t, st in saved.items()}
            for t, st in saved.items():
                ev[f"{n}_t{t}"], _ = self.item(f"eval_{n}_t{t}", lambda: E(st))
            out[n] = {"variant": v.as_dict(), "rounds_log": logs, "seconds": sec, "state_sha256": hashes}
            if n == "R1":
                ref = weights_sha256(self.st["MTC_r20"])
                out[n]["reproduces_frozen_MTC_r20"] = hashes[21] == ref
                if hashes[21] != ref:
                    self.log.line("WARNING: R1 does not reproduce the stored frozen MTC_r20")
            store.write_json(run_dir / f"variant_{n}.json", out[n])     # one file per variant (never rewritten)
        store.write_json(run_dir / "variants.json", out)
        store.write_json(run_dir / "evals.json", ev)
        store.write_json(run_dir / "DONE.json", {"finished_utc": store.now_utc(), "gpu_seconds": self.ledger_s})
        return run_dir


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    s = int(argv[0])
    names = argv[1:] or list(VARIANTS)
    if s not in PILOT_SEEDS:
        raise Refused(f"{s} is not an N2 pilot seed")
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise Refused(f"unknown variants {unknown}")
    root = Path(".").resolve()
    if (root / ".claude" / "settings.local.json").exists():
        raise Refused(".claude/settings.local.json exists: stop and report")
    r = Run(root, s)
    print("done", r.main(names))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"N2 PILOT STOPPED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr)
        sys.exit(3)
