"""Analysis of the MCGR preliminary evaluation (CPU, read-only). n1/MCGR_SPEC.md sections 7-8.

  python -m n1.analyze_mcgr <mcgr_prelim run dir>

Per (alpha, seed, arm): g = ACC_u(arm) - ACC_u(Retrain*), U_val, U_test (vs Retrain*), R predicate
(|g| <= b2, U_val, U_test >= -0.02), Mem-set accuracy (M0 right, Retrain* and Retrain-B wrong;
Retrain-C is the unbiased reference), loss-MIA AUC (leaver members vs class-matched TEST
non-members; V_u is not used because MCGR uses it), leaver held-out accuracy vs Retrain*
(distribution-level damage), and the frozen GO/NO-GO rule.
"""
import json
import statistics as st
import sys
from collections import OrderedDict
from pathlib import Path

import n1  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from rc1 import integrity, store
from rc1.metrics import eval_indices
from src.data import CIFAR10Local

from n1 import mcgr
from n1.mcgr_prelim import SEEDS, STAGE2_A, STAGE2_C, load_cell

ANALYSIS = Path("outputs/n1/stage2_analysis_2026-11-24T190908Z/analysis.json")
MAIN = ("MCGR_P", "MCGR_W", "B_FEDOSD", "B_FEDCARE", "B_MEMPRUNE")
ABL = ("AB_NOGATE", "AB_GATEONLY", "AB_NOCW", "AB_NOBOUND")


def auc(pos, neg):
    x = np.concatenate([pos, neg])
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    n1_, n0 = len(pos), len(neg)
    return float((r[:n1_].sum() - n1_ * (n1_ + 1) / 2) / (n1_ * n0))


def test_nonmembers(test, yD, seed, n_max=3000):
    """Class-matched test-set sample (same class shares as the leaver's training data)."""
    rng = np.random.default_rng(1000 + seed)
    ty = np.asarray(test.labels)
    n = min(n_max, len(yD))
    out = []
    for k in range(10):
        nk = int(round(n * float((yD == k).float().mean())))
        pool = np.flatnonzero(ty == k)
        out.extend(rng.choice(pool, min(nk, len(pool)), replace=False).tolist())
    return sorted(out)


@torch.no_grad()
def member_stats(state, xD, yD, xT, yT, extra=None):
    """(correct mask on D_u, loss-MIA AUC D_u vs test non-members, extras). extras: accuracy on
    the class-matched test sample (leaver-distribution accuracy, untouched by any arm) and, for
    the V_u halves, accuracy and MIA AUC (V_dir vs test) -- added after the seed-401 V_dir
    observation; descriptive only, not part of the frozen decision rule."""
    m = mcgr._model(state, "cpu", False)
    lD, cD = mcgr.per_sample(m, xD, yD)
    lT, cT = mcgr.per_sample(m, xT, yT)
    ex = {"acc_test_leaverdist": float(cT.mean())}
    for nm, (x, y) in (extra or {}).items():
        l, c = mcgr.per_sample(m, x, y)
        ex[f"acc_{nm}"] = float(c.mean())
        ex[f"mia_{nm}_vs_test"] = auc(-l.numpy(), -lT.numpy())
    return cD.numpy().astype(bool), auc(-lD.numpy(), -lT.numpy()), ex


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = Path(argv[0])
    root = Path(".").resolve()
    torch.set_num_threads(12)
    A = json.loads(ANALYSIS.read_text("utf-8"))
    train = CIFAR10Local(integrity.DATA_DIR, train=True)
    test = CIFAR10Local(integrity.DATA_DIR, train=False)
    res = {"run": str(run), "per_alpha": {}}
    for alpha in (0.5, 1.0):
        akey = {0.5: "0.5", 1.0: "1.0"}[alpha]
        refs = A["per_alpha"][akey]["refs"]
        pga_rows = A["per_alpha"][akey]["rows"]["PGA_P"]
        sdir = root / (STAGE2_A if alpha == 0.5 else STAGE2_C)
        rows = OrderedDict()
        for s in SEEDS[alpha]:
            c = load_cell(root, train, alpha, s)
            ev2 = json.loads(next(sdir.glob(f"a*_s{s}/evals.json")).read_text("utf-8"))["evals"]
            ref = ev2["A100"]
            idx = eval_indices(c["m"])
            xD, yD = mcgr._tensors(train, idx["u_train"], "cpu")
            tn = test_nonmembers(test, yD, s)
            xT, yT = mcgr._tensors(test, tn, "cpu")
            dir_idx, chk_idx = mcgr.split_val(idx["u_val"], train.labels, s)
            extra = {"V_dir": mcgr._tensors(train, dir_idx, "cpu"),
                     "V_chk": mcgr._tensors(train, chk_idx, "cpu")}
            corr, mia, exs = {}, {}, {}
            for nm in ("M0", "A100", "B100", "C100", "PGA_r20"):
                corr[nm], mia[nm], exs[nm] = member_stats(c["st"][nm], xD, yD, xT, yT, extra)
            mem = corr["M0"] & ~corr["A100"] & ~corr["B100"]
            b2, nf2 = refs[str(s)]["b2"], refs[str(s)]["nf2"]
            cell = {"b2": b2, "nf2": nf2, "mem_size": int(mem.sum()),
                    "C100_mem_acc": float(corr["C100"][mem].mean()),
                    "A100_mia": mia["A100"], "C100_mia": mia["C100"], "ref_extras": exs,
                    "arms": OrderedDict()}
            cell["arms"]["PGA"] = {"g": pga_rows[str(s)]["g"],
                                   "U_val": pga_rows[str(s)]["U_val"],
                                   "U_test": pga_rows[str(s)]["U_test"],
                                   "mem_acc": float(corr["PGA_r20"][mem].mean()),
                                   "mia": mia["PGA_r20"],
                                   "u_val_minus_ref": ev2["PGA_P_r20"]["u_val"]["acc"]
                                   - ref["u_val"]["acc"], **exs["PGA_r20"],
                                   "leaverdist_minus_ref": exs["PGA_r20"]["acc_test_leaverdist"]
                                   - exs["A100"]["acc_test_leaverdist"]}
            d = run / f"a{alpha:g}_s{s}"
            for arm in MAIN + ABL:
                p = d / f"{arm}.pt"
                if not p.exists():
                    continue
                state, _ = store.load_state(p)
                ev = json.loads((d / f"{arm}.eval.json").read_text("utf-8"))
                cr, mi, ex = member_stats(state, xD, yD, xT, yT, extra)
                row = {"g": ev["u_train"]["acc"] - ref["u_train"]["acc"],
                       "U_val": ev["r_val"]["acc"] - ref["r_val"]["acc"],
                       "U_test": ev["test"]["acc"] - ref["test"]["acc"],
                       "acc_u": ev["u_train"]["acc"], "acc_r_val": ev["r_val"]["acc"],
                       "mem_acc": float(cr[mem].mean()), "mia": mi,
                       "u_val_minus_ref": ev["u_val"]["acc"] - ref["u_val"]["acc"], **ex,
                       "leaverdist_minus_ref": ex["acc_test_leaverdist"]
                       - exs["A100"]["acc_test_leaverdist"]}
                lg = json.loads((d / f"{arm}.log.json").read_text("utf-8"))
                last = lg["rounds"][-1]
                if "gap_after" in last:
                    row["Gamma_final"] = last["gap_after"]["Gamma"]
                    row["tau_final"] = 2 * last["gap_after"]["SE"]
                rs = [r.get("restore", []) for r in lg["rounds"]]
                row["restore_steps_accepted"] = sum(1 for r in rs for e in r if e.get("accepted"))
                row["restore_guard_stops"] = sum(1 for r in rs for e in r
                                                 if e.get("stop") == "guard")
                gates = [g["frac_energy_removed"] for r in lg["rounds"]
                         for g in r.get("gate", {}).values()]
                if gates:
                    row["gate_mean_frac_removed"] = float(np.mean(gates))
                cell["arms"][arm] = row
            for arm, row in cell["arms"].items():
                row["R"] = bool(abs(row["g"]) <= b2 and row["U_val"] >= -0.02
                                and row["U_test"] >= -0.02)
                row["overshoot"] = bool(row["g"] < -b2)
            rows[str(s)] = cell
            print(f"alpha {alpha} seed {s} analysed", flush=True)
        res["per_alpha"][akey] = rows
    res["decision"] = decide(res)
    out = run / "analysis_mcgr.json"
    out.write_text(json.dumps(res, indent=1), "utf-8")
    print(json.dumps(res["decision"], indent=1))
    print(f"-> {out}")


def _med(xs):
    return st.median(xs) if xs else None


def decide(res):
    """Frozen rule (MCGR_SPEC.md section 8)."""
    def arm_vals(akey, arm, k):
        return [c["arms"][arm][k] for c in res["per_alpha"][akey].values() if arm in c["arms"]]
    a05 = "0.5"
    cand = {}
    for arm in ("MCGR_P", "MCGR_W"):
        g = arm_vals(a05, arm, "g")
        uv = arm_vals(a05, arm, "U_val")
        cand[arm] = {"median_abs_g": _med([abs(x) for x in g]), "n": len(g),
                     "utility_ok": len(uv) == 5 and min(uv) >= -0.02}
    ok = [a for a in cand if cand[a]["utility_ok"] and cand[a]["n"] == 5]
    pool = ok or [a for a in cand if cand[a]["n"] == 5]
    if not pool:
        return {"selected": None, "GO": False, "reason": "MCGR arms incomplete"}
    if len(pool) == 2 and abs(cand["MCGR_P"]["median_abs_g"]
                              - cand["MCGR_W"]["median_abs_g"]) < 0.005:
        sel = "MCGR_P"
    else:
        sel = min(pool, key=lambda a: cand[a]["median_abs_g"])
    crit = {}
    for akey, cells in res["per_alpha"].items():
        cs = [c for c in cells.values() if sel in c["arms"]]
        if len(cs) != 5:
            crit[akey] = {"complete": False}
            continue
        g = [c["arms"][sel]["g"] for c in cs]
        gp = [c["arms"]["PGA"]["g"] for c in cs]
        nf2 = [c["nf2"] for c in cs]
        a = _med(gp) - _med(g) > _med(nf2)
        b = all(c["arms"][sel]["U_val"] >= -0.02 and c["arms"][sel]["U_test"] >= -0.02
                for c in cs)
        cdiff = _med([c["arms"][sel]["mem_acc"] - c["C100_mem_acc"] for c in cs])
        cc = cdiff <= 0.10
        d = sum(c["arms"][sel]["overshoot"] for c in cs) <= 1
        crit[akey] = {"complete": True, "median_g": _med(g), "median_g_PGA": _med(gp),
                      "median_nf2": _med(nf2), "a_beats_PGA_by_nf2": a,
                      "b_utility_all_seeds": b, "median_mem_minus_C100": cdiff,
                      "c_mem_within_0.10": cc,
                      "n_overshoot": sum(c["arms"][sel]["overshoot"] for c in cs),
                      "d_overshoot_le_1": d, "pass": a and b and cc and d}
    go = all(v.get("pass", False) for v in crit.values())
    return {"start_selection_alpha0.5": cand, "selected": sel, "criteria": crit, "GO": go}


if __name__ == "__main__":
    main()
