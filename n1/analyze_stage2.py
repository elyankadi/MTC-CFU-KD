"""N1 Stage 2 analysis: the metrics, labels, hypotheses and outcome of
n1/STAGE2_PREREGISTRATION.md sections 2, 7 and 8, plus the kappa selection rule of 1.4.

Pure functions over evaluation dicts (rc1.metrics.evaluate_state output). Canonical arm
names per cell: M0, A100, B100, C100, A0, A1, A2, A3_10, A3_10_mid, A3_5, A3_5_mid,
PGA_P_r{0,1,5,10,20}, PGA_C_r{0,1,5,10,20}; at alpha 0.5 also PGA_P_k{kappa}_r20 (grid).

    python -m n1.analyze_stage2          (after completed Stage 2 blocks; not before)
"""

import json
import statistics
import sys
from pathlib import Path

from rc1.metrics import tow_variant

GUARD = -0.02
MIN_RESOLVE = 4          # of 5 seeds
MIN_IMPROVE = 4
MIN_OVER = 3
MIN_UTIL_COST = 2
TIE_MARGIN = 0.005
FINAL_ARMS = ("A0", "A1", "A2", "A3_10", "A3_5", "PGA_P", "PGA_C")
REMEDIES = ("A2", "A3_10", "A3_5", "PGA_P", "PGA_C")
PGA_ARMS = ("PGA_P", "PGA_C")


class AnalysisError(ValueError):
    pass


def acc(ev, s):
    a = ev[s]["acc"]
    if a is None:
        raise AnalysisError(f"no accuracy for {s}")
    return float(a)


def final_name(arm):
    return f"{arm}_r20" if arm in PGA_ARMS else arm


def refs(ev):
    """Per-seed band and noise floor: single-replica (Stage 1) and two-replica (Stage 2)."""
    a, b, c = ev["A100"], ev["B100"], ev["C100"]
    ub, uc = abs(acc(b, "u_train") - acc(a, "u_train")), abs(acc(c, "u_train") - acc(a, "u_train"))
    nb, nc = 1.0 - tow_variant(b, a, "A"), 1.0 - tow_variant(c, a, "A")
    return {"b1": ub, "nf1": nb, "b_C": uc, "nf_C": nc, "b2": max(ub, uc), "nf2": max(nb, nc)}


def cls(g, band):
    if abs(g) <= band:
        return "WITHIN"
    return "UNDER" if g > 0 else "OVERSHOOT"


def arm_seed(ev_x, ev, rf):
    a = ev["A100"]
    g = acc(ev_x, "u_train") - acc(a, "u_train")
    out = {"towA": tow_variant(ev_x, a, "A"), "towB": tow_variant(ev_x, a, "B"),
           "towC": tow_variant(ev_x, a, "C"), "acc_u": acc(ev_x, "u_train"), "g": g,
           "r_train": acc(ev_x, "r_train"), "r_val": acc(ev_x, "r_val"),
           "test": acc(ev_x, "test"),
           "U_val": acc(ev_x, "r_val") - acc(a, "r_val"),
           "U_test": acc(ev_x, "test") - acc(a, "test"),
           "class2": cls(g, rf["b2"]), "class1": cls(g, rf["b1"])}
    if "A1" in ev:
        out["guard_vs_A1"] = acc(ev_x, "r_val") - acc(ev["A1"], "r_val")
    out["R"] = (abs(g) <= rf["b2"]) and out["U_val"] >= GUARD and out["U_test"] >= GUARD
    return out


FAILED = {"failed": True, "R": False}


def _ok(*rows):
    return all(not r.get("failed") for r in rows)


def label(rows, a1_rows, rf):
    """Per-alpha label of one arm from per-seed rows (same seed order). A seed on which the
    arm (or A1, for the improvement count) failed numerically satisfies no count."""
    n_r = sum(bool(r["R"]) for r in rows)
    n_imp = sum(_ok(r, q) and (r["towA"] - q["towA"]) > f["nf2"]
                for r, q, f in zip(rows, a1_rows, rf))
    n_over = sum(_ok(r) and r["g"] < -f["b2"] for r, f in zip(rows, rf))
    n_ucost = sum(_ok(r) and r["U_val"] < GUARD for r in rows)
    main = ("RESOLVES" if n_r >= MIN_RESOLVE else
            "IMPROVES" if n_imp >= MIN_IMPROVE else "NO-CHANGE")
    return {"label": main, "over_forgets": n_over >= MIN_OVER,
            "utility_cost": n_ucost >= MIN_UTIL_COST, "n_R": n_r, "n_improve_vs_A1": n_imp,
            "n_overshoot": n_over, "n_U_val_breach": n_ucost,
            "n_failed": sum(bool(r.get("failed")) for r in rows)}


def change_count(rows_k, rows_ref, rf):
    """Stage 1 change rule with the two-replica band and floor."""
    return sum(_ok(r, q) and ((abs(r["towA"] - q["towA"]) > f["nf2"])
                              or (abs(r["g"] - q["g"]) > f["b2"]))
               for r, q, f in zip(rows_k, rows_ref, rf))


def med(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def analyze_alpha(cells):
    """cells: {seed: {arm_name: ev}} for one alpha (5 seeds). Returns the per-alpha result."""
    seeds = sorted(cells)
    rf = [refs(cells[s]) for s in seeds]
    def row(s, f, nm):
        return arm_seed(cells[s][nm], cells[s], f) if nm in cells[s] else dict(FAILED)
    rows = {arm: [row(s, f, final_name(arm)) for s, f in zip(seeds, rf)] for arm in FINAL_ARMS}
    labels = {arm: label(rows[arm], rows["A1"], rf) for arm in FINAL_ARMS}
    h = {}
    pga_res = {a: labels[a]["label"] == "RESOLVES" for a in PGA_ARMS}
    h["H1_pga_resolves"] = {"holds": any(pga_res.values()), "by_delta": pga_res}
    h["H2_pga_vs_A1"] = {a: labels[a]["label"] in ("RESOLVES", "IMPROVES") for a in PGA_ARMS}
    h["H2_pga_vs_A1"]["holds"] = any(h["H2_pga_vs_A1"][a] for a in PGA_ARMS)
    h3 = {a: sum(_ok(r, q) and (r["towA"] - q["towA"]) > f["nf2"]
                 for r, q, f in zip(rows[a], rows["A0"], rf)) for a in PGA_ARMS}
    h["H3_pga_vs_A0"] = {"n_seeds": h3, "holds": {a: h3[a] >= 4 for a in PGA_ARMS}}
    n4 = change_count(rows["A2"], rows["A1"], rf)
    h["H4_A2_replicates"] = {"n_change": n4, "holds": n4 >= 4}
    n5 = change_count(rows["A3_5"], rows["A1"], rf)
    h["H5_A3_5_15"] = {"n_change_vs_A1": n5, "holds": n5 >= 4, "label": labels["A3_5"],
                       "n_change_vs_A3_10": change_count(rows["A3_5"], rows["A3_10"], rf)}
    desc = {}
    for nm in ("M0", "A3_10_mid", "A3_5_mid") + tuple(f"{p}_r{r}" for p in PGA_ARMS
                                                     for r in (0, 1, 5, 10)):
        if any(nm in cells[s] for s in seeds):
            desc[nm] = [row(s, f, nm) for s, f in zip(seeds, rf)]
    paired = {}
    for k, ref in (("A2", "A1"), ("A3_5", "A1"), ("A3_5", "A3_10"), ("PGA_P", "A1"),
                   ("PGA_C", "A1"), ("PGA_P", "A0"), ("PGA_C", "A0"), ("PGA_P", "A2"),
                   ("PGA_C", "A2")):
        paired[f"{k}-{ref}"] = {m: med([r[m] - q[m] for r, q in zip(rows[k], rows[ref])
                                        if _ok(r, q)])
                                for m in ("towA", "g", "r_val", "test")}
    return {"seeds": seeds, "refs": dict(zip(map(str, seeds), rf)),
            "rows": {a: dict(zip(map(str, seeds), rows[a])) for a in FINAL_ARMS},
            "aggregates": {a: {m: med([r[m] for r in rows[a] if _ok(r)])
                               for m in ("towA", "acc_u", "g", "r_val", "test", "U_val",
                                         "U_test")} for a in FINAL_ARMS},
            "labels": labels, "hypotheses": h, "paired": paired,
            "descriptive": {k: dict(zip(map(str, seeds), v)) for k, v in desc.items()}}


def d1_reclassification(cells_05):
    """D1: Stage 1 classes (single replica) vs two-replica classes at alpha 0.5."""
    out = {}
    for arm in ("M0", "A0", "A1", "A2", "A3_10"):
        changes = []
        for s in sorted(cells_05):
            rf = refs(cells_05[s])
            r = arm_seed(cells_05[s][arm], cells_05[s], rf)
            if r["class1"] != r["class2"]:
                changes.append({"seed": s, "stage1": r["class1"], "two_replica": r["class2"]})
        out[arm] = changes
    return out


def select_kappa(scores, failed=()):
    """kappa* per preregistration 1.4. scores: {kappa: [ToW-A per seed]}; failed: kappas with
    a numerical failure on any seed (ineligible). Highest median; ties within 0.005 of the
    maximum -> smallest kappa."""
    elig = {k: statistics.median(v) for k, v in scores.items() if k not in set(failed)}
    if not elig:
        raise AnalysisError("no eligible kappa")
    best = max(elig.values())
    tied = sorted(k for k, v in elig.items() if v >= best - TIE_MARGIN)
    return {"kappa_star": tied[0], "median_scores": {str(k): v for k, v in sorted(elig.items())},
            "max_score": best, "tie_set": tied, "ineligible": sorted(set(failed))}


def outcome(per_alpha, integrity_ok):
    """Stage 2 outcome per preregistration section 8 (alphas actually run)."""
    if not integrity_ok:
        return {"outcome": "STOP-INTEGRITY"}
    h1 = {a: r["hypotheses"]["H1_pga_resolves"]["holds"] for a, r in per_alpha.items()}
    any_remedy = {a: [k for k in REMEDIES if r["labels"][k]["label"] == "RESOLVES"]
                  for a, r in per_alpha.items()}
    if all(h1.values()):
        o = "RESOLVED-BY-PUBLISHED"
    elif any(h1.values()):
        o = "PARTLY-RESOLVED"
    elif not any(any_remedy.values()):
        o = "NOT-RESOLVED"
    else:
        # PGA fails at every alpha but another remedy RESOLVES somewhere: a case the
        # preregistered table does not name. Reported as such, never re-labelled.
        o = "UNCLASSIFIED-BY-PREREGISTRATION"
    return {"outcome": o, "H1_by_alpha": h1, "resolving_remedies_by_alpha": any_remedy,
            "failing_alphas": [a for a, v in h1.items() if not v]}


def collect(out_root):
    """{alpha: {seed: canonical evals}} and block summaries from completed block runs."""
    per_alpha, summaries = {}, {}
    for block in ("A", "B", "C"):
        ds = sorted(Path(out_root).glob(f"stage2_{block}_*"))
        if not ds:
            continue
        if len(ds) != 1:
            raise AnalysisError(f"Block {block}: {len(ds)} run directories")
        s = json.loads((ds[0] / "summary.json").read_text(encoding="utf-8"))
        summaries[block] = {"dir": ds[0].name, "completed": s.get("completed"),
                            "integrity_ok": s.get("integrity_ok"), "failures": s.get("failures")}
        if not (s.get("completed") and s.get("integrity_ok")):
            continue
        for f in sorted(ds[0].glob("a*_s*/evals.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            per_alpha.setdefault(str(d["alpha"]), {})[int(d["seed"])] = d["evals"]
    return per_alpha, summaries


def main(argv=None):
    from rc1 import store
    out_root = Path("outputs/n1")
    per_alpha, summaries = collect(out_root)
    if not summaries:
        raise SystemExit("no Stage 2 block run exists; nothing to analyse")
    integrity_ok = all(v["completed"] and v["integrity_ok"] for v in summaries.values())
    res = {a: analyze_alpha(c) for a, c in sorted(per_alpha.items())} if integrity_ok else {}
    out = {"blocks": summaries, "per_alpha": res,
           "D1_stage1_reclassification": d1_reclassification(per_alpha["0.5"])
           if integrity_ok and "0.5" in per_alpha else None,
           "outcome": outcome(res, integrity_ok), "analysed_utc": store.now_utc()}
    d = out_root / f"stage2_analysis_{store.now_utc().replace(':', '')}"
    store.write_json(d / "analysis.json", out)
    print(f"Stage 2 outcome: {out['outcome']['outcome']} -> {d / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
