"""Confirmatory analysis of MTC-CFU-KD (implements n2/N2_CONFIRM_PROTOCOL.md exactly).

  python -m n2.conf_analysis <out_dir> [--smoke]      (--smoke: run on SMOKE_* cells, for testing only)

Cell admission: DONE.json "complete": true, failures.json empty, every expected state evaluated with finite metrics,
one admitted run per seed (duplicates flagged). Outputs: conf_tables.md, conf_results.json, conf_rows.csv.
"""
import csv
import json
import sys
from collections import OrderedDict, defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

from n2.pilot_analysis import fails as s1_fails

ROOT = Path("outputs/n2c")
DELTA = 0.010
EXPECTED = ["M0", "A100", "B100", "C100", "KD_T1", "KD_T3", "KD_T21", "KD_TAS", "N1_T1", "N1_T3", "N1_T21",
            "KDk_T1", "KDk_T3", "CE_T1", "CE_T3", "NOA_T1", "NOA_T3", "RND_T1", "RND_T3", "RO_T1", "RO_T3", "RO_T20",
            "CFU_c01", "CFU_c12", "PGA_r0", "PGA_r20", "FedOSD", "FedMemPrune"]
CORE = ["KD_T3", "N1_T21", "RO_T3", "A100", "B100", "C100", "M0"]   # needed for the primary hypotheses
S2M = {"r_val": ("A100", "B100", "C100"), "test": ("A100", "B100", "C100"), "unseen": ("A100", "B100", "C100"),
       "u_val": ("A100", "B100", "C100"), "typA": ("B100", "C100")}
DSNAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist_full": "Fashion-MNIST", "emnist_full": "EMNIST"}
METRICS = ["u_train", "r_val", "test", "unseen", "u_val", "typA", "memA", "mia_auc"]


def load(smoke=False):
    pat = "SMOKE_c_*" if smoke else "c_*"
    cells, report = OrderedDict(), {"admitted": [], "excluded": [], "duplicates": []}
    for d in sorted(ROOT.glob(pat)):
        info = json.loads((d / "run.json").read_text("utf-8"))
        s = int(info["seed"])
        why = None
        done = d / "DONE.json"
        if not done.exists():
            why = "no DONE.json"
        else:
            dj = json.loads(done.read_text("utf-8"))
            fl = json.loads((d / "failures.json").read_text("utf-8")) if (d / "failures.json").exists() else {"?": 1}
            ev = json.loads((d / "evals.json").read_text("utf-8")) if (d / "evals.json").exists() else {}
            missing = [k for k in EXPECTED if k not in ev]
            nonfinite = [k for k in ev if not k.startswith("_") and any(
                isinstance(ev[k].get(m), (int, float)) and not np.isfinite(ev[k][m]) for m in METRICS)]
            if not dj.get("complete") or fl:
                why = f"incomplete: failures {list(fl)}"
            elif [k for k in CORE if k in missing]:
                why = f"missing core states {missing}"
            elif nonfinite:
                why = f"non-finite metrics in {nonfinite}"
            elif missing:
                why = f"missing states {missing}"
        if why:
            report["excluded"].append({"dir": d.name, "seed": s, "reason": why})
            continue
        if s in cells:
            report["duplicates"].append({"seed": s, "kept": cells[s]["dir"], "ignored": d.name})
            continue
        arms = json.loads((d / "arms.json").read_text("utf-8"))
        cells[s] = {"dir": d.name, "ds": info["dataset"], "alpha": float(info["alpha"]), "ev": ev, "arms": arms,
                    "cost": json.loads((d / "cost.json").read_text("utf-8"))}
        report["admitted"].append({"dir": d.name, "seed": s})
    return cells, report


def wilcoxon_less(d):
    d = np.asarray(d, float)
    if np.all(d == 0) or len(d) < 2:
        return 1.0
    return float(stats.wilcoxon(d, alternative="less", zero_method="wilcox").pvalue)


def wilcoxon_two(d):
    d = np.asarray(d, float)
    if np.all(d == 0) or len(d) < 2:
        return 1.0
    return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)


def mcnemar_greater(a_fail, b_fail):
    """Exact one-sided McNemar: H1 'A fails more often than B'. Returns p, b, c."""
    b = int(sum(1 for x, y in zip(a_fail, b_fail) if x and not y))
    c = int(sum(1 for x, y in zip(a_fail, b_fail) if y and not x))
    n = b + c
    p = 1.0 if n == 0 else float(sum(comb(n, i) for i in range(b, n + 1)) / 2 ** n)
    return p, b, c


def mcnemar_two(a_fail, b_fail):
    p1, b, c = mcnemar_greater(a_fail, b_fail)
    p2, _, _ = mcnemar_greater(b_fail, a_fail)
    return min(1.0, 2 * min(p1, p2)), b, c


def boot_median(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = np.median(rng.choice(d, (B, len(d))), axis=1)
    return m


def hodges_lehmann(d):
    d = np.asarray(d, float)
    w = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
    return float(np.median(w))


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(ps):
    keys = list(ps)
    order = sorted(keys, key=lambda k: ps[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def main(out, smoke=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cells, report = load(smoke)
    # per-dataset S2 tau from the confirmatory replicas (protocol §3), plus (dataset, alpha) sensitivity
    tau, tau_a = defaultdict(dict), defaultdict(dict)
    for keyf, T in ((lambda c: c["ds"], tau), (lambda c: (c["ds"], c["alpha"]), tau_a)):
        groups = defaultdict(list)
        for c in cells.values():
            groups[keyf(c)].append(c)
        for g, cl in groups.items():
            for m, refs in S2M.items():
                sd = [np.std([c["ev"][r][m] for r in refs], ddof=1) for c in cl]
                df = len(sd) * (len(refs) - 1)
                if df:
                    T[g][m] = float(stats.t.ppf(0.95, df) * np.sqrt(np.mean(np.square(sd))) * np.sqrt(1 + 1 / len(refs)))

    def row(c, nm, tt):
        e, A, M0 = c["ev"][nm], c["ev"]["A100"], c["ev"]["M0"]
        s2 = [m for m, refs in S2M.items() if e.get(m) is not None and m in tt
              and e[m] < np.mean([c["ev"][r][m] for r in refs]) - tt[m]]
        return {"g": e["u_train"] - A["u_train"], "absg": abs(e["u_train"] - A["u_train"]), "s1": s1_fails(e, A, M0),
                "s2": s2, "hard": [m for m in s2 if m in ("r_val", "test")], "dr_val": e["r_val"] - A["r_val"],
                "dtest": e["test"] - A["test"], "mia": e["mia_auc"], "mia_ref": abs(e["mia_auc"] - A["mia_auc"]),
                "mia_half": abs(e["mia_auc"] - 0.5), "typA": e.get("typA"), "memA": e.get("memA"),
                "unseen": e["unseen"] - A["unseen"], "u_val": e["u_val"] - A["u_val"]}
    R = {s: {nm: row(c, nm, tau[c["ds"]]) for nm in c["ev"] if not nm.startswith("_")} for s, c in cells.items()}
    Ra = {s: {nm: row(c, nm, tau_a[(c["ds"], c["alpha"])]) for nm in c["ev"] if not nm.startswith("_")}
          for s, c in cells.items()}
    seeds = sorted(R)
    res = OrderedDict(n_cells=len(seeds), report=report, tau=tau, tau_alpha={f"{k[0]}|{k[1]:g}": v for k, v in tau_a.items()})

    def paired(a, b, sel=None, field="absg"):
        ss = [s for s in seeds if (sel is None or sel(cells[s])) and a in R[s] and b in R[s]]
        d = [R[s][a][field] - R[s][b][field] for s in ss]
        return ss, np.asarray(d, float)

    def summarize(a, b, sel=None):
        ss, d = paired(a, b, sel)
        if len(d) == 0:
            return None
        bm = boot_median(d)
        va = [R[s][a]["absg"] for s in ss]; vb = [R[s][b]["absg"] for s in ss]
        return {"n": len(d), "median_diff": float(np.median(d)), "mean_diff": float(np.mean(d)),
                "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                "upper95_one_sided": float(np.percentile(bm, 95)), "hl": hodges_lehmann(d),
                "rank_biserial": rank_biserial(d), "win": int((d < 0).sum()), "loss": int((d > 0).sum()),
                "tie": int((d == 0).sum()), "median_a": float(np.median(va)), "median_b": float(np.median(vb)),
                "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
                "ratio_of_medians": float(np.median(va) / np.median(vb)) if np.median(vb) > 0 else None,
                "p_less": wilcoxon_less(d), "p_two": wilcoxon_two(d), "p_ni": wilcoxon_less(d - DELTA)}

    def s2fail(nm, ss):
        return [bool(R[s][nm]["s2"]) for s in ss]

    # ---------------- primary family (pooled) ----------------
    prim = OrderedDict()
    h1 = summarize("KD_T3", "N1_T21"); prim["H1"] = h1
    h2 = summarize("KD_T3", "RO_T3"); prim["H2"] = h2
    p4, b4, c4 = mcnemar_greater(s2fail("KD_T3", seeds), s2fail("N1_T21", seeds))
    hard_kd = sum(1 for s in seeds if R[s]["KD_T3"]["hard"]); hard_n1 = sum(1 for s in seeds if R[s]["N1_T21"]["hard"])
    prim["H4"] = {"p_harm": p4, "b_kd_only": b4, "c_n1_only": c4,
                  "cells_any_s2_kd": sum(s2fail("KD_T3", seeds)), "cells_any_s2_n1": sum(s2fail("N1_T21", seeds)),
                  "cells_hard_kd": hard_kd, "cells_hard_n1": hard_n1,
                  "median_dr_val_kd": float(np.median([R[s]["KD_T3"]["dr_val"] for s in seeds])) if seeds else None,
                  "median_dr_val_n1": float(np.median([R[s]["N1_T21"]["dr_val"] for s in seeds])) if seeds else None}
    if seeds:
        adj = holm({"H1": h1["p_ni"], "H2": h2["p_less"], "H4": p4})
        prim["holm"] = adj
        prim["H1"]["supported"] = bool(adj["H1"] < 0.05 and h1["upper95_one_sided"] < DELTA)
        prim["H2"]["supported"] = bool(adj["H2"] < 0.05)
        prim["H4"]["supported"] = bool(adj["H4"] >= 0.05 and hard_kd - hard_n1 <= 2)
        prim["overall"] = bool(prim["H1"]["supported"] and prim["H2"]["supported"] and prim["H4"]["supported"])
    res["primary"] = prim
    # ---------------- secondary family ----------------
    sec, sec_p = OrderedDict(), OrderedDict()
    for ds in sorted({c["ds"] for c in cells.values()}):
        sel = (lambda dd: (lambda c: c["ds"] == dd))(ds)
        x = summarize("KD_T3", "N1_T21", sel); sec[f"H1|{ds}"] = x; sec_p[f"H1|{ds}"] = x["p_ni"]
        x = summarize("KD_T3", "RO_T3", sel); sec[f"H2|{ds}"] = x; sec_p[f"H2|{ds}"] = x["p_less"]
    x = summarize("KD_T3", "CFU_c01"); sec["H3_NI"] = x; sec_p["H3_NI"] = x["p_ni"]; sec_p["H3_sup"] = x["p_two"]
    of_kd = sum(1 for s in seeds if R[s]["KD_T3"]["g"] < -0.03); of_n1 = sum(1 for s in seeds if R[s]["N1_T21"]["g"] < -0.03)
    sec["H5"] = {"overforget_kd": of_kd, "overforget_n1": of_n1, "supported": of_kd <= of_n1 + 2}
    for lab, arm in (("KD1R", "KD_T1"), ("KDAS", "KD_TAS")):
        x = summarize(arm, "N1_T21"); sec[f"{lab}_H1"] = x; sec_p[f"{lab}_H1"] = x["p_ni"]
        p, b, c = mcnemar_greater(s2fail(arm, seeds), s2fail("N1_T21", seeds))
        sec[f"{lab}_H4"] = {"p_harm": p, "b": b, "c": c, "cells_any_s2": sum(s2fail(arm, seeds)),
                            "cells_hard": sum(1 for s in seeds if R[s][arm]["hard"])}
        sec_p[f"{lab}_H4"] = p
    x = summarize("KD_T1", "RO_T1"); sec["KD1R_H2"] = x; sec_p["KD1R_H2"] = x["p_less"]
    for lab, other in (("anchor_KD_vs_CE", "CE_T3"), ("anchor_KD_vs_NOA", "NOA_T3"), ("select_KD_vs_RND", "RND_T3"),
                       ("estimator_KD_vs_KDk", "KDk_T3")):
        x = summarize("KD_T3", other); sec[lab] = x; sec_p[f"{lab}_g"] = x["p_two"]
        p, b, c = mcnemar_two(s2fail("KD_T3", seeds), s2fail(other, seeds))
        sec[f"{lab}_S2"] = {"p_two": p, "b_kd_only": b, "c_other_only": c}
        sec_p[f"{lab}_S2"] = p
    if seeds:
        sec["holm"] = holm(sec_p)
    sec["raw_p"] = sec_p
    res["secondary"] = sec
    # ---------------- descriptive: every arm vs N1@T21 and vs retraining, by dataset and alpha ----------------
    arms_all = [a for a in EXPECTED if a not in ("M0", "A100")]
    desc = OrderedDict()
    groups = [("all", None)] + [(ds, None) for ds in sorted({c["ds"] for c in cells.values()})] + \
        [(ds, a) for ds, a in sorted({(c["ds"], c["alpha"]) for c in cells.values()})]
    for ds, a in groups:
        sel = (lambda dd, aa: (lambda c: (dd == "all" or c["ds"] == dd) and (aa is None or c["alpha"] == aa)))(ds, a)
        ss = [s for s in seeds if sel(cells[s])]
        if not ss:
            continue
        g = OrderedDict()
        for arm in arms_all:
            v = [R[s][arm] for s in ss if arm in R[s]]
            if not v:
                continue
            x = summarize(arm, "N1_T21", sel) if arm != "N1_T21" else None
            g[arm] = {"n": len(v), "median_absg": float(np.median([r["absg"] for r in v])),
                      "mean_absg": float(np.mean([r["absg"] for r in v])),
                      "iqr_absg": [float(np.percentile([r["absg"] for r in v], 25)), float(np.percentile([r["absg"] for r in v], 75))],
                      "median_g": float(np.median([r["g"] for r in v])),
                      "median_dr_val": float(np.median([r["dr_val"] for r in v])),
                      "median_dtest": float(np.median([r["dtest"] for r in v])),
                      "cells_s2": sum(1 for r in v if r["s2"]), "s2_total": sum(len(r["s2"]) for r in v),
                      "cells_hard": sum(1 for r in v if r["hard"]), "s1_total": sum(len(r["s1"]) for r in v),
                      "overforget": sum(1 for r in v if r["g"] < -0.03),
                      "median_mia": float(np.median([r["mia"] for r in v])),
                      "median_mia_ref": float(np.median([r["mia_ref"] for r in v])),
                      "median_mia_half": float(np.median([r["mia_half"] for r in v])),
                      "vs_N1": x,
                      "cells_s2_alpha_tau": sum(1 for s in ss if arm in Ra[s] and Ra[s][arm]["s2"])}
        desc[f"{ds}|{a if a is None else f'{a:g}'}"] = {"n_cells": len(ss), "arms": g}
    res["descriptive"] = desc
    res["T_AS"] = {str(s): cells[s]["arms"].get("KD", {}).get("T_AS") for s in seeds}
    res["k"] = {str(s): {a: [lg.get("k_hat") for lg in cells[s]["arms"].get(a, {}).get("rounds_log", [])]
                         for a in ("KD", "N1", "KDk")} for s in seeds}
    (out / "conf_results.json").write_text(json.dumps(res, indent=1, default=float), "utf-8")
    with open(out / "conf_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "dataset", "alpha", "arm", "g", "absg", "dr_val", "dtest", "unseen_vs_A", "u_val_vs_A",
                    "s1", "s2", "s2_alpha_tau", "mia_auc", "mia_dist_A100", "typA", "memA"])
        for s in seeds:
            for arm, r in R[s].items():
                w.writerow([s, cells[s]["ds"], cells[s]["alpha"], arm, r["g"], r["absg"], r["dr_val"], r["dtest"],
                            r["unseen"], r["u_val"], ";".join(r["s1"]), ";".join(r["s2"]), ";".join(Ra[s][arm]["s2"]),
                            r["mia"], r["mia_ref"], r["typA"], r["memA"]])
    # ---------------- markdown ----------------
    L = [f"# Confirmatory analysis of MTC-CFU-KD ({'SMOKE TEST — NOT EVIDENCE' if smoke else 'n2/N2_CONFIRM_PROTOCOL.md'})", "",
         f"Admitted cells: {len(seeds)}; excluded: {len(report['excluded'])}; duplicate runs ignored: {len(report['duplicates'])}.", ""]
    for e in report["excluded"]:
        L.append(f"- excluded {e['dir']}: {e['reason']}")
    if seeds:
        h1, h2, h4 = prim["H1"], prim["H2"], prim["H4"]
        L += ["", "## Primary family (pooled; Holm over H1, H2, H4)", "",
              "| Hypothesis | n | median paired Δ\\|g\\| | 95% CI | one-sided 95% upper | W/L/T | raw p | Holm p | supported |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| H1 KD-3R non-inferior to N1@T21 (δ = {DELTA}) | {h1['n']} | {h1['median_diff']:+.4f} | [{h1['ci95'][0]:+.4f}, {h1['ci95'][1]:+.4f}] | {h1['upper95_one_sided']:+.4f} | {h1['win']}/{h1['loss']}/{h1['tie']} | {h1['p_ni']:.2e} | {prim['holm']['H1']:.2e} | **{'yes' if h1['supported'] else 'no'}** |",
              f"| H2 KD-3R closer than RO@T3 | {h2['n']} | {h2['median_diff']:+.4f} | [{h2['ci95'][0]:+.4f}, {h2['ci95'][1]:+.4f}] | – | {h2['win']}/{h2['loss']}/{h2['tie']} | {h2['p_less']:.2e} | {prim['holm']['H2']:.2e} | **{'yes' if h2['supported'] else 'no'}** |",
              f"| H4 no excess utility loss (S2) | {len(seeds)} | cells with any S2 failure: KD-3R {h4['cells_any_s2_kd']}, N1 {h4['cells_any_s2_n1']}; hard: {h4['cells_hard_kd']} vs {h4['cells_hard_n1']} | McNemar b/c = {h4['b_kd_only']}/{h4['c_n1_only']} | – | – | {h4['p_harm']:.3f} | {prim['holm']['H4']:.3f} | **{'yes' if h4['supported'] else 'no'}** |",
              "", f"**Overall primary success (H1 ∧ H2 ∧ H4): {'YES' if prim['overall'] else 'NO'}**", "",
              f"Ratio of medians (KD-3R / N1@T21) = {h1['ratio_of_medians']:.3f}; median of paired differences = {h1['median_diff']:+.4f} "
              f"(these are different quantities); mean paired difference {h1['mean_diff']:+.4f}; Hodges–Lehmann {h1['hl']:+.4f}; "
              f"rank-biserial {h1['rank_biserial']:+.3f}.", "",
              "## Secondary family (Holm within family)", "", "| Test | n | median Δ | 95% CI | W/L/T | raw p | Holm p |", "|---|---|---|---|---|---|---|"]
        for k, v in sec.items():
            if isinstance(v, dict) and "median_diff" in v:
                pk = k if k in sec_p else f"{k}_g"
                pr = sec_p.get(pk, sec_p.get(k))
                L.append(f"| {k} | {v['n']} | {v['median_diff']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                         f"{v['win']}/{v['loss']}/{v['tie']} | {pr:.3g} | {sec['holm'].get(pk, float('nan')):.3g} |")
        for k in ("KD1R_H4", "KDAS_H4") + tuple(f"{x}_S2" for x in ("anchor_KD_vs_CE", "anchor_KD_vs_NOA", "select_KD_vs_RND", "estimator_KD_vs_KDk")):
            v = sec[k]
            pv = v.get("p_harm", v.get("p_two"))
            L.append(f"| {k} | {len(seeds)} | {json.dumps({kk: vv for kk, vv in v.items() if kk not in ('p_harm', 'p_two')})} | – | – | {pv:.3g} | {sec['holm'].get(k, float('nan')):.3g} |")
        L.append(f"| H5 over-forgetting cells | {len(seeds)} | KD-3R {sec['H5']['overforget_kd']}, N1 {sec['H5']['overforget_n1']} | – | – | – | supported: {sec['H5']['supported']} |")
        L += ["", "## Descriptive: every arm (median |g|, utility, safeguards, MIA) by dataset and α", ""]
        for gk, gv in desc.items():
            L += [f"### {gk} ({gv['n_cells']} cells)", "",
                  "| arm | median \\|g\\| [IQR] | mean \\|g\\| | median g | Δ vs N1@T21 (W/L) | med Δr_val | med Δtest | cells S2 (α-τ) | cells hard | S1 total | over-forget | MIA AUC | \\|AUC−AUC_A\\| | \\|AUC−0.5\\| |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for arm, x in gv["arms"].items():
                vs = x["vs_N1"]
                L.append(f"| {arm} | {x['median_absg']:.4f} [{x['iqr_absg'][0]:.3f}, {x['iqr_absg'][1]:.3f}] | {x['mean_absg']:.4f} | "
                         f"{x['median_g']:+.4f} | {(f'{vs['median_diff']:+.4f} ({vs['win']}/{vs['loss']})' if vs else '–')} | "
                         f"{x['median_dr_val']:+.4f} | {x['median_dtest']:+.4f} | {x['cells_s2']} ({x['cells_s2_alpha_tau']}) | "
                         f"{x['cells_hard']} | {x['s1_total']} | {x['overforget']} | {x['median_mia']:.4f} | {x['median_mia_ref']:.4f} | {x['median_mia_half']:.4f} |")
            L.append("")
        L += ["## S2 tolerances τ (pooled per dataset; confirmatory replicas)", "", "| dataset | " + " | ".join(S2M) + " |",
              "|---|" + "---|" * len(S2M)]
        for ds, t in tau.items():
            L.append(f"| {ds} | " + " | ".join(f"{t.get(m, float('nan')):.4f}" for m in S2M) + " |")
    (out / "conf_tables.md").write_text("\n".join(L) + "\n", "utf-8")
    print("written", out, "cells", len(seeds))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
