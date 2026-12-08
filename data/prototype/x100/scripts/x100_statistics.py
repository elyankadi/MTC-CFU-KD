"""X100 statistics exactly as frozen in n1/X100_SPEC.md §5 (SHA-256 fb2e8a49...). CPU only; reads ../data produced by
x100_validate.py (and x100_skw.json from x100_skw.py if present). Writes ../data/x100_statistics.csv,
../data/x100_descriptive.csv, ../data/x100_pairwise.csv, ../data/x100_trajectory_medians.csv and ../docs/x100_statistical_analysis.md.
    python x100_statistics.py
"""
import csv, itertools, json, math
from pathlib import Path
import numpy as np
from scipy import stats

import os
HERE = Path(__file__).resolve().parents[1]; DATA, DOCS = HERE / "data", HERE / "docs"
if os.environ.get("X100_TEST_DIR"):            # synthetic-fixture test mode (never used for reported results)
    DATA = DOCS = Path(os.environ["X100_TEST_DIR"])
DOCS.mkdir(exist_ok=True)
L = list(csv.DictReader(open(DATA / "all_cells_long.csv", encoding="utf-8")))
EST = list(csv.DictReader(open(DATA / "all_estimators.csv", encoding="utf-8")))
TRJ = list(csv.DictReader(open(DATA / "x100_trajectories.csv", encoding="utf-8")))
PRED = {int(r["seed"]): r for r in csv.DictReader(open(DATA / "e1_predictions.csv", encoding="utf-8"))}
SKW = json.load(open(DATA / "x100_skw.json")) if (DATA / "x100_skw.json").exists() else {}
TIE = 1e-9
METH = ["MTC-CFU", "CFU", "RO", "PGA", "FedOSD", "FedMemPrune"]
f = lambda v: float(v) if v not in (None, "", "None") else float("nan")
b = lambda v: str(v) == "True"


def stratum(r):
    return f"{r['dataset']} a{float(r['alpha']):g}"


STRATA = ["CIFAR-10 a0.5", "CIFAR-10 a1", "CIFAR-10 a0.1", "CIFAR-100 a0.5", "CIFAR-100 a1", "CIFAR-100 a0.1"]


def cells(strat, method, group=None):
    return {int(r["seed"]): r for r in L if stratum(r) == strat and r["method"] == method and (group is None or r["group"] == group)}


def paired(strat, m1="MTC-CFU", m2="CFU", key="abs_g", group=None):
    a, c = cells(strat, m1, group), cells(strat, m2, group)
    seeds = sorted(set(a) & set(c))
    return seeds, np.array([f(a[s][key]) - f(c[s][key]) for s in seeds]), np.array([f(a[s][key]) for s in seeds]), np.array([f(c[s][key]) for s in seeds])


def boot_mean(d, B=10000):
    if len(d) < 2: return (float("nan"),) * 2
    rng = np.random.default_rng(0); idx = rng.integers(0, len(d), (B, len(d)))
    return tuple(np.percentile(d[idx].mean(1), [2.5, 97.5]))


def t_ci(d):
    if len(d) < 2: return (float("nan"),) * 2
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)); return (d.mean() - h, d.mean() + h)


def cp(k, n):
    if n == 0: return (float("nan"),) * 2
    ci = stats.binomtest(k, n).proportion_ci(method="exact"); return (ci.low, ci.high)


def sign_block(d, x, y, label, h0, h1, unit, status):
    nt = d[np.abs(d) >= TIE]; wins = int((nt < 0).sum()); ties = int((np.abs(d) < TIE).sum())
    p = stats.binomtest(wins, len(nt), 0.5, alternative="greater").pvalue if len(nt) else float("nan")
    p_cons = stats.binomtest(wins, len(d), 0.5, alternative="greater").pvalue if len(d) else float("nan")
    wil = stats.wilcoxon(d, alternative="less").pvalue if len(nt) >= 1 and np.any(d != 0) else float("nan")
    bm, tc = boot_mean(d), t_ci(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = 1 - x / y
    return {"analysis": label, "H0": h0, "H1": h1, "unit": unit, "n": len(d), "n_non_tied": len(nt), "test": "exact one-sided sign test (binomtest, greater)",
            "statistic": f"wins {wins} of {len(nt)} non-tied (ties {ties}); W/L/T {wins}/{int((nt > 0).sum())}/{ties}", "p_value": p,
            "p_conservative_ties_as_losses": p_cons, "p_wilcoxon_sensitivity": wil, "mean_paired_diff": d.mean() if len(d) else float("nan"),
            "ci95_mean_bootstrap": [round(float(v), 4) for v in bm], "ci95_mean_t": [round(float(v), 4) for v in tc],
            "median_paired_diff": float(np.median(d)) if len(d) else float("nan"),
            "marginal_median_reduction": 1 - np.median(x) / np.median(y) if len(d) else float("nan"),
            "median_paired_relative_reduction": float(np.median(rel)) if len(d) else float("nan"), "status": status}


rows = []
# ------------------------------------------------------------------ primary family X-H1 (alpha 1.0), X-H2 (alpha 0.1), Holm
prim = {}
for hid, strat in (("X-H1", "CIFAR-100 a1"), ("X-H2", "CIFAR-100 a0.1")):
    seeds, d, x, y = paired(strat, group="X100")
    r = sign_block(d, x, y, f"{hid}: MTC-CFU vs CFU, {strat} (seeds {min(seeds) if seeds else '-'}-{max(seeds) if seeds else '-'})",
                   "P(|g|_MTC < |g|_CFU) <= 0.5", "P(|g|_MTC < |g|_CFU) > 0.5", "abs(g) at recovery round 20 (accuracy fraction)",
                   "PRIMARY confirmatory (Holm family of 2)")
    prim[hid] = r; rows.append(r)
ps = sorted(prim.items(), key=lambda kv: kv[1]["p_value"])
(h_a, ra), (h_b, rb) = ps
pa, pb = min(1.0, 2 * ra["p_value"]), max(min(1.0, 2 * ra["p_value"]), rb["p_value"])
ra["p_holm"], rb["p_holm"] = pa, pb
rej_a = ra["p_value"] <= 0.025; rej_b = rej_a and rb["p_value"] <= 0.05
ra["decision"] = "REJECT H0" if rej_a else "do not reject"; rb["decision"] = "REJECT H0" if rej_b else "do not reject"

# ------------------------------------------------------------------ X-H3 prospective method x heterogeneity contrast (exact permutation MWU)
_, d01, _, _ = paired("CIFAR-100 a0.1", group="X100"); _, d10, _, _ = paired("CIFAR-100 a1", group="X100")
if len(d01) and len(d10):
    pooled = np.concatenate([d01, d10]); n1 = len(d01); rk = stats.rankdata(pooled)
    U_obs = rk[:n1].sum() - n1 * (n1 + 1) / 2
    cnt = tot = 0
    for comb in itertools.combinations(range(len(pooled)), n1):
        U = rk[list(comb)].sum() - n1 * (n1 + 1) / 2; tot += 1; cnt += U >= U_obs - 1e-12
    p3 = cnt / tot
    hl = float(np.median(np.subtract.outer(d01, d10)))
    rng = np.random.default_rng(0); bs = []
    for _ in range(10000):
        a_ = d01[rng.integers(0, len(d01), len(d01))]; c_ = d10[rng.integers(0, len(d10), len(d10))]; bs.append(np.median(np.subtract.outer(a_, c_)))
    rows.append({"analysis": "X-H3: d(alpha 0.1) vs d(alpha 1.0), CIFAR-100 X100 cells (prospective method-by-heterogeneity contrast)",
                 "H0": "distributions of d equal", "H1": "d(alpha 0.1) stochastically larger (smaller MTC-CFU advantage under severe skew)",
                 "unit": "d = |g|_MTC - |g|_CFU per cell", "n": f"{len(d01)} vs {len(d10)}", "test": f"exact permutation Mann-Whitney U ({tot} relabellings)",
                 "statistic": f"U = {U_obs:.1f}", "p_value": p3, "effect_hodges_lehmann_shift": hl,
                 "ci95_HL_bootstrap": [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])], "decision": "REJECT H0" if p3 <= 0.05 else "do not reject",
                 "status": "SECONDARY confirmatory (alpha 0.05, outside the primary family)"})

# ------------------------------------------------------------------ X-H4 estimator (pooled X100 cells)
XE = [r for r in EST if r.get("group") == "X100"]


def est_block(E, label, status):
    ak = np.array([f(r["abs_err_khat"]) for r in E]); ad = np.array([f(r["abs_err_kDC"]) for r in E]); dd = ad - ak
    nt = dd[np.abs(dd) >= TIE]; wins = int((nt < 0).sum())
    p = stats.binomtest(wins, len(nt), 0.5, alternative="greater").pvalue if len(nt) else float("nan")
    el = [r for r in E if b(r["eligible_T_ge_50"])]
    rk_ = np.array([f(r["rel_err_khat"]) for r in el]); rd_ = np.array([f(r["rel_err_kDC"]) for r in el])
    red = 1 - np.median(rd_) / np.median(rk_) if len(el) else float("nan")
    ek = np.array([f(r["err_khat"]) for r in E]); ed = np.array([f(r["err_kDC"]) for r in E])
    return {"analysis": label, "H0": "P(|k_DC - T_bar| < |k_hat - T_bar|) <= 0.5", "H1": "> 0.5", "unit": "absolute error (examples)", "n": len(E),
            "n_non_tied": len(nt), "test": "exact one-sided sign test", "statistic": f"k_DC better in {wins} of {len(nt)}", "p_value": p,
            "mean_paired_diff": dd.mean() if len(dd) else float("nan"), "ci95_mean_bootstrap": [round(float(v), 1) for v in boot_mean(dd)],
            "ci95_mean_t": [round(float(v), 1) for v in t_ci(dd)], "MAE_khat": ak.mean() if len(ak) else float("nan"), "MAE_kDC": ad.mean() if len(ad) else float("nan"),
            "n_eligible_T_ge_50": len(el), "median_rel_err_khat": float(np.median(rk_)) if len(el) else float("nan"),
            "median_rel_err_kDC": float(np.median(rd_)) if len(el) else float("nan"), "marginal_median_rel_reduction": red,
            "X-H4b_met (>= 0.25)": bool(red >= 0.25) if not math.isnan(red) else None,
            "khat_underestimates": int((ek < 0).sum()), "kDC_underestimates": int((ed < 0).sum()),
            "n_T_bar_le_50": sum(not b(r["eligible_T_ge_50"]) for r in E), "n_T_bar_le_0": sum(f(r["T_bar"]) <= 0 for r in E),
            "decision": ("REJECT H0" if p <= 0.05 else "do not reject") if status.startswith("SECONDARY") else "", "status": status}


if XE:
    rows.append(est_block(XE, "X-H4: k_DC vs k_hat absolute error, pooled X100 cells", "SECONDARY confirmatory (alpha 0.05); k_DC is not part of MTC-CFU"))
    for a in ("0.1", "1.0"):
        rows.append(est_block([r for r in XE if f(r["alpha"]) == float(a)], f"X-H4 by alpha {a} (descriptive)", "descriptive"))
for lab, grp in (("V3 CIFAR-100 alpha 0.5 (retrospective, inspected)", "V3"), ("V2 CIFAR-10 seeds 441-454 (retrospective, validated)", ("V1+V2", "V2-only"))):
    E_ = [r for r in EST if (r.get("group") in grp if isinstance(grp, tuple) else r.get("group") == grp)]
    if E_: rows.append(est_block(E_, f"Estimator, {lab}", "retrospective / descriptive"))

# ------------------------------------------------------------------ E1 applicability (prospective), E5 retrospective strata
x_cells = cells("CIFAR-100 a0.1", "MTC-CFU", "X100") | cells("CIFAR-100 a1", "MTC-CFU", "X100")
outcome = {}
for strat in ("CIFAR-100 a0.1", "CIFAR-100 a1"):
    seeds, d, _, _ = paired(strat, group="X100"); outcome.update({s: dv for s, dv in zip(seeds, d)})
if outcome:
    pr = [(PRED[s]["prediction_MTC_beats_CFU"] == "True", outcome[s] < -TIE, f(PRED[s]["k_hat_over_n"]), outcome[s]) for s in outcome if s in PRED]
    acc_rule = np.mean([p == o for p, o, _, _ in pr]); acc_always = np.mean([o for _, o, _, _ in pr])
    below = sum(not p for p, _, _, _ in pr)
    rho = stats.spearmanr([q[2] for q in pr], [q[3] for q in pr]) if len(pr) > 2 else None
    rows.append({"analysis": "E1: applicability rule k_hat/n_u >= 0.05 (predictions written before outcomes)", "n": len(pr),
                 "statistic": f"rule accuracy {acc_rule:.3f}; always-MTC accuracy {acc_always:.3f}; cells below 0.05: {below}",
                 "spearman_rho_khat_over_n_vs_d": rho.statistic if rho else None, "p_value": rho.pvalue if rho else None,
                 "decision": "rule uninformative on these data (no cell below 0.05)" if below == 0 else "",
                 "status": "EXPLORATORY (prospective test of a post-hoc rule)"})

with open(DATA / "x100_statistics.csv", "w", newline="", encoding="utf-8") as fh:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ descriptive per stratum x method
desc = []
for strat in STRATA:
    for m in METH + ["B100", "C100"]:
        cs = list(cells(strat, m).values())
        if not cs: continue
        n = len(cs); safe = sum(b(r.get("all_safeguards")) for r in cs) if m in METH else None
        row = {"stratum": strat, "tier": cs[0]["tier"], "method": m, "n": n, "median_abs_g": np.median([f(r["abs_g"]) for r in cs]),
               "median_g": np.median([f(r["g"]) for r in cs]), "mean_abs_g": np.mean([f(r["abs_g"]) for r in cs]),
               "median_acc_D_u": np.median([f(r["acc_D_u"]) for r in cs]), "median_mem": np.nanmedian([f(r.get("mem")) for r in cs])}
        for sk in ("rval", "test", "unseen", "heldout", "typ"):
            row[f"pass_{sk}"] = sum(b(r.get(f"pass_{sk}")) for r in cs); row[f"median_d_{sk}"] = np.median([f(r.get(f"d_{sk}")) for r in cs])
        if m in METH:
            lo, hi = cp(safe, n)
            row.update(over_forget=sum(b(r["over_forget"]) for r in cs), all_safe=safe, all_safe_cp95=[round(float(lo), 3), round(float(hi), 3)],
                       violations=sum(int(float(r["n_violations"])) for r in cs), median_severity=np.median([f(r["severity"]) for r in cs]),
                       max_severity=max(f(r["severity"]) for r in cs), median_mia=np.nanmedian([f(r.get("mia_auc")) for r in cs]),
                       median_gpu_s=np.nanmedian([f(r.get("gpu_s")) for r in cs]), comm_mb=np.median([f(r["comm_mb"]) for r in cs]),
                       leaver_rounds=cs[0].get("leaver_rounds"), recovery_rounds=cs[0].get("recovery_rounds"),
                       median_cost_vs_retraining=np.nanmedian([f(r.get("cost_vs_retraining")) for r in cs]))
        desc.append(row)
with open(DATA / "x100_descriptive.csv", "w", newline="", encoding="utf-8") as fh:
    keys = []
    for r in desc:
        for k in r:
            if k not in keys: keys.append(k)
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(desc)

# pairwise W/L/T of MTC-CFU vs every method, per stratum (descriptive), and GPU ratio vs CFU
pw = []
for strat in STRATA:
    for m in METH[1:]:
        seeds, d, x, y = paired(strat, "MTC-CFU", m)
        if not len(d): continue
        sc, dsev, _, _ = paired(strat, "MTC-CFU", m, key="severity")
        pw.append({"stratum": strat, "comparator": m, "n": len(d), "W": int((d < -TIE).sum()), "L": int((d > TIE).sum()), "T": int((np.abs(d) < TIE).sum()),
                   "median_d_abs_g": float(np.median(d)), "mean_d_abs_g": float(d.mean()), "median_d_severity": float(np.median(dsev))})
    seeds, rg, _, _ = paired(strat, "MTC-CFU", "CFU", key="gpu_s")
    _, gm, gc = paired(strat, "MTC-CFU", "CFU", key="gpu_s")[1:]
    if len(seeds):
        ratio = gm / gc
        pw.append({"stratum": strat, "comparator": "CFU (GPU-s ratio MTC/CFU)", "n": len(seeds), "W": int((ratio < 1).sum()), "L": int((ratio >= 1).sum()), "T": 0,
                   "median_d_abs_g": float(np.median(ratio)), "mean_d_abs_g": float(ratio.mean()), "median_d_severity": float(ratio.min())})
with open(DATA / "x100_pairwise.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pw[0])); w.writeheader(); w.writerows(pw)

# trajectories (E3)
tm = []
for grp, strat in (("X100", "CIFAR-100 a0.1"), ("X100", "CIFAR-100 a1"), ("V3", "CIFAR-100 a0.5")):
    for m in ("MTC-CFU", "PGA"):
        for t in (0, 1, 2, 5, 10, 20):
            rr = [r for r in TRJ if r["group"] == grp and stratum(r) == strat and r["method"] == m and int(r["round"]) == t]
            if rr:
                tm.append({"stratum": strat, "method": m, "round": t, "n": len(rr), **{f"median_{k}": float(np.median([f(r[k]) for r in rr]))
                                                                                     for k in ("g", "mem", "typ_minus_M0", "rval_minus_A100", "heldout_minus_M0")}})
if tm:
    with open(DATA / "x100_trajectory_medians.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tm[0])); w.writeheader(); w.writerows(tm)

# E2 S/K/W, E5 retrospective cross-dataset strata (exploratory)
skw = []
for s, res in SKW.items():
    nK, nW, n = res["n_K"], res["n_W"], res["n_u"]; A = res["A100"]
    phiK = nK / n * (1 - A["K"]) - nW / n * (A["W"] or 0)
    skw.append({"seed": int(s), "alpha": 0.1 if int(s) <= 720 else 1.0, "n_S": res["n_S"], "n_K": nK, "n_W": nW, "phi_K": phiK,
                **{f"{m}_{p}": res[k]["contrib"][p] for m, k in (("MTC", "MTC_r20"), ("CFU", "CFU"), ("RO", "RO")) if k in res for p in "SKW"},
                "acc_D_recomputed_MTC_r20": res["MTC_r20"]["D"], "acc_D_recomputed_CFU": res["CFU"]["D"]})
if skw:
    with open(DATA / "x100_skw.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(skw[0])); w.writeheader(); w.writerows(skw)
kw = []
ds_ = {s: paired(s)[1] for s in STRATA if len(paired(s)[1])}
if len(ds_) >= 3:
    kw.append(("Kruskal-Wallis of d across all strata (EXPLORATORY; mixes retrospective and prospective cells)", stats.kruskal(*ds_.values())))
    c100 = [ds_[s] for s in STRATA if s.startswith("CIFAR-100") and s in ds_]
    if len(c100) >= 2: kw.append(("Kruskal-Wallis of d across alpha within CIFAR-100 (EXPLORATORY; alpha 0.5 cells retrospective)", stats.kruskal(*c100)))

# ------------------------------------------------------------------ markdown
fm = lambda v, k=4: ("—" if v is None or (isinstance(v, float) and math.isnan(v)) else (f"{v:.{k}g}" if isinstance(v, float) else str(v)))
md = ["# X100 statistical analysis (generated by scripts/x100_statistics.py; frozen rules of n1/X100_SPEC.md §5)", "",
      "**Unit:** one cell (CIFAR-100, α, seed) with its own M0. Methods are paired within a cell.",
      "**Ties:** |d| < 1e-9; excluded from the sign test, and also reported counted as losses.", "",
      "## Confirmatory and secondary tests", "", "| Analysis | n | Statistic | p | Holm p | Decision | Effect (mean d, bootstrap 95% CI) | Status |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['analysis']} | {r.get('n')} | {r.get('statistic')} | {fm(r.get('p_value'))} | {fm(r.get('p_holm'))} | {r.get('decision', '')} | "
              f"{fm(r.get('mean_paired_diff', r.get('effect_hodges_lehmann_shift')))} {r.get('ci95_mean_bootstrap', r.get('ci95_HL_bootstrap', ''))} | {r['status']} |")
md += ["", "## Effect sizes for the primary tests (reported separately; not interchangeable)", "",
       "| Test | Marginal-median reduction | Median paired relative reduction | Median d | Paired-t CI | Wilcoxon p (sensitivity) | p with ties as losses |", "|---|---|---|---|---|---|---|"]
for hid, r in prim.items():
    md.append(f"| {hid} | {fm(r['marginal_median_reduction'], 3)} | {fm(r['median_paired_relative_reduction'], 3)} | {fm(r['median_paired_diff'])} | {r['ci95_mean_t']} | "
              f"{fm(r['p_wilcoxon_sensitivity'])} | {fm(r['p_conservative_ties_as_losses'])} |")
md += ["", "## Exploratory analyses (EXPLORATORY)", ""] + [f"- {lab}: H = {res.statistic:.3f}, p = {res.pvalue:.4g}" for lab, res in kw]
md += ["", "Descriptive tables: x100_descriptive.csv, x100_pairwise.csv, x100_trajectory_medians.csv, x100_skw.csv."]
(DOCS / "x100_statistical_analysis.md").write_text("\n".join(md), encoding="utf-8")
import sys
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md[:20]))
