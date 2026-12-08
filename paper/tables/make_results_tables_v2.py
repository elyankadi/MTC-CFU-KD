# -*- coding: utf-8 -*-
"""Extract every number used in Sections 6 and 7 (v2) from the frozen result files; no hand-typed values.

  python make_results_tables_v2.py <results_dir> <cells_root> <timing_root> <partition_lock.json> <out_dir>

<results_dir>   folder 39/03_results: conf_results.json, conf_rows.csv (n2/conf_analysis.py output, 44 admitted cells)
<cells_root>    outputs/n2c: per-configuration run directories (evals.json) named in conf_results.json["report"]
<timing_root>   outputs/n2: the four exclusive-GPU timing runs of 6 Dec 2026 (timing_*_2026-12-06T*)
<partition_lock.json>  n2/partition_lock.json at commit ba87ed3 (confirmatory partitions, locked after the freeze)
Writes results_numbers_v2.json, supplementary_statistical_tests.csv, s2_failure_details.csv, timing_detail.csv.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

RES, CELLS, TIM, PLOCK, OUT = (Path(a) for a in sys.argv[1:6])
OUT.mkdir(parents=True, exist_ok=True)
J = json.loads((RES / "conf_results.json").read_text("utf-8"))
rows = list(csv.DictReader(open(RES / "conf_rows.csv", encoding="utf-8")))
R = {}
for r in rows:
    R.setdefault(int(r["seed"]), {})[r["arm"]] = r
SEEDS = sorted(R)
assert len(SEEDS) == 44
DS = ["cifar10", "cifar100", "fmnist_full", "emnist_full"]
N = {"n_configs": 44}
a = lambda s, arm, k="absg": float(R[s][arm][k])  # noqa: E731

# ---------------- design (partition lock)
lock = json.loads(PLOCK.read_text("utf-8"))["manifests"]
design = [{"seed": s, **{k: lock[str(s)][k] for k in ("dataset", "alpha", "leaver", "n_u", "p_u")}} for s in SEEDS]
N["design"] = design
N["p_u_overall"] = {"min": min(d["p_u"] for d in design), "max": max(d["p_u"] for d in design),
                    "median": float(np.median([d["p_u"] for d in design]))}

# ---------------- frozen statistics (copied)
N["primary"], N["secondary"], N["tau"] = J["primary"], J["secondary"], J["tau"]
N["desc"] = {g: {arm: {k: v[k] for k in ("median_absg", "iqr_absg", "mean_absg", "median_g", "median_dr_val",
                                          "median_dtest", "cells_s2", "cells_hard", "s1_total", "overforget",
                                          "median_mia", "median_mia_ref", "median_mia_half", "cells_s2_alpha_tau")
                       if k in v} for arm, v in J["descriptive"][g]["arms"].items()} for g in J["descriptive"]}

# ---------------- wins / losses / ties versus N1 (recomputed from per-configuration rows)
WLT = {}
for arm in R[SEEDS[0]]:
    if arm in ("N1_T21",):
        continue
    d = [a(s, arm) - a(s, "N1_T21") for s in SEEDS]
    WLT[arm] = {"win": sum(x < 0 for x in d), "loss": sum(x > 0 for x in d), "tie": sum(x == 0 for x in d)}
N["wlt_vs_N1"] = WLT
for k, arm in (("H1", "N1_T21"), ("H2", "RO_T3")):
    d = [a(s, "KD_T3") - a(s, arm) for s in SEEDS]
    assert (sum(x < 0 for x in d), sum(x > 0 for x in d)) == (J["primary"][k]["win"], J["primary"][k]["loss"])
N["pooled_median_reduction_vs_N1"] = 1 - J["primary"]["H1"]["median_a"] / J["primary"]["H1"]["median_b"]
N["median_config_pct_reduction_vs_N1"] = float(np.median(
    [(a(s, "N1_T21") - a(s, "KD_T3")) / a(s, "N1_T21") for s in SEEDS if a(s, "N1_T21") > 0]))

# ---------------- paired differences by alpha (descriptive)
pa = {}
for d_ in DS:
    for al in sorted({float(R[s]["KD_T3"]["alpha"]) for s in SEEDS if R[s]["KD_T3"]["dataset"] == d_}):
        ss = [s for s in SEEDS if R[s]["KD_T3"]["dataset"] == d_ and float(R[s]["KD_T3"]["alpha"]) == al]
        dn = [a(s, "KD_T3") - a(s, "N1_T21") for s in ss]
        dr = [a(s, "KD_T3") - a(s, "RO_T3") for s in ss]
        pa[f"{d_}|{al:g}"] = {"n": len(ss), "median_vs_N1": float(np.median(dn)), "wins_vs_N1": sum(x < 0 for x in dn),
                              "median_vs_RO3": float(np.median(dr)), "wins_vs_RO3": sum(x < 0 for x in dr),
                              "seeds_unfavourable_vs_N1": [s for s, x in zip(ss, dn) if x > 0]}
N["paired_by_alpha"] = pa

# ---------------- S2 failure details (value, replicate mean, tolerance, shortfall) from per-configuration evals
S2REF = {"r_val": ("A100", "B100", "C100"), "test": ("A100", "B100", "C100"), "unseen": ("A100", "B100", "C100"),
         "u_val": ("A100", "B100", "C100"), "typA": ("B100", "C100")}
dirs = {a_["seed"]: a_["dir"] for a_ in J["report"]["admitted"]}
det = []
for arm in ("KD_T3", "N1_T21"):
    for s in SEEDS:
        fails = [m for m in R[s][arm]["s2"].split(";") if m]
        if not fails:
            continue
        ev = json.loads((CELLS / dirs[s] / "evals.json").read_text("utf-8"))
        ds_ = R[s][arm]["dataset"]
        for m in fails:
            ref = float(np.mean([ev[x][m] for x in S2REF[m]]))
            tau = J["tau"][ds_][m]
            v = ev[arm][m]
            assert v < ref - tau, (s, arm, m)
            det.append({"arm": arm, "seed": s, "dataset": ds_, "alpha": float(R[s][arm]["alpha"]), "metric": m,
                        "hard": m in ("r_val", "test"), "value": v, "replicate_mean": ref, "tau": tau,
                        "threshold": ref - tau, "shortfall_below_threshold": ref - tau - v})
N["s2_details"] = det
with open(OUT / "s2_failure_details.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(det[0]))
    w.writeheader()
    w.writerows(det)

# ---------------- membership inference by dataset (median of per-configuration values)
mia = {}
for g in ["all"] + DS:
    ss = SEEDS if g == "all" else [s for s in SEEDS if R[s]["KD_T3"]["dataset"] == g]
    mia[g] = {arm: {"median_auc": float(np.median([a(s, arm, "mia_auc") for s in ss])),
                    "min_auc": float(min(a(s, arm, "mia_auc") for s in ss)),
                    "max_auc": float(max(a(s, arm, "mia_auc") for s in ss)),
                    "median_dist_A": float(np.median([a(s, arm, "mia_dist_A100") for s in ss]))}
              for arm in ("A100", "KD_T3", "N1_T21", "PGA_r0", "CFU_c12")}
N["mia"] = mia

# ---------------- k sizes, adaptive stop
N["T_AS"] = J["T_AS"]
N["T_AS_summary"] = {"median": float(np.median(list(J["T_AS"].values()))), "min": min(J["T_AS"].values()),
                     "max": max(J["T_AS"].values()), "n_capped_21": sum(v == 21 for v in J["T_AS"].values())}
k = J["k"]
N["k_mix_over_khat_median"] = float(np.median([k[str(s)]["KD"][0] / max(k[str(s)]["KDk"][0], 1) for s in SEEDS]))

# ---------------- timing (final exclusive-GPU runs of 6 Dec 2026)
TRUN = {"cifar10": "timing_cifar10_s434_2026-12-06T180848Z", "cifar100": "timing_cifar100_s809_2026-12-06T183418Z",
        "fmnist_full": "timing_fmnist_full_s805_2026-12-06T185900Z", "emnist_full": "timing_emnist_full_s807_2026-12-06T192419Z"}
tim, trow = {}, []
for d_, run in TRUN.items():
    j = json.loads((TIM / run / "timings.json").read_text("utf-8"))
    rj = json.loads((TIM / run / "run.json").read_text("utf-8"))
    reps = [j[f"rep{i}"] for i in range(3)]
    ser = {"KD_T1": [r["e2e"]["KD_T1"] for r in reps], "KD_T3": [r["e2e"]["KD_T3"] for r in reps],
           "N1_T21": [r["e2e"]["N1_T21"] for r in reps], "CFU_c01": [r["CFU_c01_s"] for r in reps],
           "A100": [j["A100_s"]], "prereq_s": [r["prerequest"]["history_all_clients_s"] for r in reps],
           "prereq_frac": [r["prerequest"]["history_fraction_of_M0"] for r in reps],
           "fedavg_round_s": [r["prerequest"]["fedavg_round_s"] for r in reps]}
    tim[d_] = {"seed": rj["seed"], "gpu": rj["gpu"], "repeats": rj["repeats"], "model_bytes": rj["model_bytes"],
               "n_train_all_clients": reps[0]["prerequest"]["n_train_all_clients"],
               "history_bytes_all_clients": reps[0]["prerequest"]["history_bytes_all_clients"],
               "gpu_apps_start": rj["gpu_apps_at_start"], "gpu_apps_end": j["gpu_apps_at_end"],
               **{m: {"median": st.median(v), "min": min(v), "max": max(v), "n": len(v)} for m, v in ser.items()}}
    for m, v in ser.items():
        trow.append([d_, m, len(v), f"{st.median(v):.4f}", f"{min(v):.4f}", f"{max(v):.4f}"])
N["timing"] = tim
N["speedup_vs_N1"] = {d_: tim[d_]["N1_T21"]["median"] / tim[d_]["KD_T3"]["median"] for d_ in DS}
N["speedup_vs_retraining"] = {d_: tim[d_]["A100"]["median"] / tim[d_]["KD_T3"]["median"] for d_ in DS}
K = 10
N["transfers"] = {"KD_T3": 2 * K + 2 * (K - 1) * 2, "KD_T1": 2 * K, "N1_T21": 2 * K + 2 * (K - 1) * 20,
                  "CFU_c01": 2 * K * 20, "retraining": 2 * (K - 1) * 100}
N["params"] = {d_: tim[d_]["model_bytes"] // 4 for d_ in DS}
with open(OUT / "timing_detail.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "quantity", "n_measurements", "median", "min", "max"])
    w.writerows(trow)

# ---------------- supplementary table of every frozen test (primary and secondary families)
sec, holm, raw = J["secondary"], J["secondary"]["holm"], J["secondary"]["raw_p"]
out = []
P = J["primary"]
for kk, pk in (("H1", "p_ni"), ("H2", "p_less")):
    x = P[kk]
    out.append(["primary", kk, x["n"], x["median_diff"], x["ci95"][0], x["ci95"][1], x.get("upper95_one_sided"), x["hl"],
                x["rank_biserial"], x["win"], x["loss"], x["tie"], x[pk], P["holm"][kk], ""])
out.append(["primary", "H4", 44, "", "", "", "", "", "", "", "", "", P["H4"]["p_harm"], P["holm"]["H4"],
            f"McNemar b={P['H4']['b_kd_only']} c={P['H4']['c_n1_only']}; hard {P['H4']['cells_hard_kd']} vs {P['H4']['cells_hard_n1']}"])
for key in raw:
    base = key[:-2] if key.endswith("_g") else key
    x = sec.get(base) if key.endswith("_g") else sec.get(key)
    if key == "H3_sup":
        x = sec["H3_NI"]
    if isinstance(x, dict) and "median_diff" in x:
        out.append(["secondary", key, x["n"], x["median_diff"], x["ci95"][0], x["ci95"][1], x.get("upper95_one_sided"), x["hl"],
                    x["rank_biserial"], x["win"], x["loss"], x["tie"], raw[key], holm[key], ""])
    else:
        x = sec[key]
        note = json.dumps({kk_: vv for kk_, vv in x.items() if kk_ not in ("p_harm", "p_two")})
        out.append(["secondary", key, 44, "", "", "", "", "", "", "", "", "", raw[key], holm[key], note])
out.append(["secondary (decision rule)", "H5", 44, "", "", "", "", "", "", "", "", "", "", "",
            json.dumps(sec["H5"])])
N["n_secondary_tests"] = len(raw)
with open(OUT / "supplementary_statistical_tests.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["family", "test", "n", "median_paired_diff", "ci95_low", "ci95_high", "upper95_one_sided",
                "hodges_lehmann", "rank_biserial", "wins", "losses", "ties", "raw_p", "holm_p", "notes"])
    w.writerows(out)
(OUT / "results_numbers_v2.json").write_text(json.dumps(N, indent=1), "utf-8")
print("ok", len(out), "tests; secondary", len(raw))
