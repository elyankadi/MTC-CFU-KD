"""Publication figures for the confirmatory study (and the efficiency benchmark). Every value is read from
conf_rows.csv / conf_results.json (n2.conf_analysis) or from timing_* runs; nothing is typed by hand.

  python -m n2.conf_figures <conf_analysis_dir> <out_dir> [--smoke]

Each figure: <name>.png (300 dpi), <name>.svg, <name>.csv (exact plotted values).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# one colour per algorithm, used in every figure (and in the deck)
COL = {"KD_T3": "#1f4e9c", "KD_T1": "#6fa0e0", "KD_TAS": "#3d78c9", "N1_T21": "#6a3d9a", "CFU_c01": "#e36a1f",
       "CFU_c12": "#f2a46b", "RO_T20": "#8c8c8c", "RO_T3": "#b8b8b8", "RO_T1": "#d0d0d0", "PGA_r20": "#b5891e",
       "FedOSD": "#1b9e77", "FedMemPrune": "#c0392b", "B100": "#222222", "C100": "#555555",
       "CE_T3": "#9e9ac8", "NOA_T3": "#d95f02", "RND_T3": "#a6761d", "KDk_T3": "#80b1d3"}
LAB = {"KD_T3": "MTC-CFU-KD (3 rounds)", "KD_T1": "MTC-CFU-KD (1 round)", "KD_TAS": "MTC-CFU-KD (AS)",
       "N1_T21": "MTC-CFU N1 (21 rounds)", "CFU_c01": "CFU (reconstr., c01)", "CFU_c12": "CFU (reconstr., c12)",
       "RO_T20": "Retained-only (20)", "RO_T3": "Retained-only (3)", "RO_T1": "Retained-only (1)",
       "PGA_r20": "PGA", "FedOSD": "FedOSD*", "FedMemPrune": "FedMemPrune*", "B100": "Retraining replica B",
       "C100": "Retraining replica C", "CE_T3": "CE anchor (3)", "NOA_T3": "No anchor (3)", "RND_T3": "Random selection (3)",
       "KDk_T3": "k̂ instead of k_mix (3)"}
DSN = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist_full": "Fashion-MNIST", "emnist_full": "EMNIST"}
MAIN = ["KD_T3", "KD_T1", "KD_TAS", "N1_T21", "CFU_c01", "CFU_c12", "RO_T20", "PGA_r20", "FedOSD", "FedMemPrune",
        "B100", "C100"]


def wcsv(p, head, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def save(plt, fig, out, name, head, rows):
    fig.savefig(out / f"{name}.png"); fig.savefig(out / f"{name}.svg"); plt.close(fig)
    wcsv(out / f"{name}.csv", head, rows)
    return name


def main(src, out, smoke=False):
    src, out = Path(src), Path(out); out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    rows = list(csv.DictReader(open(src / "conf_rows.csv", encoding="utf-8")))
    if not rows:
        print("no admitted cells yet: confirmatory figures skipped")
        return
    res = json.loads((src / "conf_results.json").read_text("utf-8"))
    tag = " — SMOKE TEST, NOT EVIDENCE" if smoke else ""
    n = res["n_cells"]
    by = defaultdict(dict)
    for r in rows:
        by[(r["dataset"], float(r["alpha"]), int(r["seed"]))][r["arm"]] = r
    cellsk = sorted(by)
    written = []
    rng = np.random.default_rng(0)

    def vals(arm, field="absg", sel=lambda k: True):
        return [float(by[k][arm][field]) for k in cellsk if sel(k) and arm in by[k]]

    # F1 |g| across methods (pooled): box + points
    arms = [a for a in MAIN if vals(a)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    data = []
    for i, a in enumerate(arms):
        v = vals(a)
        ax.boxplot([v], positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=COL[a], alpha=0.25, edgecolor=COL[a]), medianprops=dict(color=COL[a], lw=2),
                   whiskerprops=dict(color=COL[a]), capprops=dict(color=COL[a]))
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=COL[a], alpha=0.8, zorder=3)
        data += [[a, LAB[a], x] for x in v]
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([LAB[a] for a in arms], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("|g| = |acc(D_u) − acc_retrain(D_u)|  (lower = closer)")
    ax.set_title(f"Closeness to exact retraining across methods ({n} independent cells){tag}")
    ax.grid(axis="y", alpha=0.3)
    written.append(save(plt, fig, out, "figC1_absg_methods", ["arm", "label", "absg"], data))
    # F2 |g| by dataset for key methods (median + IQR)
    key = ["KD_T3", "KD_T1", "N1_T21", "CFU_c01", "RO_T20", "PGA_r20"]
    dss = [d for d in DSN if any(k[0] == d for k in cellsk)]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.13
    data = []
    for j, a in enumerate(key):
        for i, d in enumerate(dss):
            v = vals(a, sel=lambda k, d=d: k[0] == d)
            if not v:
                continue
            m, q1, q3 = np.median(v), np.percentile(v, 25), np.percentile(v, 75)
            x = i + (j - len(key) / 2 + 0.5) * w
            ax.bar(x, m, w * 0.92, color=COL[a], label=LAB[a] if i == 0 else None)
            ax.errorbar(x, m, yerr=[[m - q1], [q3 - m]], color="#333", lw=0.8, capsize=2)
            data.append([d, a, len(v), m, q1, q3])
    ax.set_xticks(range(len(dss))); ax.set_xticklabels([DSN[d] for d in dss])
    ax.set_ylabel("median |g| (bars: interquartile range)"); ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7)
    ax.set_title(f"Closeness to retraining by dataset{tag}"); ax.grid(axis="y", alpha=0.3)
    written.append(save(plt, fig, out, "figC2_absg_datasets", ["dataset", "arm", "n", "median", "q1", "q3"], data))
    # F3 heterogeneity: median |g| vs alpha per dataset
    fig, axs = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 3.4), squeeze=False)
    data = []
    for i, d in enumerate(dss):
        ax = axs[0][i]
        als = sorted({k[1] for k in cellsk if k[0] == d})
        for a in ("KD_T3", "N1_T21", "CFU_c01", "RO_T20"):
            ys = [np.median(vals(a, sel=lambda k, d=d, al=al: k[0] == d and k[1] == al) or [np.nan]) for al in als]
            ax.plot(range(len(als)), ys, marker="o", color=COL[a], label=LAB[a])
            data += [[d, al, a, y] for al, y in zip(als, ys)]
        ax.set_xticks(range(len(als))); ax.set_xticklabels([f"α={al:g}" for al in als]); ax.set_title(DSN[d])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("median |g|")
    axs[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Effect of data heterogeneity (smaller α = more skewed){tag}", fontsize=11)
    written.append(save(plt, fig, out, "figC3_heterogeneity", ["dataset", "alpha", "arm", "median_absg"], data))
    # F4 signed g (strip)
    sarms = ["KD_T3", "KD_T1", "N1_T21", "CFU_c01", "RO_T20", "PGA_r20", "B100", "C100"]
    sarms = [a for a in sarms if vals(a)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    data = []
    for i, a in enumerate(sarms):
        v = vals(a, "g")
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=10, color=COL[a], alpha=0.8)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="#000", lw=1.5)
        data += [[a, x] for x in v]
    ax.axhline(0, color="#444", lw=0.8); ax.axhspan(-1, -0.03, color="#c0392b", alpha=0.06)
    ax.set_ylim(min(-0.1, min(r[1] for r in data) - 0.02), max(r[1] for r in data) + 0.02)
    ax.set_xticks(range(len(sarms))); ax.set_xticklabels([LAB[a] for a in sarms], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("signed g (> 0 under-forgetting, < 0 over-forgetting)")
    ax.set_title(f"Signed forgetting gap (shaded: over-forgetting flag g < −0.03){tag}")
    written.append(save(plt, fig, out, "figC4_signed_g", ["arm", "g"], data))
    # F5 forgetting-utility trade-off (per dataset, medians)
    fig, axs = plt.subplots(1, len(dss), figsize=(3.3 * len(dss), 3.4), squeeze=False)
    data = []
    for i, d in enumerate(dss):
        ax = axs[0][i]
        for a in ("KD_T3", "KD_T1", "N1_T21", "CFU_c01", "RO_T20", "PGA_r20", "FedOSD", "FedMemPrune"):
            g = vals(a, sel=lambda k, d=d: k[0] == d); u = vals(a, "dr_val", sel=lambda k, d=d: k[0] == d)
            if g:
                ax.scatter(np.median(g), np.median(u), color=COL[a], s=40, label=LAB[a], zorder=3, edgecolor="white")
                data.append([d, a, np.median(g), np.median(u)])
        ax.axhline(0, color="#666", lw=0.7); ax.set_title(DSN[d]); ax.grid(alpha=0.3)
        ax.set_xlabel("median |g| (closeness)")
        if i == 0:
            ax.set_ylabel("median retained held-out acc. − retraining")
    axs[0][-1].legend(fontsize=6, frameon=False, loc="lower right")
    fig.suptitle(f"Forgetting–utility trade-off (left/up is better){tag}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    written.append(save(plt, fig, out, "figC5_tradeoff", ["dataset", "arm", "median_absg", "median_dr_val"], data))
    # F6 paired differences KD-3R minus N1 (H1) per cell, sorted, with delta
    d1 = sorted([(float(by[k]["KD_T3"]["absg"]) - float(by[k]["N1_T21"]["absg"]), k) for k in cellsk
                 if "KD_T3" in by[k] and "N1_T21" in by[k]])
    if d1:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        cs = [{"cifar10": "#1f77b4", "cifar100": "#9467bd", "fmnist_full": "#2ca02c", "emnist_full": "#d62728"}[k[0]] for _, k in d1]
        ax.bar(range(len(d1)), [x for x, _ in d1], color=cs)
        ax.axhline(0.010, color="#c0392b", ls="--", lw=1, label="non-inferiority margin δ = 0.010")
        ax.axhline(0, color="#444", lw=0.8)
        h1 = res["primary"].get("H1") or {}
        if h1:
            ax.axhline(h1["median_diff"], color="#1f4e9c", lw=1.2, label=f"median paired Δ = {h1['median_diff']:+.4f}")
        for d_, c_ in (("CIFAR-10", "#1f77b4"), ("CIFAR-100", "#9467bd"), ("Fashion-MNIST", "#2ca02c"), ("EMNIST", "#d62728")):
            ax.bar([], [], color=c_, label=d_)
        ax.set_xlabel("independent cells (sorted)"); ax.set_ylabel("Δ|g| = KD-3R − N1 (< 0: KD-3R closer)")
        ax.set_title(f"Primary comparison H1: paired differences per cell{tag}"); ax.legend(ncol=3, fontsize=7, frameon=False)
        written.append(save(plt, fig, out, "figC6_paired_H1", ["dataset", "alpha", "seed", "delta_absg"],
                            [[k[0], k[1], k[2], x] for x, k in d1]))
    # F7 MIA
    marms = [a for a in ("KD_T3", "KD_T1", "N1_T21", "CFU_c01", "RO_T20", "PGA_r20", "FedOSD", "FedMemPrune", "B100", "C100") if vals(a)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    data = []
    for j, (field, lab) in enumerate((("mia_auc", "MIA AUC (0.5 = no signal)"), ("mia_dist_A100", "|AUC − AUC of exact retraining|"))):
        ax = axs[j]
        for i, a in enumerate(marms):
            v = vals(a, field)
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=9, color=COL[a], alpha=0.8)
            ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="#000", lw=1.4)
            data += [[field, a, x] for x in v]
        if field == "mia_auc":
            ax.axhline(0.5, color="#444", lw=0.8, ls="--")
        ax.set_xticks(range(len(marms))); ax.set_xticklabels([LAB[a] for a in marms], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Membership inference (loss-threshold attack; descriptive, not a privacy guarantee){tag}", fontsize=11)
    written.append(save(plt, fig, out, "figC7_mia", ["metric", "arm", "value"], data))
    # F8 ablations at T = 3: delta |g| and S2 cells
    sec = res.get("secondary", {})
    abl = [("anchor_KD_vs_CE", "CE_T3"), ("anchor_KD_vs_NOA", "NOA_T3"), ("select_KD_vs_RND", "RND_T3"),
           ("estimator_KD_vs_KDk", "KDk_T3")]
    abl = [(k, a) for k, a in abl if isinstance(sec.get(k), dict) and sec[k]]
    if abl:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        data = []
        for i, (k, a) in enumerate(abl):
            x = sec[k]
            axs[0].errorbar(x["median_diff"], i, xerr=[[x["median_diff"] - x["ci95"][0]], [x["ci95"][1] - x["median_diff"]]],
                            fmt="o", color=COL[a], capsize=3)
            ns = sum(1 for kk in cellsk if a in by[kk] and by[kk][a]["s2"])
            nk = sum(1 for kk in cellsk if "KD_T3" in by[kk] and by[kk]["KD_T3"]["s2"])
            axs[1].barh(i + 0.18, ns, 0.34, color=COL[a]); axs[1].barh(i - 0.18, nk, 0.34, color=COL["KD_T3"])
            data.append([k, a, x["median_diff"], x["ci95"][0], x["ci95"][1], x["win"], x["loss"], ns, nk])
        axs[0].axvline(0, color="#444", lw=0.8)
        axs[0].set_yticks(range(len(abl))); axs[0].set_yticklabels([LAB[a] for _, a in abl], fontsize=8)
        axs[0].set_xlabel("median Δ|g| (full − variant), 95% CI\n< 0: full MTC-CFU-KD closer to retraining", fontsize=8)
        axs[1].set_yticks([])
        axs[1].set_xlabel("cells with ≥ 1 S2 utility failure", fontsize=8)
        from matplotlib.patches import Patch
        axs[1].legend(handles=[Patch(color=COL["KD_T3"], label="full MTC-CFU-KD (lower bar)"),
                               Patch(color="#999999", label="variant (upper bar; colour as left)")],
                      fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        fig.suptitle(f"Ablations at T = 3 (independent cells){tag}", fontsize=11)
        fig.tight_layout()
        written.append(save(plt, fig, out, "figC8_ablations", ["test", "variant", "median_diff", "ci_lo", "ci_hi", "win", "loss",
                                                              "cells_s2_variant", "cells_s2_kd"], data))
    print("written", ", ".join(written))


def efficiency(out):
    """Efficiency figures from the exclusive-GPU benchmark (timing_* runs) and the transfer formula."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    from n2.phase3_analysis import load_bench
    B = load_bench()
    e2e = defaultdict(lambda: defaultdict(list))
    for d in sorted(Path("outputs/n2").glob("timing_*_s*_*")):
        if not (d / "DONE.json").exists():
            continue
        ds = json.loads((d / "run.json").read_text("utf-8"))["dataset"]
        T = json.loads((d / "timings.json").read_text("utf-8"))
        for k, rep in T.items():
            if k.startswith("rep") and "e2e" in rep:
                for lab, v in rep["e2e"].items():
                    e2e[ds][lab].append(v)
    dss = [d for d in ("cifar10", "cifar100", "fmnist_full", "emnist_full") if d in B]
    meth = [("KD_T3", "PKD_DMP", 3), ("KD_T1", "PKD_DMP", 1), ("N1_T21", "R1", 21)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    data, w = [], 0.15
    order = ["KD_T1", "KD_T3", "N1_T21", "CFU_c01", "Retrain"]
    colr = dict(COL, Retrain="#222222")
    labr = dict(LAB, Retrain="Exact retraining (100 rounds)")
    for i, d in enumerate(dss):
        b = B[d]
        vals = {lab: b["arm"][arm] + (T - 1) * b["rec_round"] for lab, arm, T in meth}
        vals["CFU_c01"] = b["CFU"]
        vals["Retrain"] = b.get("A100", np.nan)
        for j, lab in enumerate(order):
            x = i + (j - 2) * w
            ax.bar(x, vals[lab], w * 0.9, color=colr[lab], label=labr[lab] if i == 0 else None)
            src = "component-assembled" if lab in ("KD_T3", "KD_T1", "N1_T21") else "measured (single run)"
            if lab in e2e[d]:
                ax.scatter(x, np.median(e2e[d][lab]), marker="x", color="#000", s=25, zorder=4)
                data.append([d, lab, vals[lab], src, float(np.median(e2e[d][lab])), "direct end-to-end"])
            else:
                data.append([d, lab, vals[lab], src, "", ""])
    ax.set_yscale("log"); ax.set_xticks(range(len(dss))); ax.set_xticklabels([DSN[d] for d in dss])
    ax.set_ylabel("post-request GPU seconds (log; exclusive GPU)")
    has_e2e = any(len(v) for d in e2e.values() for v in d.values())
    ax.set_title("Post-request computation (bars: assembled from measured components; " +
                 ("×: direct end-to-end runs)" if has_e2e else "direct end-to-end runs pending)"))
    ax.legend(ncol=3, frameon=False, fontsize=7); ax.grid(axis="y", alpha=0.3, which="both")
    names = [save(plt, fig, out, "figE1_runtime", ["dataset", "method", "seconds", "basis", "e2e_median_s", "e2e_basis"], data)]
    # communication and rounds (by design)
    items = [("KD_T1", 1, 1, 20), ("KD_T3", 3, 1, 56), ("N1_T21", 21, 1, 380), ("CFU_c01", 20, 20, 400), ("Retrain", 100, 0, 1800)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.6))
    for i, (lab, tot, dep, tr) in enumerate(items):
        axs[0].bar(i - 0.18, tot, 0.36, color=colr[lab]); axs[0].bar(i + 0.18, dep, 0.36, color=colr[lab], alpha=0.45, hatch="//")
        axs[1].bar(i, tr, 0.6, color=colr[lab])
    for ax in axs:
        ax.set_xticks(range(len(items))); ax.set_xticklabels([labr[x[0]] for x in items], rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("rounds (log)", fontsize=9); axs[0].set_yscale("log")
    axs[0].set_title("Rounds\n(solid: total; hatched: departing client)", fontsize=9)
    axs[1].set_ylabel("model transfers (log)", fontsize=9); axs[1].set_yscale("log")
    axs[1].set_title("Model transfers per request\n(download + upload; 10 clients)", fontsize=9)
    fig.tight_layout()
    names.append(save(plt, fig, out, "figE2_rounds_comm", ["method", "total_rounds", "departing_rounds", "transfers"],
                      [list(x) for x in items]))
    print("written", ", ".join(names))


if __name__ == "__main__":
    if sys.argv[1] == "efficiency":
        efficiency(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
