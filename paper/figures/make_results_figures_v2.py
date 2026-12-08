# -*- coding: utf-8 -*-
"""Experimental figures for Section 7 of the MTC-CFU-KD manuscript (Matplotlib, from the frozen results only).

  python make_results_figures.py <results_dir> <timing_root> <out_dir>

<results_dir> : folder with conf_rows.csv and conf_results.json (n2/conf_analysis.py output for the 44 admitted
                confirmatory configurations; folder 39/03_results).
<timing_root> : folder with the four exclusive-GPU timing runs (outputs/n2/timing_*_2026-12-06T*).
<out_dir>     : receives fig*.png (300 dpi), fig*.pdf (vector) and fig*_data.csv (the exact plotted values).

No value is typed by hand: every plotted number is read from the files above. Colours: reference categorical
slots 1-4 in fixed order (one per dataset), with a distinct marker per dataset so that identity never depends on
colour alone; methods other than MTC-CFU-KD are drawn in neutral grey.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES, TIM, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

DS = ["cifar10", "cifar100", "fmnist_full", "emnist_full"]
DS_LABEL = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist_full": "Fashion-MNIST", "emnist_full": "EMNIST Letters"}
DS_COLOR = {"cifar10": "#257de0", "cifar100": "#f47230", "fmnist_full": "#00b894", "emnist_full": "#f2a600"}
DS_MARK = {"cifar10": "o", "cifar100": "s", "fmnist_full": "^", "emnist_full": "D"}
PROPOSED, GREY, INK, MUTED = "#257de0", "#8a8a8a", "#191919", "#666666"
TIMING = {"cifar10": "timing_cifar10_s434_2026-12-06T180848Z", "cifar100": "timing_cifar100_s809_2026-12-06T183418Z",
          "fmnist_full": "timing_fmnist_full_s805_2026-12-06T185900Z", "emnist_full": "timing_emnist_full_s807_2026-12-06T192419Z"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "text.color": INK, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "savefig.dpi": 300,
                     "pdf.fonttype": 42})

# ------------------------------------------------------------------ data
rows = list(csv.DictReader(open(RES / "conf_rows.csv", encoding="utf-8")))
R = {}
for r in rows:
    R.setdefault(int(r["seed"]), {})[r["arm"]] = r
SEEDS = sorted(R)
assert len(SEEDS) == 44, len(SEEDS)
META = {s: (R[s]["KD_T3"]["dataset"], float(R[s]["KD_T3"]["alpha"])) for s in SEEDS}
J = json.loads((RES / "conf_results.json").read_text("utf-8"))


def val(s, arm, f="absg"):
    return float(R[s][arm][f])


def hard(s, arm):
    return any(m in ("r_val", "test") for m in R[s][arm]["s2"].split(";") if m)


def anys2(s, arm):
    return bool(R[s][arm]["s2"])


def save(fig, name, table, header):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    with open(OUT / f"{name}_data.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)


def ds_legend(ax, loc="upper left"):
    for d in DS:
        ax.scatter([], [], s=22, marker=DS_MARK[d], color=DS_COLOR[d], edgecolor="white", linewidth=0.5,
                   label=DS_LABEL[d])
    ax.legend(loc=loc, frameon=False, handletextpad=0.3, borderaxespad=0.3, scatterpoints=1)


# ------------------------------------------------------------------ Fig. 2: paired closeness to retraining (RQ1, RQ2)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
tab = []
for ax, comp, lab in ((axes[0], "N1_T21", "N1, 21 rounds"), (axes[1], "RO_T3", "retained-only training, 3 rounds")):
    lim = 0
    for s in SEEDS:
        d = META[s][0]
        x, y = val(s, comp), val(s, "KD_T3")
        lim = max(lim, x, y)
        ax.scatter(x, y, s=24, marker=DS_MARK[d], color=DS_COLOR[d], edgecolor="white", linewidth=0.5, zorder=3)
        tab.append([s, d, META[s][1], comp, f"{x:.6f}", f"{y:.6f}"])
    lim = lim * 1.05
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.grid(True, zorder=0)
    ax.set_xlabel(f"$|g|$ of {lab}")
    ax.set_ylabel("$|g|$ of MTC-CFU-KD, 3 rounds")
    w = sum(1 for s in SEEDS if val(s, "KD_T3") < val(s, comp))
    ax.set_title(("(a) versus N1 (21 rounds)" if comp == "N1_T21" else "(b) versus retained-only training (3 rounds)")
                 + f"\nMTC-CFU-KD closer in {w} of 44 configurations", fontsize=8.5)
ds_legend(axes[0])
fig.tight_layout()
save(fig, "fig2_paired_closeness", tab, ["seed", "dataset", "alpha", "comparator", "absg_comparator", "absg_MTC_CFU_KD_T3"])

# ------------------------------------------------------------------ Fig. 3: paired differences by dataset and alpha (RQ3)
groups = [(d, a) for d in DS for a in sorted({META[s][1] for s in SEEDS if META[s][0] == d})]
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True)
tab = []
for ax, comp, title in ((axes[0], "N1_T21", "(a) MTC-CFU-KD (3 rounds) minus N1 (21 rounds)"),
                        (axes[1], "RO_T3", "(b) MTC-CFU-KD (3 rounds) minus retained-only training (3 rounds)")):
    for i, (d, a) in enumerate(groups):
        ss = [s for s in SEEDS if META[s] == (d, a)]
        dd = [val(s, "KD_T3") - val(s, comp) for s in ss]
        jit = np.linspace(-0.18, 0.18, len(dd))
        ax.scatter(i + jit, dd, s=30, marker=DS_MARK[d], color=DS_COLOR[d], edgecolor=INK, linewidth=0.5, zorder=3)
        med = float(np.median(dd))
        ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=1.6, zorder=4)
        nc = sum(x < 0 for x in dd)
        ax.text(i, 1.01, f"{nc}/{len(dd)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7,
                color=MUTED)
        for s, x in zip(ss, dd):
            tab.append([s, d, a, comp, f"{x:.6f}"])
    ax.axhline(0, color=MUTED, lw=0.8)
    if comp == "N1_T21":
        ax.axhline(0.01, color=MUTED, lw=0.8, ls="--")
        ax.text(len(groups) - 0.5, 0.014, "non-inferiority margin δ = 0.01", ha="right", va="bottom", fontsize=7, color=MUTED)
    for k_, (lo_, hi_) in enumerate(((-0.5, 2.5), (2.5, 5.5), (5.5, 7.5), (7.5, 9.5))):
        if k_ % 2 == 0:
            ax.axvspan(lo_, hi_, color="#f4f4f4", zorder=0)
    ax.set_ylabel("paired difference in $|g|$")
    ax.set_title(title, loc="left", pad=14)
    ax.grid(True, axis="y", zorder=0)
axes[1].set_xticks(range(len(groups)))
axes[1].set_xticklabels([f"α = {a:g}" for d, a in groups])
for d, cx in (("cifar10", 1), ("cifar100", 4), ("fmnist_full", 6.5), ("emnist_full", 8.5)):
    axes[1].text(cx, -0.2, DS_LABEL[d], transform=axes[1].get_xaxis_transform(), ha="center", va="top", fontsize=8,
                 color=INK)
ds_legend(axes[1], loc="lower left")
fig.tight_layout()
save(fig, "fig3_paired_by_dataset_alpha", tab, ["seed", "dataset", "alpha", "comparator", "diff_absg_KD_T3_minus_comparator"])

# ------------------------------------------------------------------ Fig. 4: closeness to retraining of all evaluated methods
ARMS = [("KD_T3", "MTC-CFU-KD (3 rounds)"), ("KD_T1", "MTC-CFU-KD (1 round)"), ("N1_T21", "N1 (21 rounds)"),
        ("RO_T3", "Retained-only (3 rounds)"), ("RO_T20", "Retained-only (20 rounds)"), ("CFU_c01", "CFU (reconstructed)"),
        ("PGA_r20", "PGA + 20 recovery rounds"), ("FedOSD", "FedOSD* (adapted)"), ("FedMemPrune", "FedMemPrune* (adapted)"),
        ("B100", "Retraining replicate $A^{(2)}$")]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
tab = []
data = []
for k, (arm, lab) in enumerate(ARMS):
    v = [val(s, arm) for s in SEEDS]
    data.append(v)
    for s, x in zip(SEEDS, v):
        tab.append([arm, s, META[s][0], META[s][1], f"{x:.6f}"])
pos = np.arange(len(ARMS))[::-1]
bp = ax.boxplot(data, positions=pos, vert=False, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                medianprops=dict(color=INK, lw=1.2))
for k, b in enumerate(bp["boxes"]):
    b.set_facecolor(PROPOSED if ARMS[k][0].startswith("KD") else "#d9d9d9")
    b.set_alpha(0.55 if ARMS[k][0].startswith("KD") else 1.0)
    b.set_edgecolor(MUTED)
for k, v in enumerate(data):
    d = [META[s][0] for s in SEEDS]
    ax.scatter(v, pos[k] + np.random.default_rng(k).uniform(-0.18, 0.18, len(v)), s=6, color=INK, alpha=0.45, zorder=3,
               linewidth=0)
ax.set_yticks(pos)
ax.set_yticklabels([lab for _, lab in ARMS])
ax.set_xlabel("$|g|$, absolute accuracy gap to exact retraining on $D_u$ (44 configurations)")
ax.grid(True, axis="x", zorder=0)
ax.set_xlim(left=0)
fig.tight_layout()
save(fig, "fig4_methods_absg", tab, ["arm", "seed", "dataset", "alpha", "absg"])

# ------------------------------------------------------------------ Fig. 5: forgetting effectiveness versus utility safeguards
TARMS = ARMS[:-1]
# label anchor in data coordinates (x, y, ha); a thin leader line joins label and point where they are apart
# direct labels placed next to each method's filled marker (no leader lines); offsets in data units
LAB = {"KD_T3": (-0.0015, 0.0, "right"), "KD_T1": (0.0025, 0.0, "left"), "FedOSD": (0.0022, 0.0, "left"),
       "PGA_r20": (0.0022, 0.0, "left"), "N1_T21": (-0.0015, 0.0, "right"), "CFU_c01": (0.0, 8.0, "center"),
       "FedMemPrune": (-0.0015, 0.0, "right"), "RO_T20": (0.0, 2.4, "center"), "RO_T3": (0.0027, 4.6, "right")}
fig, ax = plt.subplots(figsize=(7.0, 4.4))
tab = []
for arm, lab in TARMS:
    med = float(np.median([val(s, arm) for s in SEEDS]))
    n_any = sum(anys2(s, arm) for s in SEEDS)
    n_hard = sum(hard(s, arm) for s in SEEDS)
    tab.append([arm, f"{med:.6f}", n_any, n_hard])
    col = PROPOSED if arm in ("KD_T3", "KD_T1") else GREY
    ax.scatter(med, n_any, s=34, color=col, edgecolor="white", linewidth=0.6, zorder=3)
    ax.scatter(med, n_hard, s=26, facecolor="none", edgecolor=col, linewidth=1.0, zorder=3)
    ax.plot([med, med], [n_hard, n_any], color=col, lw=0.8, zorder=2)
    dx, dy, ha = LAB[arm]
    ax.text(med + dx, n_any + dy, lab, fontsize=6.8, color=INK, ha=ha, va="center")
    if arm == "CFU_c01":
        ax.plot([med, med], [n_any + 0.8, n_any + dy - 0.8], color="#b0b0b0", lw=0.5, zorder=1)
ax.scatter([], [], s=34, color=GREY, label="configurations with any S2 failure")
ax.scatter([], [], s=26, facecolor="none", edgecolor=GREY, label="configurations with a hard S2 failure")
ax.legend(loc="upper right", frameon=False)
ax.set_xlabel("median $|g|$ over 44 configurations (lower is closer to retraining)")
ax.set_ylabel("number of configurations (of 44)")
ax.set_ylim(-1.5, 46)
ax.grid(True, zorder=0)
fig.tight_layout()
save(fig, "fig5_forgetting_vs_safeguards", tab, ["arm", "median_absg", "configs_any_S2_failure", "configs_hard_S2_failure"])

# ------------------------------------------------------------------ Fig. 6: component analysis (secondary, two-sided)
COMP = [("select_KD_vs_RND", "confidence-history vs random selection"),
        ("estimator_KD_vs_KDk", "damped vs uncorrected size estimate"),
        ("anchor_KD_vs_CE", "KD anchor vs cross-entropy anchor"),
        ("anchor_KD_vs_NOA", "KD anchor vs no anchor")]
sec = J["secondary"]
fig, ax = plt.subplots(figsize=(7.0, 2.4))
tab = []
for i, (key, lab) in enumerate(COMP):
    x = sec[key]
    y = len(COMP) - 1 - i
    lo, hi, md = x["ci95"][0], x["ci95"][1], x["median_diff"]
    p = sec["holm"][key + "_g"]
    sig = p < 0.05
    ax.plot([lo, hi], [y, y], color=PROPOSED if sig else GREY, lw=1.6, zorder=2)
    ax.scatter(md, y, s=36, color=PROPOSED if sig else "white", edgecolor=PROPOSED if sig else GREY, linewidth=1.2, zorder=3)
    ax.text(0.0035, y, f"W/L/T {x['win']}/{x['loss']}/{x['tie']}, Holm p = {p:.2g}", va="center", fontsize=7, color=INK)
    tab.append([key, f"{md:.6f}", f"{lo:.6f}", f"{hi:.6f}", x["win"], x["loss"], x["tie"], f"{p:.6g}"])
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_yticks(range(len(COMP)))
ax.set_yticklabels([lab for _, lab in COMP][::-1])
ax.set_xlabel("median paired difference in $|g|$ (MTC-CFU-KD minus variant), bootstrap 95% CI")
ax.set_xlim(-0.055, 0.03)
ax.grid(True, axis="x", zorder=0)
fig.tight_layout()
save(fig, "fig6_components", tab, ["comparison", "median_diff", "ci95_low", "ci95_high", "wins", "losses", "ties", "holm_p"])

# ------------------------------------------------------------------ Fig. 7: recovery budget (descriptive)
BUD = [("MTC-CFU-KD", [("KD_T1", 1), ("KD_T3", 3), ("KD_T21", 21)]), ("N1", [("N1_T1", 1), ("N1_T3", 3), ("N1_T21", 21)]),
       ("Retained-only", [("RO_T1", 1), ("RO_T3", 3), ("RO_T20", 20)])]
desc = J["descriptive"]["all|None"]["arms"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
tab = []
for name, pts in BUD:
    col = PROPOSED if name == "MTC-CFU-KD" else (GREY if name == "N1" else "#bdbdbd")
    ls = "-" if name != "Retained-only" else ":"
    xs = [t for _, t in pts]
    med = [desc[a]["median_absg"] for a, _ in pts]
    s2 = [desc[a]["cells_s2"] for a, _ in pts]
    axes[0].plot(xs, med, marker="o", color=col, ls=ls, lw=1.4, ms=4.5, label=name)
    axes[1].plot(xs, s2, marker="o", color=col, ls=ls, lw=1.4, ms=4.5, label=name)
    for (a, t), m, c in zip(pts, med, s2):
        tab.append([name, a, t, f"{m:.6f}", c])
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 20, 21])
    ax.set_xticklabels(["1", "3", "", "20/21"])
    ax.set_xlabel("total unlearning rounds $T$")
    ax.grid(True, zorder=0)
axes[0].set_ylabel("median $|g|$ (44 configurations)")
axes[1].set_ylabel("configurations with any S2 failure")
axes[0].set_title("(a) closeness to retraining")
axes[1].set_title("(b) utility safeguard failures")
axes[1].legend(frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "fig7_recovery_budget", tab, ["method", "arm", "T", "median_absg", "configs_any_S2_failure"])

# ------------------------------------------------------------------ Fig. 8: measured runtime (exclusive GPU)
def tim(d):
    j = json.loads((TIM / TIMING[d] / "timings.json").read_text("utf-8"))
    reps = [j[f"rep{i}"] for i in range(3)]
    e = lambda k: st.median([r["e2e"][k] for r in reps])  # noqa: E731
    return {"MTC-CFU-KD, 1 round": e("KD_T1"), "MTC-CFU-KD, 3 rounds": e("KD_T3"), "N1, 21 rounds": e("N1_T21"),
            "CFU (reconstructed), 20 rounds": st.median([r["CFU_c01_s"] for r in reps]),
            "Exact retraining, 100 rounds": j["A100_s"],
            "_prereq_frac": st.median([r["prerequest"]["history_fraction_of_M0"] for r in reps]),
            "_prereq_s": st.median([r["prerequest"]["history_all_clients_s"] for r in reps]),
            "_model_bytes": json.loads((TIM / TIMING[d] / "run.json").read_text("utf-8"))["model_bytes"]}


T = {d: tim(d) for d in DS}
METH = ["MTC-CFU-KD, 1 round", "MTC-CFU-KD, 3 rounds", "N1, 21 rounds", "CFU (reconstructed), 20 rounds",
        "Exact retraining, 100 rounds"]
MCOL = [PROPOSED, PROPOSED, GREY, "#bdbdbd", "#4d4d4d"]
fig, ax = plt.subplots(figsize=(7.0, 2.9))
w = 0.16
tab = []
for j_, m in enumerate(METH):
    xs = np.arange(len(DS)) + (j_ - 2) * w
    ys = [T[d][m] for d in DS]
    b = ax.bar(xs, ys, width=w * 0.92, color=MCOL[j_], alpha=0.55 if j_ == 0 else 1.0, label=m, zorder=3)
    for d, y in zip(DS, ys):
        tab.append([d, m, f"{y:.3f}"])
ax.set_yscale("log")
ax.set_xticks(range(len(DS)))
ax.set_xticklabels([DS_LABEL[d] for d in DS])
ax.set_ylabel("post-request time (s), log scale")
ax.grid(True, axis="y", zorder=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)
fig.tight_layout()
save(fig, "fig8_runtime", tab, ["dataset", "method", "seconds_median_of_3_repeats_or_single"])
with open(OUT / "timing_summary.json", "w", encoding="utf-8") as f:
    json.dump(T, f, indent=1)
print("figures written to", OUT)
