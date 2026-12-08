"""Phase-3 analysis (development; descriptive).  python -m n2.phase3_analysis <out_dir>

Implements doc 09: budgets (fixed T in {6, 11, 16, 21}; adaptive AS(eps) on the retained training loss,
eps in {0.02, 0.05, 0.10}; sensitivity AS_rval on retained held-out accuracy), S1 (N1) and S2 (retraining-
relative prediction-interval) safeguards, contrasts against frozen R1 at T = 21, eligibility and Pareto set.
Writes p3_tables.md, p3_rows.csv.
"""
import csv
import json
import sys
from collections import OrderedDict, defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

from n2.pilot_analysis import fails as s1_fails, tow

ROOT = Path("outputs/n2")
CAND = ["R1", "FL", "PKD", "DMP", "PKD_DMP", "PKD_FL", "DMP_FL", "PKD_DMP_FL"]
CTRL = ["DC", "SRAND", "R1_K800", "R2_DOUBLE", "PKD_SRAND", "NOPRES", "NOPRES_DMP"]
FIXED = [1, 2, 3, 6, 11, 16, 21]   # T1-T3 added 23:00 as EXPLORATORY (D-N9); declared budgets: DECLARED
EPS = [0.02, 0.05, 0.10]
S2M = {"r_val": ("A100", "B100", "C100"), "test": ("A100", "B100", "C100"),
       "unseen": ("A100", "B100", "C100"), "u_val": ("A100", "B100", "C100"), "typA": ("B100", "C100")}
OVERFORGET = -0.03
DECLARED = ["T11", "T16", "T21", "AS0.05"]   # doc 09 §4: candidate budgets; others are reported as exploratory


def runs():
    out = OrderedDict()
    for d in sorted(ROOT.glob("p3_*_s*_*")):
        if (d / "DONE.json").exists():
            info = json.loads((d / "run.json").read_text("utf-8"))
            out[(info["dataset"], int(info["seed"]))] = d      # latest completed run per cell
    return out


def load_bench():
    """Clean (exclusive-GPU) timings per dataset from n2/timing_bench.py (decision D-N1). Medians over repeats and
    over benchmark runs of the same dataset. Returns {ds: {"arm": {a: s}, "last": {a: t}, "rec_round": s,
    "sig_round": s, "CFU": s, "A100": s, "pre": {...}}}."""
    acc = defaultdict(lambda: defaultdict(list))
    for d in sorted(ROOT.glob("timing_*_s*_*")):
        if not (d / "DONE.json").exists():
            continue
        info = json.loads((d / "run.json").read_text("utf-8"))
        T = json.loads((d / "timings.json").read_text("utf-8"))
        ds = info["dataset"]
        for k, rep in T.items():
            if not k.startswith("rep"):
                continue
            for a, x in rep["arms"].items():
                acc[ds][("arm", a)].append(x["wall_s"])
                acc[ds][("last", a)].append(x["last_leaver_round"])
            acc[ds][("rec_round",)].append(rep["RO_s"] / 20)
            acc[ds][("CFU",)].append(rep["CFU_c01_s"])
            p = rep["prerequest"]
            acc[ds][("sig_round",)].append(p["history_all_clients_s"] / 20)   # one forward pass over all data
            acc[ds][("hist_all",)].append(p["history_all_clients_s"])
            acc[ds][("fedavg_round",)].append(p["fedavg_round_s"])
            acc[ds][("hist_frac",)].append(p["history_fraction_of_M0"])
        if "A100_s" in T:
            acc[ds][("A100",)].append(T["A100_s"])
    out = {}
    for ds, a in acc.items():
        o = {"arm": {}, "last": {}}
        for key, v in a.items():
            if key[0] in ("arm", "last"):
                o[key[0]][key[1]] = float(np.median(v))
            else:
                o[key[0]] = float(np.median(v))
                o[key[0] + "_n"] = len(v)
        out[ds] = o
    return out


def a100s(bb):
    return f"{bb['A100']:.0f}" if "A100" in bb else "–"


def stop_as(sig, eps, tmin=6, w=3, tmax=21):
    L = [sig[str(t)]["ret_train_loss"] for t in range(1, tmax + 1)]
    B = np.minimum.accumulate(L)
    for t in range(tmin, tmax + 1):
        if B[t - 1] >= (1 - eps) * B[t - 1 - w]:
            return t
    return tmax


def stop_rval(evs, delta=0.002, tmin=6, w=3, tmax=21):
    R = [evs[str(t)]["r_val"] for t in range(1, tmax + 1)]
    B = np.maximum.accumulate(R)
    for t in range(tmin, tmax + 1):
        if B[t - 1] - B[t - 1 - w] < delta:
            return t
    return tmax


def sign_p(k, n):
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n)


def boot(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(np.asarray(d), (B, len(d))), axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = runs()
    data = OrderedDict()
    for key, d in R.items():
        base = json.loads((d / "evals_base.json").read_text("utf-8"))
        pre = json.loads((d / "prerequest.json").read_text("utf-8"))
        arms = OrderedDict()
        for p in sorted(d.glob("arm_*.json")):
            a = json.loads(p.read_text("utf-8"))
            if "exception" not in a:
                arms[p.stem[4:]] = a
        for x in sorted(ROOT.glob(f"p3x_{key[0]}_s{key[1]}_*")) + sorted(ROOT.glob(f"p3r_{key[0]}_s{key[1]}_*")):
            # p3x = supplementary arms (D-N11, D-N15); p3r = repair reruns of arms that raised (D-N16)
            if (x / "DONE.json").exists():
                for p in sorted(x.glob("arm_*.json")):
                    a = json.loads(p.read_text("utf-8"))
                    if "exception" not in a:
                        arms[p.stem[4:]] = a
        data[key] = {"base": base, "pre": pre, "arms": arms, "dir": d.name}
    # S2 tolerances: pooled within-cell replica SD per dataset
    tau = defaultdict(dict)
    for ds in sorted({k[0] for k in data}):
        cl = [v for k, v in data.items() if k[0] == ds]
        for m, refs in S2M.items():
            sd = [np.std([c["base"][r][m] for r in refs], ddof=1) for c in cl
                  if all(c["base"][r].get(m) is not None for r in refs)]
            df = len(sd) * (len(refs) - 1)
            if df:
                tau[ds][m] = float(stats.t.ppf(0.95, df) * np.sqrt(np.mean(np.square(sd))) * np.sqrt(1 + 1 / len(refs)))

    def s2_fails(r, base, ds):
        f = []
        for m, refs in S2M.items():
            if r.get(m) is None or m not in tau[ds]:
                continue
            if r[m] < np.mean([base[x][m] for x in refs]) - tau[ds][m]:
                f.append(m)
        return f

    bench = load_bench()
    rows = []
    for (ds, s), c in data.items():
        A, M0, base = c["base"]["A100"], c["base"]["M0"], c["base"]
        for nm in ("RO", "CFU", "B100", "C100"):
            r = base[nm]
            rows.append({"ds": ds, "seed": s, "arm": nm, "budget": "ref", "T": 21 if nm in ("RO", "CFU") else 100,
                         "g": r["u_train"] - A["u_train"], "tow": tow(r, A), "s1": s1_fails(r, A, M0),
                         "s2": s2_fails(r, base, ds), "mia_dist": abs(r["mia_auc"] - A["mia_auc"]),
                         "typA": r.get("typA"), "memA": r.get("memA"), "r_val": r["r_val"], "test": r["test"], "dr_val": r["r_val"] - A["r_val"], "dtest": r["test"] - A["test"],
                         "transfers": 360 if nm == "RO" else (400 if nm == "CFU" else 1800),
                         "post_s": (bench[ds].get({"RO": "rec_round", "CFU": "CFU", "B100": "A100", "C100": "A100"}[nm])
                                    if ds in bench else None) if nm != "RO" else
                                   (bench[ds]["rec_round"] * 20 if ds in bench else None), "cost_src": "bench" if ds in bench else "–",
                         "delta_excess": {m: r[m] - np.mean([base[x][m] for x in S2M[m]]) for m in S2M
                                          if r.get(m) is not None}})
        for a, rec in c["arms"].items():
            ev, sig, sec = rec["evals"], rec["signals"], rec["seconds"]
            nlr = sum(1 for lg in rec["rounds_log"] if not lg.get("skipped"))
            nrec = 21 - len(rec["variant"]["rounds"])
            per_rec = sec["recovery"] / nrec
            budgets = OrderedDict((f"T{t}", t) for t in FIXED)
            for e in EPS:
                budgets[f"AS{e:g}"] = stop_as(sig, e)
            budgets["AS_rval"] = stop_rval(ev)
            for bname, T in budgets.items():
                r = ev[str(T)]
                n_lr_T = sum(1 for lg in rec["rounds_log"] if lg["t"] <= T and not lg.get("skipped"))
                bb = bench.get(ds)
                if bb and a in bb["arm"]:          # clean exclusive-GPU benchmark (used for all efficiency claims)
                    post = bb["arm"][a] + bb["rec_round"] * max(0, T - bb["last"][a])
                    if bname.startswith("AS"):
                        post += bb["sig_round"] * T * 9 / 10   # retained clients' loss signal, one forward per round
                    src = "bench"
                else:                               # lane timing (concurrent GPU; NOT used for claims)
                    post = sec["plan"] + sec["uploads"] + sec["leaver"] + per_rec * max(0, T - len(rec["variant"]["rounds"]))
                    if bname.startswith("AS"):
                        post += sec["signals_s"] * T / 21
                    src = "lane"
                rows.append({"ds": ds, "seed": s, "arm": a, "budget": bname, "T": T,
                             "g": r["u_train"] - A["u_train"], "tow": tow(r, A), "s1": s1_fails(r, A, M0),
                             "s2": s2_fails(r, base, ds), "mia_dist": abs(r["mia_auc"] - A["mia_auc"]),
                             "typA": r.get("typA"), "memA": r.get("memA"), "r_val": r["r_val"], "test": r["test"], "dr_val": r["r_val"] - A["r_val"], "dtest": r["test"] - A["test"],
                             "transfers": 2 * (10 * n_lr_T + 9 * (T - n_lr_T)), "post_s": post, "cost_src": src,
                             "k": "/".join(str(lg["k_hat"]) for lg in rec["rounds_log"]),
                             "delta_excess": {m: r[m] - np.mean([base[x][m] for x in S2M[m]]) for m in S2M
                                              if r.get(m) is not None}})
        # matched-budget retained-only control RO_T (D-N10): the departing client simply stops participating
        for x in sorted(ROOT.glob(f"p3ro_{ds}_s{s}_*")):
            if not (x / "DONE.json").exists():
                continue
            ro = json.loads((x / "ro_traj.json").read_text("utf-8"))["evals"]
            bb = bench.get(ds)
            for t in FIXED:
                r = ro[str(t)]
                rows.append({"ds": ds, "seed": s, "arm": "ROt", "budget": f"T{t}", "T": t,
                             "g": r["u_train"] - A["u_train"], "tow": tow(r, A), "s1": s1_fails(r, A, M0),
                             "s2": s2_fails(r, base, ds), "mia_dist": abs(r["mia_auc"] - A["mia_auc"]),
                             "typA": r.get("typA"), "memA": r.get("memA"), "r_val": r["r_val"], "test": r["test"], "dr_val": r["r_val"] - A["r_val"], "dtest": r["test"] - A["test"],
                             "transfers": 18 * t, "post_s": bb["rec_round"] * t if bb else None,
                             "cost_src": "bench" if bb else "–",
                             "delta_excess": {m: r[m] - np.mean([base[y][m] for y in S2M[m]]) for m in S2M
                                              if r.get(m) is not None}})
    with open(out / "p3_rows.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["ds", "seed", "arm", "budget", "T", "g", "tow", "s1", "s2", "mia_dist", "typA", "memA", "r_val", "test",
                "dr_val", "dtest",
                "transfers", "post_s", "cost_src", "k"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "s1": ";".join(r["s1"]), "s2": ";".join(r["s2"])})

    idx = {(r["ds"], r["seed"], r["arm"], r["budget"]): r for r in rows}
    cells = list(data)
    c10 = [k for k in cells if k[0] == "cifar10"]
    full = [k for k in cells if k[0] != "cifar10"]
    L = ["# Phase 3 (development, descriptive): tables", "",
         f"Cells: CIFAR-10 {[k[1] for k in c10]}; full datasets {[f'{k[0]}:{k[1]}' for k in full]}.", "",
         "## S2 tolerances τ (one-sided 95% prediction interval for a new retraining run; pooled replica SD)", "",
         "| dataset | " + " | ".join(S2M) + " |", "|---|" + "---|" * len(S2M)]
    for ds, t in tau.items():
        L.append(f"| {ds} | " + " | ".join(f"{t.get(m, float('nan')):.4f}" for m in S2M) + " |")
    L += ["", "## Clean efficiency benchmark (exclusive GPU; n2/timing_bench.py; medians over repeats)", "",
          "| dataset | repeats | recovery round s | CFU (20 rounds) s | A100 (100 rounds) s | history all clients s | "
          "history / M0 training | R1 arm-specific s |", "|---|---|---|---|---|---|---|---|"]
    for ds, bb in bench.items():
        L.append(f"| {ds} | {bb.get('rec_round_n', 0)} | {bb['rec_round']:.2f} | {bb['CFU']:.1f} | "
                 f"{a100s(bb)} | {bb['hist_all']:.2f} | {bb['hist_frac']:.2%} | "
                 f"{bb['arm'].get('R1', float('nan')):.1f} |")
    if not bench:
        L.append("| (no benchmark yet: post-request seconds below are LANE timings, concurrent GPU, not for claims) |")
    L += ["", "## Pre-request cost (all ten clients; 20 scoring passes) — lane runs, concurrent GPU", "",
          "| cell | history s (all clients) | FedAvg round s | fraction of M0 training (100 rounds) | storage bytes |",
          "|---|---|---|---|---|"]
    for k, c in data.items():
        p = c["pre"]
        L.append(f"| {k[0]}:{k[1]} | {p['history_all_clients_s']:.2f} | {p['fedavg_round_s']:.2f} | "
                 f"{p['history_fraction_of_M0']:.2%} | {p['history_bytes_all_clients']:,} |")

    def block(keys, title):
        if not keys:
            return
        ref = {k: idx.get((k[0], k[1], "R1", "T21")) for k in keys}
        L.extend(["", f"## {title}: every arm × budget vs frozen R1 @ T21 (medians over {len(keys)} cells)", "",
                  "| arm | budget | med T | med \\|g\\| | Δ\\|g\\| [95% CI] | W/L | p (Holm) | ΔToW | over-forget | S1 fails | S2 fails | r_val/test fails | MIA dist | Δexcess u_val | Δexcess typA | memA | transfers | post-req s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
        res = []
        for a in CAND + CTRL + ["ROt", "RO", "CFU"]:
            for b in (["ref"] if a in ("RO", "CFU") else [f"T{t}" for t in FIXED] + [f"AS{e:g}" for e in EPS] + ["AS_rval"]):
                rr = [idx.get((k[0], k[1], a, b)) for k in keys]
                if any(x is None for x in rr) or any(ref[k] is None for k in keys):
                    continue
                d = [abs(x["g"]) - abs(ref[k]["g"]) for x, k in zip(rr, keys)]
                dt = [x["tow"] - ref[k]["tow"] for x, k in zip(rr, keys)]
                wn, ls = sum(1 for v in d if v < 0), sum(1 for v in d if v > 0)
                lo, hi = boot(d)
                res.append({"arm": a, "b": b, "rr": rr, "d": d, "dt": dt, "w": wn, "l": ls, "p": sign_p(wn, wn + ls),
                            "lo": lo, "hi": hi})
        fam = [x for x in res if x["arm"] in CAND and x["b"] in DECLARED and not (x["arm"] == "R1" and x["b"] == "T21")]
        ps = sorted(range(len(fam)), key=lambda i: fam[i]["p"])
        m = len(fam)
        adj, run = {}, 0.0
        for rank, i in enumerate(ps):
            run = max(run, min(1.0, (m - rank) * fam[i]["p"]))
            adj[id(fam[i])] = run
        for x in res:
            rr = x["rr"]
            s1 = sum(len(r["s1"]) for r in rr); s2 = sum(len(r["s2"]) for r in rr)
            hard = sum(1 for r in rr for f in r["s2"] if f in ("r_val", "test"))
            ov = sum(1 for r in rr if r["g"] < OVERFORGET)
            dx_u = np.median([r["delta_excess"].get("u_val", np.nan) for r in rr])
            dx_t = np.median([r["delta_excess"].get("typA", np.nan) for r in rr if r["delta_excess"].get("typA") is not None]) \
                if any(r["delta_excess"].get("typA") is not None for r in rr) else float("nan")
            memA = [r["memA"] for r in rr if r["memA"] is not None]
            ph = adj.get(id(x))
            post = [r["post_s"] for r in rr if r["post_s"] is not None]
            x.update(s1=s1, s2=s2, hard=hard, ov=ov)
            L.append(f"| {x['arm']} | {x['b']} | {np.median([r['T'] for r in rr]):.0f} | {np.median([abs(r['g']) for r in rr]):.4f} | "
                     f"{np.median(x['d']):+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] | {x['w']}/{x['l']} | "
                     f"{(f'{ph:.3f}' if ph is not None else '–')} | {np.median(x['dt']):+.4f} | {ov} | {s1} | {s2} | {hard} | "
                     f"{np.median([r['mia_dist'] for r in rr]):.4f} | {dx_u:+.4f} | {dx_t:+.4f} | "
                     f"{(f'{np.median(memA):.3f}' if memA else '–')} | {np.median([r['transfers'] for r in rr]):.0f} | "
                     f"{(f'{np.median(post):.1f}' if post else '–')} |")
        return res

    r10 = block(c10, "CIFAR-10 development cells")
    rfull = block(full, "Full-dataset development cells (FMNIST/EMNIST)")
    # eligibility (doc 09 §5) on CIFAR-10, with the full-dataset no-harm condition
    if r10:
        R1 = next(x for x in r10 if x["arm"] == "R1" and x["b"] == "T21")
        mia_r1 = np.median([r["mia_dist"] for r in R1["rr"]])
        L += ["", "## Eligibility (doc 09 §5) and S1 marking — declared budgets T11, T16, T21, AS0.05 only; "
              "Holm family = 8 candidates × 4 declared budgets − R1@T21 (31 tests)", "",
              "| arm | budget | closeness | no over-forget | S2 ≤ R1 & hard ≤ R1 | MIA | cost | full-data no-harm | eligible | S1-worse |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        fullmap = {(x["arm"], x["b"]): x for x in (rfull or [])}
        for x in r10:
            if x["arm"] not in CAND or (x["arm"] == "R1" and x["b"] == "T21"):
                continue
            if x["b"] not in DECLARED:            # exploratory budgets (T6, AS0.02, AS0.1, AS_rval): never eligible
                continue
            clos = np.median(x["d"]) < 0 and np.median(x["dt"]) > 0 and x["w"] >= 6
            ov = x["ov"] == 0 and (fullmap.get((x["arm"], x["b"]), {}).get("ov", 0) == 0)
            util = x["s2"] <= R1["s2"] and x["hard"] <= R1["hard"]
            mia = np.median([r["mia_dist"] for r in x["rr"]]) <= mia_r1 + 0.005
            cost = np.median([r["post_s"] for r in x["rr"]]) <= np.median([r["post_s"] for r in R1["rr"]]) + 1e-9 and \
                np.median([r["transfers"] for r in x["rr"]]) <= 380
            fx = fullmap.get((x["arm"], x["b"]))
            nh = True if fx is None else float(np.median(fx["d"])) <= 0.005
            el = clos and ov and util and mia and cost and nh
            L.append(f"| {x['arm']} | {x['b']} | {'✓' if clos else '✗'} | {'✓' if ov else '✗'} | {'✓' if util else '✗'} | "
                     f"{'✓' if mia else '✗'} | {'✓' if cost else '✗'} | {('✓' if nh else '✗') if fx else 'n/a'} | "
                     f"{'**yes**' if el else 'no'} | {'S1-worse' if x['s1'] > R1['s1'] else ''} |")
    (out / "p3_tables.md").write_text("\n".join(L) + "\n", "utf-8")
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1])
