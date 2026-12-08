"""Phase-2 pilot analysis (descriptive; pilot seeds only).  python -m n2.pilot_analysis <out.json>

Uses the latest completed pilot run per seed. Metrics per arm at total round 21 (and every checkpoint):
  g = acc(D_u) - acc_A100(D_u);  ToW = (1-|ACC_u-ACC_u*|)(1-|ACC_r-ACC_r*|) with ACC_r = r_val (primary) or r_train;
  N1 safeguards (vs A100: r_val, test >= -0.02; vs M0: unseen, u_val >= -0.04, typ >= -0.05);
  MIA AUC and its distance to A100's.
"""
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

ALPHA = {**{s: 0.5 for s in range(431, 436)}, **{s: 1.0 for s in range(436, 441)}, **{s: 0.1 for s in range(441, 449)}}
BASE = ("M0", "RO", "CFU", "B100", "C100")


def tow(r, A, key="r_val"):
    return (1 - abs(r["u_train"] - A["u_train"])) * (1 - abs(r[key] - A[key]))


def fails(r, A, M0):
    c = {"r_val": r["r_val"] - A["r_val"] >= -0.02, "test": r["test"] - A["test"] >= -0.02,
         "unseen": r["unseen"] - M0["unseen"] >= -0.04, "u_val": r["u_val"] - M0["u_val"] >= -0.04,
         "typ": (r["typ"] - M0["typ"] >= -0.05) if r.get("typ") is not None else True}
    return [k for k, ok in c.items() if not ok]


def metrics(r, A, M0):
    return {"g": r["u_train"] - A["u_train"], "abs_g": abs(r["u_train"] - A["u_train"]), "tow": tow(r, A),
            "tow_train": tow(r, A, "r_train"), "mia": r["mia_auc"], "mia_dist": abs(r["mia_auc"] - A["mia_auc"]),
            "typ": r.get("typ"), "mem": r.get("mem"), "r_val": r["r_val"], "test": r["test"],
            "fails": fails(r, A, M0)}


def latest_runs(root):
    out = {}
    for d in sorted(Path(root).glob("pilot_s*_*")):
        if (d / "DONE.json").exists():
            out[int(d.name.split("_")[1][1:])] = d
    return out


def main(out_path, root="outputs/n2"):
    runs = latest_runs(root)
    rows = []
    for s, d in sorted(runs.items()):
        ev = json.loads((d / "evals.json").read_text("utf-8"))
        va = json.loads((d / "variants.json").read_text("utf-8"))
        A, M0 = ev["A100"], ev["M0"]
        for nm in BASE:
            rows.append({"seed": s, "alpha": ALPHA[s], "arm": nm, "t": 21 if nm != "M0" else 0, **metrics(ev[nm], A, M0)})
        for nm, v in va.items():
            for key in ev:
                if key.startswith(nm + "_t") and key[len(nm) + 2:].isdigit():
                    t = int(key[len(nm) + 2:])
                    part = sum(1 for lg in v["rounds_log"] if not lg.get("skipped"))
                    rows.append({"seed": s, "alpha": ALPHA[s], "arm": nm, "t": t, **metrics(ev[key], A, M0),
                                 "leaver_rounds": part, "steps": sum(lg.get("steps", 0) for lg in v["rounds_log"]),
                                 "gpu_s": sum(v["seconds"][k] for k in ("leaver", "uploads", "recovery")),
                                 "k": [lg["k_hat"] for lg in v["rounds_log"]]})
    fin = [r for r in rows if r["t"] == 21]
    by = defaultdict(dict)
    for r in fin:
        by[r["arm"]][r["seed"]] = r
    ref = by["R1"]
    summ = OrderedDict()
    for arm, d in by.items():
        seeds = sorted(set(d) & set(ref))
        dg = np.array([d[s]["abs_g"] - ref[s]["abs_g"] for s in seeds])
        dt = np.array([d[s]["tow"] - ref[s]["tow"] for s in seeds])
        summ[arm] = {"n": len(seeds), "median_abs_g": float(np.median([d[s]["abs_g"] for s in seeds])),
                     "median_tow": float(np.median([d[s]["tow"] for s in seeds])),
                     "median_mia": float(np.median([d[s]["mia"] for s in seeds])),
                     "median_mia_dist": float(np.median([d[s]["mia_dist"] for s in seeds])),
                     "median_typ": float(np.median([d[s]["typ"] for s in seeds if d[s]["typ"] is not None])),
                     "median_d_abs_g_vs_R1": float(np.median(dg)), "wins_abs_g_vs_R1": int((dg < 0).sum()),
                     "median_d_tow_vs_R1": float(np.median(dt)), "wins_tow_vs_R1": int((dt > 0).sum()),
                     "failed_checks": int(sum(len(d[s]["fails"]) for s in seeds)),
                     "leaver_rounds": [d[s].get("leaver_rounds") for s in seeds],
                     "by_alpha": {a: float(np.median([d[s]["abs_g"] for s in seeds if ALPHA[s] == a]))
                                  for a in sorted({ALPHA[s] for s in seeds})}}
    curves = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] not in BASE:
            curves[r["arm"]][r["t"]].append(r["abs_g"])
    curves = {a: {t: float(np.median(v)) for t, v in sorted(c.items())} for a, c in curves.items()}
    res = {"seeds": sorted(runs), "summary": summ, "median_abs_g_by_checkpoint": curves, "rows": rows}
    Path(out_path).write_text(json.dumps(res, indent=1, default=float), "utf-8")
    print(f"{'arm':12s} n  |g|med  ToW    dg_vsR1 wins  dToW  wins  MIA    MIAd   typ   fails")
    for a, x in summ.items():
        print(f"{a:12s} {x['n']} {x['median_abs_g']:.4f} {x['median_tow']:.4f} {x['median_d_abs_g_vs_R1']:+.4f} "
              f"{x['wins_abs_g_vs_R1']:2d}  {x['median_d_tow_vs_R1']:+.4f} {x['wins_tow_vs_R1']:2d}  "
              f"{x['median_mia']:.4f} {x['median_mia_dist']:.4f} {x['median_typ']:.3f} {x['failed_checks']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
