"""CFU baseline-strength study: analysis and CFU-best selection (doc 04 rule as amended by doc 04a).
python -m n2.cfu_study_analysis <out_md>

Per cell: merges arm results from every completed cfu_s<seed>_* run (default arms + LP gamma-axis arms).
Reference states (A100, B100, C100, M0) are evaluated in the Phase-2 pilot run of the same cell.
Selection (doc 04 §4 + 04a A1):
  1. per arm, median ToW (Eq. 35; ACC_u = D_u, ACC_r = r_val; reference A100) over the cells;
  2. exclude arms with more S1 (N1) failed checks in total than c01, and arms not run on every cell;
  3. CFU-best = highest median ToW among FAITHFUL arms; ties within 0.005 -> fewer departures from c01;
  4. cX (outside the published grid) is reported but never eligible.
"""
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from n2.pilot_analysis import ALPHA, fails, latest_runs, tow

ROOT = Path("outputs/n2")
FAITHFUL = ["c01", "c10", "c12", "LP", "E5", "RI", "ALL", "LP_c04", "LP_c08", "LP_c11"]
EXPLORATORY = ["cX"]
DEPARTURE = {"c01": 0, "c10": 1, "c12": 1, "LP_c04": 3, "LP_c08": 3, "LP_c11": 3, "LP": 3, "E5": 2, "RI": 2.5,
             "ALL": 4, "cX": 9}


def collect():
    pil = latest_runs(ROOT)
    cells = OrderedDict()
    for d in sorted(ROOT.glob("cfu_s*_*")):
        if not (d / "DONE.json").exists() or d.name.startswith("cfu_verify"):
            continue
        s = int(d.name.split("_")[1][1:])
        ev = json.loads((d / "evals.json").read_text("utf-8"))
        dg = json.loads((d / "diagnostics.json").read_text("utf-8"))
        c = cells.setdefault(s, {"arms": OrderedDict(), "diag": OrderedDict(), "src": []})
        c["src"].append(d.name)
        c["A100"], c["M0"] = ev["A100"], ev["M0"]
        for k, v in ev.items():
            if k not in ("A100", "M0", "CFU_stored_c01"):
                c["arms"][k] = v                      # later runs add arms (no arm is run twice by the queue)
        for k, v in dg.items():
            c["diag"][k] = v
        if s in pil:
            pe = json.loads((pil[s] / "evals.json").read_text("utf-8"))
            c["B100"], c["C100"] = pe["B100"], pe["C100"]
    return cells


def main(out):
    cells = collect()
    arms = FAITHFUL + EXPLORATORY
    rows = defaultdict(dict)
    for s, c in cells.items():
        A, M0 = c["A100"], c["M0"]
        for a in arms:
            if a in c["arms"]:
                r = c["arms"][a]
                rows[a][s] = {"g": r["u_train"] - A["u_train"], "tow": tow(r, A), "test": r["test"],
                              "r_val": r["r_val"], "fails": fails(r, A, M0), "mia": r.get("mia_auc")}
            elif a in c["diag"] and ("exception" in c["diag"][a] or "failed" in c["diag"][a]):
                rows[a][s] = {"error": c["diag"][a].get("exception") or str(c["diag"][a].get("failed"))}
    seeds = sorted(cells)
    L = [f"# CFU baseline-strength study (cells {', '.join(map(str, seeds))})", "",
         "ToW = paper Eq. 35 (ACC_u on D_u, ACC_r on retained held-out, reference A100). S1 = N1 failed checks.", "",
         "| arm | status | cells | med ToW | med g | med test | S1 fails | collapsed (test < 0.2) | errors |",
         "|---|---|---|---|---|---|---|---|---|"]
    summ = OrderedDict()
    for a in arms:
        R = rows.get(a, {})
        ok = {s: v for s, v in R.items() if "error" not in v}
        err = len(R) - len(ok)
        if not ok:
            L.append(f"| {a} | {'faithful' if a in FAITHFUL else 'exploratory'} | 0 | – | – | – | – | – | {err} |")
            continue
        mt = float(np.median([v["tow"] for v in ok.values()]))
        nf = sum(len(v["fails"]) for v in ok.values())
        col = sum(1 for v in ok.values() if v["test"] < 0.2)
        summ[a] = {"n": len(ok), "err": err, "med_tow": mt, "fails": nf, "collapsed": col}
        L.append(f"| {a} | {'faithful' if a in FAITHFUL else 'exploratory'} | {len(ok)} | {mt:.4f} | "
                 f"{np.median([v['g'] for v in ok.values()]):+.4f} | {np.median([v['test'] for v in ok.values()]):.4f} | "
                 f"{nf} | {col} | {err} |")
    L += ["", "## Per-cell ToW", "", "| arm | " + " | ".join(f"{s} (α {ALPHA[s]})" for s in seeds) + " |",
          "|---|" + "---|" * len(seeds)]
    for a in arms:
        R = rows.get(a, {})
        L.append(f"| {a} | " + " | ".join(
            ("ERR" if "error" in R[s] else f"{R[s]['tow']:.3f}") if s in R else "–" for s in seeds) + " |")
    # selection
    c01 = summ.get("c01")
    L += ["", "## Selection (doc 04 §4 as amended by 04a A1)", ""]
    if not c01 or c01["n"] < len(seeds):
        L.append("c01 not available on every cell: selection deferred.")
    else:
        elig = [a for a in FAITHFUL if a in summ and summ[a]["n"] == len(seeds) and summ[a]["err"] == 0
                and summ[a]["fails"] <= c01["fails"]]
        excl = [a for a in FAITHFUL if a not in elig]
        best = max(summ[a]["med_tow"] for a in elig)
        tied = [a for a in elig if best - summ[a]["med_tow"] <= 0.005]
        pick = sorted(tied, key=lambda a: (DEPARTURE[a], -summ[a]["med_tow"]))[0]
        L += [f"- eligible faithful arms: {', '.join(elig)}",
              f"- excluded (more S1 failures than c01 = {c01['fails']}, missing cells or errors): {', '.join(excl) or 'none'}",
              f"- best median ToW {best:.4f}; arms within 0.005: {', '.join(tied)}",
              f"- **CFU-best = {pick}** (median ToW {summ[pick]['med_tow']:.4f} vs c01 {c01['med_tow']:.4f}; "
              f"gain {summ[pick]['med_tow'] - c01['med_tow']:+.4f}; noise floor ≈ 0.006)",
              "- cX is exploratory (outside the published grid) and not eligible."]
        if pick == "c01" or summ[pick]["med_tow"] - c01["med_tow"] < 0.006:
            L.append("- No faithful arm improves on c01 beyond the noise floor (doc 04 §4.5 applies).")
    Path(out).write_text("\n".join(L) + "\n", "utf-8")
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1])
