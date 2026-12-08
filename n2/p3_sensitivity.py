"""Phase-3 POST-HOC sensitivity analyses (added 4 Dec 20:50 UTC after the FMNIST 805 period-2 oscillation was
seen; decision register 10a). Descriptive only; NOT part of the pre-declared doc 09 selection rule.

  python -m n2.p3_sensitivity <out_md>

S-A parity-robust closeness: |g| averaged over the two consecutive checkpoints T-1 and T (an evaluation
    summary, not an algorithm change: the deployed model is still theta_T).
S-B AS(eps) stopping-round distribution per arm and dataset.
S-C per-cell oscillation amplitude: mean |g(t) - g(t-1)| over t = 12..21 for R1.
S-E matched-budget contrast against retained-only RO_T (p3ro_* runs, D-N10).
"""
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from n2.phase3_analysis import CAND, CTRL, FIXED, runs, stop_as


def main(out):
    R = runs()
    data = OrderedDict()
    for key, d in R.items():
        base = json.loads((d / "evals_base.json").read_text("utf-8"))
        arms = OrderedDict()
        for p in sorted(d.glob("arm_*.json")):
            a = json.loads(p.read_text("utf-8"))
            if "exception" not in a:
                arms[p.stem[4:]] = a
        for x in sorted(Path("outputs/n2").glob(f"p3x_{key[0]}_s{key[1]}_*")) +                 sorted(Path("outputs/n2").glob(f"p3r_{key[0]}_s{key[1]}_*")):   # supplementary / repair (D-N16)
            if (x / "DONE.json").exists():
                for p in sorted(x.glob("arm_*.json")):
                    a = json.loads(p.read_text("utf-8"))
                    if "exception" not in a:
                        arms[p.stem[4:]] = a
        data[key] = {"base": base, "arms": arms}
    L = ["# Phase 3: post-hoc sensitivity analyses (descriptive; not part of the doc 09 selection rule)", ""]
    for ds in sorted({k[0] for k in data}):
        keys = [k for k in data if k[0] == ds]
        L += [f"## {ds} ({len(keys)} cells)", "",
              "### S-A parity-robust |g| = mean(|g(T−1)|, |g(T)|); Δ vs R1 at T = 21 (same summary)", "",
              "| arm | " + " | ".join(f"T{t}" for t in FIXED) + " |", "|---|" + "---|" * len(FIXED)]

        def pr(k, a, t):
            ev, A = data[k]["arms"][a]["evals"], data[k]["base"]["A100"]["u_train"]
            if t == 1:                                   # no T-1 checkpoint: single-round value
                return abs(ev["1"]["u_train"] - A)
            return 0.5 * (abs(ev[str(t - 1)]["u_train"] - A) + abs(ev[str(t)]["u_train"] - A))
        for a in CAND + CTRL:
            if not all(a in data[k]["arms"] and "R1" in data[k]["arms"] for k in keys):
                continue
            cells = []
            for t in FIXED:
                d = [pr(k, a, t) - pr(k, "R1", 21) for k in keys]
                v = [pr(k, a, t) for k in keys]
                cells.append(f"{np.median(v):.4f} ({np.median(d):+.4f}; {sum(x < 0 for x in d)}/{len(d)})")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L += ["", "### S-B AS(ε) stopping rounds (per cell)", "", "| arm | AS0.02 | AS0.05 | AS0.1 |", "|---|---|---|---|"]
        for a in CAND:
            if all(a in data[k]["arms"] for k in keys):
                L.append(f"| {a} | " + " | ".join(
                    ",".join(str(stop_as(data[k]["arms"][a]["signals"], e)) for k in keys) for e in (0.02, 0.05, 0.10))
                    + " |")
        L += ["", "### S-C oscillation amplitude of R1 (mean |g(t) − g(t−1)|, t = 12..21)", "",
              "| cell | amplitude | g(20) | g(21) |", "|---|---|---|---|"]
        for k in keys:
            if "R1" not in data[k]["arms"]:
                continue
            A = data[k]["base"]["A100"]["u_train"]
            g = [data[k]["arms"]["R1"]["evals"][str(t)]["u_train"] - A for t in range(1, 22)]
            amp = np.mean([abs(g[t - 1] - g[t - 2]) for t in range(12, 22)])
            L.append(f"| {k[1]} | {amp:.4f} | {g[19]:+.4f} | {g[20]:+.4f} |")
        # S-E matched-budget contrast vs retained-only RO_T (D-N10)
        ro = {}
        for k in keys:
            xs = sorted(Path("outputs/n2").glob(f"p3ro_{k[0]}_s{k[1]}_*"))
            xs = [x for x in xs if (x / "DONE.json").exists()]
            if xs:
                ro[k] = json.loads((xs[-1] / "ro_traj.json").read_text("utf-8"))["evals"]
        if ro:
            kk = [k for k in keys if k in ro]
            L += ["", f"### S-E candidate at T vs retained-only RO at the same T ({len(kk)} cells): median Δ|g| (W/L)", "",
                  "| arm | " + " | ".join(f"T{t}" for t in FIXED) + " |", "|---|" + "---|" * len(FIXED)]
            for a in CAND + CTRL:
                if not all(a in data[k]["arms"] for k in kk):
                    continue
                cells = []
                for t in FIXED:
                    d = []
                    for k in kk:
                        A = data[k]["base"]["A100"]["u_train"]
                        d.append(abs(data[k]["arms"][a]["evals"][str(t)]["u_train"] - A) - abs(ro[k][str(t)]["u_train"] - A))
                    cells.append(f"{np.median(d):+.4f} ({sum(x < 0 for x in d)}/{sum(x > 0 for x in d)})")
                L.append(f"| {a} | " + " | ".join(cells) + " |")
            L.append("| ROt median |g| | " + " | ".join(f"{np.median([abs(ro[k][str(t)]['u_train'] - data[k]['base']['A100']['u_train']) for k in kk]):.4f}" for t in FIXED) + " |")
        L.append("")
    Path(out).write_text("\n".join(L) + "\n", "utf-8")
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1])
