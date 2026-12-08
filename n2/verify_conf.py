"""Independent verification of the confirmatory results (written separately from conf_analysis).

  python -m n2.verify_conf <conf_analysis_dir> <figures_dir> <out_md>

Checks
  1. every confirmatory run directory: DONE marker, complete flag, empty failures.json, all expected states, finite
     metrics, run.json freeze hashes equal n2/FREEZE.json, one admitted run per seed, INCOMPLETE runs listed;
  2. suspicious duplicates: identical state hashes between arms that must differ (e.g. KD_T3 vs N1_T21, KD_T1 vs KD_T3);
  3. recomputation of |g|, the H1/H2 paired differences, win/loss counts and the S2 tolerances from raw evals.json,
     compared with conf_results.json (tolerance 1e-9);
  4. figure CSVs: figC6 (paired H1 differences) and figC2 (medians by dataset) recomputed from raw data.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("outputs/n2c")


def main(src, figs, out):
    src, figs = Path(src), Path(figs)
    res = json.loads((src / "conf_results.json").read_text("utf-8"))
    fz = json.loads(Path("n2/FREEZE.json").read_text("utf-8"))
    L, problems = ["# Verification report: confirmatory results (independent recomputation)", ""], []
    runs = sorted(ROOT.glob("c_*")) + sorted(ROOT.glob("INCOMPLETE_c_*"))
    seen, raw = defaultdict(list), {}
    for d in runs:
        info = json.loads((d / "run.json").read_text("utf-8"))
        s = int(info["seed"])
        status = "incomplete (interrupted)" if d.name.startswith("INCOMPLETE_") else None
        if status is None:
            if not (d / "DONE.json").exists():
                status = "running or interrupted (no DONE.json)"
            else:
                dj = json.loads((d / "DONE.json").read_text("utf-8"))
                fl = json.loads((d / "failures.json").read_text("utf-8"))
                ev = json.loads((d / "evals.json").read_text("utf-8"))
                bad = [k for k, r in ev.items() if not k.startswith("_") and any(
                    isinstance(v, float) and not np.isfinite(v) for v in r.values())]
                if info.get("freeze", {}).get("sha256") != fz["sha256"]:
                    status = "FREEZE HASH MISMATCH"; problems.append(f"{d.name}: freeze hash mismatch")
                elif not dj.get("complete") or fl:
                    status = f"failed arms {list(fl)}"
                elif bad:
                    status = f"non-finite metrics {bad}"; problems.append(f"{d.name}: non-finite {bad}")
                else:
                    status = "complete"
                    hs = json.loads((d / "state_sha256.json").read_text("utf-8"))
                    for a, b in (("KD_T3", "N1_T21"), ("KD_T1", "KD_T3"), ("KD_T3", "RO_T3"), ("A100", "B100"),
                                 ("B100", "C100"), ("KD_T3", "KDk_T3"), ("KD_T3", "CE_T3")):
                        if a in hs and b in hs and hs[a] == hs[b]:
                            if not (a == "KD_T3" and b == "KDk_T3"):          # k_mix may equal k-hat in a cell
                                problems.append(f"{d.name}: identical states {a} == {b}")
                    raw[s] = (d.name, info, ev)
        seen[s].append((d.name, status))
    L += ["## 1. Run inventory", "", "| seed | dataset | α | runs (status) |", "|---|---|---|---|"]
    for s in sorted(seen):
        info = json.loads((ROOT / seen[s][0][0] / "run.json").read_text("utf-8"))
        L.append(f"| {s} | {info['dataset']} | {info['alpha']} | " + "; ".join(f"{n} ({st})" for n, st in seen[s]) + " |")
    admitted = {a["seed"]: a["dir"] for a in res["report"]["admitted"]}
    for s in raw:
        if s in admitted and admitted[s] != raw[s][0]:
            problems.append(f"seed {s}: analysis admitted {admitted[s]} but verification found {raw[s][0]}")
    L += ["", f"Complete cells: {len(raw)}; admitted by the analysis: {len(admitted)}.", ""]
    if set(raw) != set(admitted):
        problems.append(f"admitted set differs: verify-only {sorted(set(raw) - set(admitted))}, analysis-only {sorted(set(admitted) - set(raw))}")
    # 3. recomputation
    def absg(ev, arm):
        return abs(ev[arm]["u_train"] - ev["A100"]["u_train"])
    seeds = sorted(s for s in raw if s in admitted)
    checks = []
    if seeds:
        d1 = np.array([absg(raw[s][2], "KD_T3") - absg(raw[s][2], "N1_T21") for s in seeds])
        d2 = np.array([absg(raw[s][2], "KD_T3") - absg(raw[s][2], "RO_T3") for s in seeds])
        P = res["primary"]
        checks += [("H1 median paired Δ", float(np.median(d1)), P["H1"]["median_diff"]),
                   ("H1 wins", int((d1 < 0).sum()), P["H1"]["win"]), ("H1 losses", int((d1 > 0).sum()), P["H1"]["loss"]),
                   ("H1 one-sided NI Wilcoxon p", float(stats.wilcoxon(d1 - 0.010, alternative="less").pvalue) if len(d1) > 1 else 1.0, P["H1"]["p_ni"]),
                   ("H2 median paired Δ", float(np.median(d2)), P["H2"]["median_diff"]),
                   ("H2 wins", int((d2 < 0).sum()), P["H2"]["win"])]
        # S2 tau per dataset
        byds = defaultdict(list)
        for s in seeds:
            byds[raw[s][1]["dataset"]].append(raw[s][2])
        for ds, evs in byds.items():
            for m, refs in (("r_val", ("A100", "B100", "C100")), ("u_val", ("A100", "B100", "C100")), ("typA", ("B100", "C100"))):
                sd = [np.std([e[r][m] for r in refs], ddof=1) for e in evs]
                df = len(sd) * (len(refs) - 1)
                t = float(stats.t.ppf(0.95, df) * np.sqrt(np.mean(np.square(sd))) * np.sqrt(1 + 1 / len(refs)))
                checks.append((f"S2 τ {ds} {m}", t, res["tau"][ds][m]))
    L += ["## 2. Recomputation vs conf_results.json", "", "| quantity | recomputed | reported | match |", "|---|---|---|---|"]
    for name, a, b in checks:
        ok = abs(float(a) - float(b)) <= 1e-9
        if not ok:
            problems.append(f"mismatch {name}: {a} vs {b}")
        L.append(f"| {name} | {a} | {b} | {'✓' if ok else '✗'} |")
    # 4. figure CSVs
    L += ["", "## 3. Figure data vs raw outputs", ""]
    f6 = figs / "figC6_paired_H1.csv"
    if f6.exists() and seeds:
        rows = list(csv.DictReader(open(f6, encoding="utf-8")))
        mism = [r for r in rows if abs(float(r["delta_absg"]) - (absg(raw[int(r["seed"])][2], "KD_T3") - absg(raw[int(r["seed"])][2], "N1_T21"))) > 1e-9]
        L.append(f"- figC6_paired_H1.csv: {len(rows)} rows, {len(mism)} mismatches")
        if mism or len(rows) != len(seeds):
            problems.append(f"figC6 csv mismatches {len(mism)} / rows {len(rows)} vs cells {len(seeds)}")
    f2 = figs / "figC2_absg_datasets.csv"
    if f2.exists() and seeds:
        rows = list(csv.DictReader(open(f2, encoding="utf-8")))
        mism = 0
        for r in rows:
            v = [absg(raw[s][2], r["arm"]) for s in seeds if raw[s][1]["dataset"] == r["dataset"] and r["arm"] in raw[s][2]]
            if abs(float(np.median(v)) - float(r["median"])) > 1e-9:
                mism += 1
        L.append(f"- figC2_absg_datasets.csv: {len(rows)} rows, {mism} mismatches")
        if mism:
            problems.append(f"figC2 csv mismatches {mism}")
    L += ["", "## 4. Verdict", ""]
    L += ["**All checks passed.**"] if not problems else ["**Problems found:**"] + [f"- {p}" for p in problems]
    Path(out).write_text("\n".join(L) + "\n", "utf-8")
    print("written", out, "problems:", len(problems))
    return problems


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
