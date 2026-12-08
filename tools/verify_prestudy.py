# -*- coding: utf-8 -*-
"""Verify the prototype- and development-stage summaries from the released raw outputs (no GPU, no datasets).

  python tools/verify_prestudy.py

Run from the repository root. Each check reruns an analysis script on the released files in a temporary directory
and compares its output with the released summary. Nothing in the repository is modified.

  1. X100 study (prototype): data/prototype/x100/scripts/x100_statistics.py reproduces the five released X100
     result tables, including the size-estimator comparison cited in Section 5.5 of the manuscript.
  2. Development phase 3: n2.phase3_analysis reproduces data/development/phase3/p3_rows.csv in every column except
     the two timing columns (post_s, cost_src). Those columns pool every timing run present in outputs/n2; the
     released summary was produced on 5 December 2026, before the 6 December timing runs existed.
  3. Development sensitivity: n2.p3_sensitivity reproduces data/development/phase3/p3_sensitivity.md exactly.
  4. CFU calibration study: n2.cfu_study_analysis reproduces data/development/cfu_study/cfu_study.md exactly.
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
ok = True


def report(passed, text):
    global ok
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] {text}")


def same_text(a, b):
    return Path(a).read_text("utf-8").replace("\r\n", "\n") == Path(b).read_text("utf-8").replace("\r\n", "\n")


def run(args, **kw):
    return subprocess.run([sys.executable, "-X", "utf8", *args], capture_output=True, text=True, **kw)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    # 1. X100
    x = tmp / "x100"
    x.mkdir()
    src = ROOT / "data/prototype/x100/data"
    for f in src.iterdir():
        shutil.copy2(f, x / f.name)
    r = run(["data/prototype/x100/scripts/x100_statistics.py"], env={**os.environ, "X100_TEST_DIR": str(x)})
    outs = ["x100_statistics.csv", "x100_descriptive.csv", "x100_pairwise.csv", "x100_trajectory_medians.csv",
            "x100_skw.csv"]
    report(r.returncode == 0 and all(same_text(x / f, src / f) for f in outs),
           "X100 statistics reproduced (5 tables, including the estimator comparison of Section 5.5)")

    # 2. phase 3
    p = tmp / "p3"
    p.mkdir()
    r = run(["-m", "n2.phase3_analysis", str(p)])
    a = list(csv.DictReader(open(p / "p3_rows.csv", encoding="utf-8"))) if r.returncode == 0 else []
    b = list(csv.DictReader(open(ROOT / "data/development/phase3/p3_rows.csv", encoding="utf-8")))
    diff = {k for u, v in zip(a, b) for k in u if u[k] != v[k]}
    report(len(a) == len(b) and diff <= {"post_s", "cost_src"},
           f"development phase-3 rows reproduced ({len(a)} rows; timing columns excluded: {sorted(diff) or 'none'})")

    # 3. sensitivity
    r = run(["-m", "n2.p3_sensitivity", str(p / "p3_sensitivity.md")])
    report(r.returncode == 0 and same_text(p / "p3_sensitivity.md", ROOT / "data/development/phase3/p3_sensitivity.md"),
           "development sensitivity tables reproduced")

    # 4. CFU calibration study
    r = run(["-m", "n2.cfu_study_analysis", str(tmp / "cfu_study.md")])
    report(r.returncode == 0 and same_text(tmp / "cfu_study.md", ROOT / "data/development/cfu_study/cfu_study.md"),
           "CFU calibration study reproduced (selected setting c01)")

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
