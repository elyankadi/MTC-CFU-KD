# -*- coding: utf-8 -*-
"""Verify this release without retraining anything.

  python tools/verify_release.py            (run from the repository root)

1. SHA-256 of every frozen file equals the value recorded in n2/FREEZE.json at the freeze (tag n2-freeze-v1).
2. Every Python module of the release imports.
3. The frozen analysis (n2.conf_analysis) recomputes the confirmatory statistics from the 44 released
   per-configuration result files, and the result equals results/confirmatory/conf_results.json.
4. paper/tables/make_results_tables_v2.py recomputes every number used in Sections 6 and 7 of the manuscript,
   and the result equals paper/tables/results_numbers_v2.json.
Exit status 0 only if all checks pass.
"""
import hashlib
import importlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ok = True


def report(name, passed, detail=""):
    global ok
    ok &= bool(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}{': ' + detail if detail else ''}")


def same(a, b, path="", tol=1e-12):
    """Structural equality of two JSON values; floats compared with a relative tolerance of 1e-12."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}"
        for k in a:
            r = same(a[k], b[k], f"{path}/{k}", tol)
            if r:
                return r
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: lengths differ"
        for i, (x, y) in enumerate(zip(a, b)):
            r = same(x, y, f"{path}[{i}]", tol)
            if r:
                return r
        return None
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or not math.isclose(a, b, rel_tol=tol, abs_tol=1e-15):
            return f"{path}: {a} != {b}"
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


# 1. frozen hashes
freeze = json.loads((ROOT / "n2/FREEZE.json").read_text("utf-8"))
bad = [k for k, h in freeze["sha256"].items() if hashlib.sha256((ROOT / k).read_bytes()).hexdigest() != h]
report("frozen files match n2/FREEZE.json", not bad, f"{len(freeze['sha256'])} files" + (f"; mismatch {bad}" if bad else ""))

# 2. imports
import src  # noqa: E402,F401  (sets the cuBLAS workspace before torch is imported)

failed = []
for p in sorted(ROOT.glob("*/*.py")):
    if p.parts[-2] in ("src", "n1", "n2", "rc1"):
        mod = f"{p.parts[-2]}.{p.stem}" if p.stem != "__init__" else p.parts[-2]
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{mod} ({type(exc).__name__}: {exc})")
report("all modules import", not failed, "; ".join(failed[:5]))

# 3. confirmatory statistics
with tempfile.TemporaryDirectory() as td:
    r = subprocess.run([sys.executable, "-m", "n2.conf_analysis", td], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        report("n2.conf_analysis recomputation", False, r.stderr[-400:])
    else:
        new = json.loads((Path(td) / "conf_results.json").read_text("utf-8"))
        old = json.loads((ROOT / "results/confirmatory/conf_results.json").read_text("utf-8"))
        diff = same(new, old)
        report("confirmatory statistics reproduced (44 configurations)", diff is None, diff or "identical")

# 4. manuscript numbers
with tempfile.TemporaryDirectory() as td:
    r = subprocess.run([sys.executable, str(ROOT / "paper/tables/make_results_tables_v2.py"), str(ROOT / "results/confirmatory"),
                        str(ROOT / "outputs/n2c"), str(ROOT / "outputs/n2"), str(ROOT / "paper/tables/confirm_partition_lock_ba87ed3.json"),
                        td], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        report("manuscript numbers recomputation", False, r.stderr[-400:])
    else:
        new = json.loads((Path(td) / "results_numbers_v2.json").read_text("utf-8"))
        old = json.loads((ROOT / "paper/tables/results_numbers_v2.json").read_text("utf-8"))
        diff = same(new, old)
        report("manuscript numbers reproduced", diff is None, diff or "identical")
        for f in ("supplementary_statistical_tests.csv", "s2_failure_details.csv", "timing_detail.csv"):
            a, b = (Path(td) / f).read_bytes(), (ROOT / "paper/tables" / f).read_bytes()
            report(f"{f} reproduced", a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n"))
sys.exit(0 if ok else 1)
