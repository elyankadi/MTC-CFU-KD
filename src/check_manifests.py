"""Validate and index the frozen calibration and evaluation manifests (read-only).

    python -m src.check_manifests

Checks, for every (seed set, alpha, seed) in configs/seeds.json:
  * calibration and evaluation seeds are disjoint (and both disjoint from development);
  * the file exists at the canonical path, and its alpha / seed / alpha_code match the path;
  * validate_partition(manifest, labels) passes (hash, histograms, val rule, leaver, digest);
  * every client has >= min_client_size (= 100) examples, train + val;
  * all manifest hashes are distinct.
Writes outputs/partitions/manifest_index.json (refuses to overwrite a different index)
and prints one summary row per manifest. Never writes or modifies a manifest.
"""

import hashlib
import json
import sys
from pathlib import Path

from src.partition import load_training_labels, manifest_path, validate_partition
from src.seeding import alpha_code

ROOT = Path("outputs/partitions")
INDEX = ROOT / "manifest_index.json"
FROZEN_SETS = ("calibration", "evaluation")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))
    cal, ev = set(seeds["calibration"]), set(seeds["evaluation"])
    dev = set(seeds.get("development", []))
    if cal & ev or (cal | ev) & dev:
        sys.exit(f"FAIL: seed sets overlap: cal&eval={cal & ev}, frozen&dev={(cal | ev) & dev}")

    labels = load_training_labels()
    rows, hashes, errors = [], {}, []
    for seed_set in FROZEN_SETS:
        for alpha in seeds["alphas"]:
            for seed in seeds[seed_set]:
                path = manifest_path(ROOT, seed_set, alpha, seed)
                try:
                    m = json.loads(Path(path).read_text(encoding="utf-8"))
                    assert m["alpha"] == float(alpha), f"alpha {m['alpha']} != {alpha}"
                    assert m["seed"] == int(seed), f"seed {m['seed']} != {seed}"
                    assert m["alpha_code"] == alpha_code(alpha), "alpha_code mismatch"
                    validate_partition(m, labels)
                    sizes = [c["num_train"] + c["num_val"] for c in m["clients"].values()]
                    assert min(sizes) >= 100, f"min client size {min(sizes)} < 100"
                    h = m["manifest_sha256"]
                    assert h not in hashes, f"duplicate hash with {hashes.get(h)}"
                    hashes[h] = str(path)
                    rows.append({
                        "seed_set": seed_set, "alpha": alpha, "seed": seed,
                        "path": Path(path).as_posix(),
                        "manifest_sha256": h, "file_sha256": file_sha256(path),
                        "min_size": min(sizes), "max_size": max(sizes),
                        "leaver": m["leaver"]["client_id"], "p_u": m["leaver"]["p_u"],
                        "leaver_num_train": m["leaver"]["num_train"],
                        "attempts": m["generation_attempts"],
                    })
                except Exception as exc:  # report every failure, not just the first
                    errors.append(f"{seed_set} alpha={alpha} seed={seed}: {exc!r}")

    print(f"{'set':<12}{'alpha':>6}{'seed':>6}{'min_n':>7}{'max_n':>7}{'leaver':>8}"
          f"{'p_u':>8}{'n_u':>6}{'tries':>6}  hash[:16]")
    for r in rows:
        print(f"{r['seed_set']:<12}{r['alpha']:>6}{r['seed']:>6}{r['min_size']:>7}"
              f"{r['max_size']:>7}{r['leaver']:>8}{r['p_u']:>8.4f}{r['leaver_num_train']:>6}"
              f"{r['attempts']:>6}  {r['manifest_sha256'][:16]}")

    expected = len(seeds["alphas"]) * (len(cal) + len(ev))
    if errors or len(rows) != expected:
        print("\n".join(errors))
        sys.exit(f"FAIL: {len(rows)}/{expected} manifests valid")

    index = {"schema": 1, "num_manifests": len(rows), "manifests": rows}
    text = json.dumps(index, indent=2, sort_keys=True) + "\n"
    if INDEX.exists() and INDEX.read_text(encoding="utf-8") != text:
        sys.exit(f"FAIL: {INDEX} exists and differs; a frozen manifest may have changed")
    if not INDEX.exists():
        INDEX.write_text(text, encoding="utf-8")
    print(f"\nMANIFEST CHECK PASSED: {len(rows)} manifests; index {INDEX} "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
