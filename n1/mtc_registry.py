"""MTC-CFU seed registry (n1/MTC_CFU_SPEC.md).

  independent evaluation (authorized 28 Nov 2026): 431-435 (alpha 0.5), 436-440 (alpha 1.0)
  development (read-only Stage 2 cells):           401 (alpha 0.5), 426 (alpha 1.0)
Refused: 441-460 (locked), 201-210 (locked), every other seed. Partitions for 431-440 are generated
once with the accepted src.partition generator and locked in n1/mtc_partition_lock.json.

    python -m n1.mtc_registry make      (CPU only; never overwrites)
"""

import json
import sys
from pathlib import Path

import n1  # noqa: F401

from rc1.registry import GateRefused, sha256_file

PARTITIONS_DIR = Path("n1/partitions_mtc")
PARTITION_LOCK = Path("n1/mtc_partition_lock.json")
ROLE = "n1_mtc_independent_evaluation"
EVAL = {431: 0.5, 432: 0.5, 433: 0.5, 434: 0.5, 435: 0.5,
        436: 1.0, 437: 1.0, 438: 1.0, 439: 1.0, 440: 1.0}
DEV = {401: 0.5, 426: 1.0}
LOCKED = set(range(441, 461)) | set(range(201, 211))


def _key(alpha):
    return {0.5: "0.5", 1.0: "1.0"}[float(alpha)]


class MTCRegistry:
    def role(self, seed):
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise GateRefused(f"seed must be an int, got {seed!r}")
        if seed in LOCKED:
            raise GateRefused(f"seed {seed} is locked")
        if seed in EVAL:
            return ROLE
        raise GateRefused(f"seed {seed} is not an MTC independent-evaluation seed")

    def alpha_of(self, seed):
        self.role(seed)
        return EVAL[seed]

    def seeds(self):
        return list(EVAL)


def partition_path(seed, root="."):
    return Path(root) / PARTITIONS_DIR / f"cifar10_alpha{_key(EVAL[seed])}_seed{int(seed)}.json"


def make(root="."):
    from src.partition import load_training_labels, make_partition, save_manifest, validate_partition
    from rc1 import integrity, store
    root = Path(root)
    if (root / PARTITION_LOCK).exists():
        raise PermissionError(f"{PARTITION_LOCK} exists; never changed")
    labels = load_training_labels(integrity.DATA_DIR)
    (root / PARTITIONS_DIR).mkdir(exist_ok=True)
    rows = {}
    reg = MTCRegistry()
    for s in reg.seeds():
        p = partition_path(s, root)
        if p.exists():
            raise PermissionError(f"{p} exists")
        m = make_partition(labels, alpha=EVAL[s], seed=s)
        validate_partition(m, labels)
        save_manifest(m, p, overwrite=False)
        rows[str(s)] = {"path": p.relative_to(root).as_posix(), "alpha": EVAL[s],
                        "file_sha256": sha256_file(p), "manifest_sha256": m["manifest_sha256"],
                        "leaver": m["leaver"]["client_id"], "p_u": m["leaver"]["p_u"],
                        "leaver_num_train": m["leaver"]["num_train"], "created_utc": store.now_utc()}
    (root / PARTITION_LOCK).write_text(json.dumps({"schema": 1, "kind": "n1_mtc_partition_lock",
                                                   "manifests": rows}, indent=2, sort_keys=True), "utf-8")
    return rows


def load_locked_manifest(seed, train_dataset, root="."):
    from src.data import load_manifest, verify_manifest_dataset
    MTCRegistry().role(seed)
    path = partition_path(seed, root)
    m = load_manifest(path)
    if m["seed"] != seed or float(m["alpha"]) != EVAL[seed]:
        raise GateRefused(f"{path} is not the manifest of seed {seed}")
    verify_manifest_dataset(m, train_dataset)
    e = json.loads((Path(root) / PARTITION_LOCK).read_text("utf-8"))["manifests"].get(str(seed))
    if not e or e["file_sha256"] != sha256_file(path) or e["manifest_sha256"] != m["manifest_sha256"]:
        raise GateRefused(f"manifest {seed} does not match the MTC partition lock")
    return m, {"path": partition_path(seed).as_posix(), "manifest_sha256": m["manifest_sha256"],
               "alpha": EVAL[seed]}


if __name__ == "__main__":
    if sys.argv[1:] != ["make"]:
        raise SystemExit("usage: python -m n1.mtc_registry make")
    for s, r in make(".").items():
        print(s, r["alpha"], r["manifest_sha256"][:16], "leaver", r["leaver"], f"p_u {r['p_u']:.4f}",
              f"n_u {r['leaver_num_train']}")
