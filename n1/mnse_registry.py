"""MNSE seed registry, partition generation/lock and locked-manifest loader (development stage).

Admits ONLY the development seeds 406 (alpha 0.5) and 407 (alpha 1.0). Preliminary seeds
431-440 are reserved (refused here), 441-460 are locked, and every consumed or earlier refused
seed is refused. Same `role` interface as n1.registry.N1Registry, so
rc1.registry.accepted_gate_view is reused unchanged.

    python -m n1.mnse_registry make      (CPU only: generate + lock the two dev partitions)
"""

import hashlib
import json
import sys
from pathlib import Path

import n1  # noqa: F401

from rc1.registry import GateRefused, sha256_file

REGISTRY_PATH = Path("n1/seeds_mnse.json")
PARTITIONS_DIR = Path("n1/partitions_mnse")
PARTITION_LOCK = Path("n1/mnse_partition_lock.json")
ROLE = "n1_mnse_development"
DEV = {"0.5": [406], "1.0": [407]}
PRELIM = {"0.5": [431, 432, 433, 434, 435], "1.0": [436, 437, 438, 439, 440]}
LOCKED = list(range(441, 461))
CONSUMED_OR_REFUSED = (set(range(401, 406)) | set(range(421, 431)) | set(range(411, 416))
                       | {42} | set(range(101, 106)) | set(range(201, 211))
                       | set(range(300, 400)))
ALPHAS = {"0.5": 0.5, "1.0": 1.0}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


class MNSERegistry:
    def __init__(self, root=".", path=REGISTRY_PATH):
        self.root = Path(root)
        raw = (self.root / path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        d = json.loads(raw.decode("utf-8"))
        if d.get("schema") != 1 or d.get("registry") != "n1_mnse_seed_registry":
            raise GateRefused("seeds_mnse.json: wrong schema or registry name")
        if d.get("development") != DEV or d.get("preliminary_reserved") != PRELIM:
            raise GateRefused("seeds_mnse.json: development/preliminary seeds differ from approval")
        if d.get("confirmation_locked") != LOCKED:
            raise GateRefused("seeds_mnse.json: confirmation_locked differs")
        dev = [s for v in DEV.values() for s in v]
        if set(dev) & (CONSUMED_OR_REFUSED | set(LOCKED)
                       | {s for v in PRELIM.values() for s in v}):
            raise GateRefused("seeds_mnse.json: a development seed is consumed/locked/reserved")
        self.data = d

    def role(self, seed):
        if not _is_int(seed):
            raise GateRefused(f"seed must be an int, got {seed!r}")
        if seed in LOCKED:
            raise GateRefused(f"seed {seed} is a locked confirmation seed")
        if any(seed in v for v in PRELIM.values()):
            raise GateRefused(f"seed {seed} is reserved for the MNSE preliminary evaluation; "
                              "not admitted at the development stage")
        if seed in CONSUMED_OR_REFUSED:
            raise GateRefused(f"seed {seed} is consumed or refused")
        if any(seed in v for v in DEV.values()):
            return ROLE
        raise GateRefused(f"seed {seed} is not an MNSE development seed")

    def alpha_of(self, seed):
        self.role(seed)
        for k, v in DEV.items():
            if seed in v:
                return ALPHAS[k]
        raise GateRefused(f"seed {seed} has no alpha")

    def seeds(self):
        return [s for v in DEV.values() for s in v]


def _akey(alpha):
    for k, v in ALPHAS.items():
        if float(alpha) == v:
            return k
    raise GateRefused(f"alpha {alpha!r} is not an MNSE alpha")


def partition_path(seed, alpha, root="."):
    return Path(root) / PARTITIONS_DIR / f"cifar10_alpha{_akey(alpha)}_seed{int(seed)}.json"


class PartitionLockError(RuntimeError):
    pass


def make(root="."):
    """Generate and lock the development partitions (never overwrites)."""
    from src.partition import load_training_labels, make_partition, save_manifest, \
        validate_partition
    from rc1 import integrity, store
    root = Path(root)
    reg = MNSERegistry(root)
    lock_path = root / PARTITION_LOCK
    if lock_path.exists():
        raise PermissionError(f"{PARTITION_LOCK.as_posix()} exists; entries are never changed")
    labels = load_training_labels(integrity.DATA_DIR)
    (root / PARTITIONS_DIR).mkdir(exist_ok=True)
    rows = {}
    for s in reg.seeds():
        a = reg.alpha_of(s)
        p = partition_path(s, a, root)
        if p.exists():
            raise PermissionError(f"{p} exists")
        m = make_partition(labels, alpha=a, seed=s)
        validate_partition(m, labels)
        save_manifest(m, p, overwrite=False)
        rows[str(s)] = {"path": p.relative_to(root).as_posix(), "alpha": a,
                        "file_sha256": sha256_file(p), "manifest_sha256": m["manifest_sha256"],
                        "leaver": m["leaver"]["client_id"], "p_u": m["leaver"]["p_u"],
                        "leaver_num_train": m["leaver"]["num_train"],
                        "created_utc": store.now_utc()}
    lock = {"schema": 1, "kind": "n1_mnse_partition_lock", "registry_sha256": reg.sha256,
            "manifests": rows}
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True), "utf-8")
    return rows


def load_locked_manifest(seed, train_dataset, registry, root="."):
    from src.data import load_manifest, verify_manifest_dataset
    alpha = registry.alpha_of(seed)
    path = partition_path(seed, alpha, root)
    m = load_manifest(path)
    if m["seed"] != seed or float(m["alpha"]) != alpha:
        raise PartitionLockError(f"{path} is not the alpha {alpha} manifest of seed {seed}")
    try:
        verify_manifest_dataset(m, train_dataset)
    except ValueError as exc:
        raise PartitionLockError(f"manifest {seed} does not match the data: {exc}") from exc
    lock = json.loads((Path(root) / PARTITION_LOCK).read_text("utf-8"))
    e = lock["manifests"].get(str(seed))
    if (not e or e["file_sha256"] != sha256_file(path)
            or e["manifest_sha256"] != m["manifest_sha256"] or float(e["alpha"]) != alpha):
        raise PartitionLockError(f"manifest {seed} does not match the MNSE partition lock")
    return m, {"path": partition_path(seed, alpha).as_posix(), "file_sha256": sha256_file(path),
               "manifest_sha256": m["manifest_sha256"], "alpha": alpha}


if __name__ == "__main__":
    if sys.argv[1:] != ["make"]:
        raise SystemExit("usage: python -m n1.mnse_registry make")
    for s, r in make(".").items():
        print(s, r["alpha"], r["manifest_sha256"][:16], "leaver", r["leaver"],
              f"p_u {r['p_u']:.4f}", f"n_u {r['leaver_num_train']}")
