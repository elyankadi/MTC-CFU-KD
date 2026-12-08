"""N1 Stage 2 seed registry, partition lock and locked-manifest loader.

`N1Registry.role(seed)` is the only admission path for the new exploratory seeds 421-430.
It has the interface `rc1.registry.accepted_gate_view(seed, registry)` expects (`role`), so
the RC-1 gate view is reused unchanged: for the duration of a `with` block it presents
exactly one admitted seed to the accepted gates as "development" and refuses every other
seed. Seeds 401-405 (alpha 0.5) are admitted only through the RC-1 registry and RC-1
partition lock, never through this file. No accepted src/ or rc1/ file is edited.
"""

import hashlib
import json
from pathlib import Path

from rc1.registry import GateRefused, sha256_file

REGISTRY_PATH = Path("n1/seeds_n1.json")
PARTITIONS_DIR = Path("n1/partitions")
PARTITION_LOCK = Path("n1/partition_lock.json")
ROLE = "n1_stage2_exploratory"
EXPECTED = {"0.1": [421, 422, 423, 424, 425], "1.0": [426, 427, 428, 429, 430]}
RC1_REUSED = [401, 402, 403, 404, 405]
STAGE3_RESERVED = list(range(441, 461))
REFUSED = (set(range(441, 461)) | {42} | set(range(101, 106)) | set(range(201, 211))
           | set(range(300, 400)) | set(range(411, 416)))
ALPHAS = {"0.1": 0.1, "1.0": 1.0}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


class N1Registry:
    def __init__(self, root=".", path=REGISTRY_PATH):
        self.root = Path(root)
        self.path = self.root / Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        self._validate(data)
        self.data = data

    @staticmethod
    def _validate(data):
        if data.get("schema") != 1 or data.get("registry") != "n1_seed_registry":
            raise GateRefused("seeds_n1.json: wrong schema or registry name")
        if data.get("stage2_exploratory") != EXPECTED:
            raise GateRefused("seeds_n1.json: stage2_exploratory differs from the preregistration")
        if data.get("rc1_reused_alpha_0.5") != RC1_REUSED:
            raise GateRefused("seeds_n1.json: rc1_reused_alpha_0.5 differs")
        if data.get("stage3_reserved_confirmation") != STAGE3_RESERVED:
            raise GateRefused("seeds_n1.json: stage3_reserved_confirmation differs")
        seeds = [s for v in data["stage2_exploratory"].values() for s in v]
        if not all(_is_int(s) for s in seeds) or len(seeds) != len(set(seeds)):
            raise GateRefused("seeds_n1.json: an exploratory seed is repeated or not an int")
        if set(seeds) & (REFUSED | set(RC1_REUSED)):
            raise GateRefused("seeds_n1.json: an exploratory seed is refused, reserved or RC-1")

    def alpha_of(self, seed):
        self.role(seed)
        for key, seeds in self.data["stage2_exploratory"].items():
            if seed in seeds:
                return ALPHAS[key]
        raise GateRefused(f"seed {seed} has no alpha")      # unreachable after role()

    def role(self, seed):
        """Admit `seed` (421-430 only) and return its role, or raise GateRefused."""
        if not _is_int(seed):
            raise GateRefused(f"seed must be an int, got {seed!r}")
        if seed in STAGE3_RESERVED:
            raise GateRefused(f"seed {seed} is reserved for Stage 3 confirmation; refused in "
                              "Stage 2")
        if seed in REFUSED:
            raise GateRefused(f"seed {seed} is refused by N1 (engineering, calibration, "
                              "evaluation, R5-P reserved or RC-1 confirmation)")
        if seed in RC1_REUSED:
            raise GateRefused(f"seed {seed} is an RC-1 seed; admit it through the RC-1 registry")
        if any(seed in v for v in self.data["stage2_exploratory"].values()):
            return ROLE
        raise GateRefused(f"seed {seed} is not an N1 Stage 2 seed")

    def seeds(self, alpha=None):
        if alpha is None:
            return [s for v in self.data["stage2_exploratory"].values() for s in v]
        return list(self.data["stage2_exploratory"][_alpha_key(alpha)])


def _alpha_key(alpha):
    for k, v in ALPHAS.items():
        if float(alpha) == v:
            return k
    raise GateRefused(f"alpha {alpha!r} is not an N1 Stage 2 alpha")


def partition_path(seed, alpha, root="."):
    return Path(root) / PARTITIONS_DIR / f"cifar10_alpha{_alpha_key(alpha)}_seed{int(seed)}.json"


class PartitionLockError(RuntimeError):
    pass


def load_lock(root="."):
    p = Path(root) / PARTITION_LOCK
    if not p.is_file():
        raise PartitionLockError(f"{PARTITION_LOCK.as_posix()} does not exist")
    lock = json.loads(p.read_text(encoding="utf-8"))
    if lock.get("schema") != 1 or lock.get("kind") != "n1_partition_lock":
        raise PartitionLockError("n1 partition lock: wrong schema or kind")
    return lock


def load_locked_manifest(seed, train_dataset, registry, root="."):
    """Accepted load + validation of an N1 manifest, then the N1 partition lock."""
    from src.data import load_manifest, verify_manifest_dataset
    alpha = registry.alpha_of(seed)
    path = partition_path(seed, alpha, root)
    if not path.is_file():
        raise PartitionLockError(f"manifest for seed {seed} does not exist: {path}")
    m = load_manifest(path)
    if m["seed"] != seed or float(m["alpha"]) != alpha:
        raise PartitionLockError(f"{path} is not the alpha {alpha} manifest of seed {seed}")
    try:
        verify_manifest_dataset(m, train_dataset)
    except ValueError as exc:
        raise PartitionLockError(f"manifest {seed} does not match the data: {exc}") from exc
    entry = load_lock(root)["manifests"].get(str(seed))
    if (not entry or entry["file_sha256"] != sha256_file(path)
            or entry["manifest_sha256"] != m["manifest_sha256"]
            or float(entry["alpha"]) != alpha):
        raise PartitionLockError(f"manifest {seed} does not match the N1 partition lock")
    return m, {"path": partition_path(seed, alpha).as_posix(),
               "file_sha256": sha256_file(path), "manifest_sha256": m["manifest_sha256"],
               "alpha": alpha}
