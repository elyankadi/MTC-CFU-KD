"""Reproducible Dirichlet partitions for the CIFAR-10 training set.

Allocation (Prop. Eq. 6): for each class c, client shares q_c ~ Dir_N(alpha); the
class's shuffled indices are split by multinomial counts Mult(|class|, q_c). If any
client receives fewer than min_client_size examples, the whole partition is redrawn
from the same stream (pre-declared rule; the attempt count is recorded).

Validation split (correction C2), per client, class-stratified, exact integer rules:
  v = val_fraction as an exact decimal fraction num/den (0.10 -> 1/10)
  target       V_i  = max(1, floor((n_i * num + den // 2) / den))     round half up
  base         b_ic = floor(n_ic * num / den)                          per class
  remainder    r_ic = (n_ic * num) mod den
  leftover     R    = V_i - sum_c b_ic   (0 <= R < number of classes)
  eligible     classes with n_ic - b_ic >= 2 (one more val example still leaves >= 1 train)
  order        eligible classes by remainder r_ic descending, then class id ascending
  final        k_ic = b_ic + 1 for the first R eligible classes, else b_ic
  selection    the first k_ic of the class's indices after a permutation drawn from
               stream ("val_split", alpha_code, client, class)
Small classes: a class with 1 example never goes to validation; any class with n_ic >= 2
keeps at least one training example. Each class's validation share is within one
example of v * n_ic, and the client's total equals V_i whenever enough classes are
eligible (always, for clients of 100 or more examples).

Random streams (correction C3, src/seeding.py): partition, val_split and leaver are
separate, so changing one never changes the others.

Manifests are generated once and only loaded afterwards. NumPy's sampler may differ
between NumPy versions, so the stored manifest and its hash are the reference.
"""
import argparse
import hashlib
import json
import pickle
from fractions import Fraction
from pathlib import Path

import numpy as np

from src.seeding import SEED_SCHEME, alpha_code, numpy_rng

DATA_DIR = Path("data/cifar-10-batches-py")
SCHEMA_VERSION = 2
NUM_CLASSES = 10
HASH_FIELD = "manifest_sha256"


def load_training_labels(data_dir=DATA_DIR):
    """Load labels in the original CIFAR-10 training-file order."""
    labels = []

    for batch_number in range(1, 6):
        path = Path(data_dir) / f"data_batch_{batch_number}"

        with path.open("rb") as file:
            batch = pickle.load(file, encoding="bytes")

        batch_labels = batch[b"labels"]

        if len(batch_labels) != 10_000:
            raise ValueError(f"Unexpected batch size: {path}")

        labels.extend(batch_labels)

    labels = np.asarray(labels, dtype=np.int64)

    if len(labels) != 50_000:
        raise ValueError("Expected exactly 50,000 training labels.")

    if not np.all((labels >= 0) & (labels < NUM_CLASSES)):
        raise ValueError("Invalid CIFAR-10 class labels.")

    return labels


def labels_digest(labels):
    return hashlib.sha256(np.asarray(labels).astype(np.uint8).tobytes()).hexdigest()


def canonical_json(obj):
    """Canonical serialization used for the manifest hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def manifest_hash(manifest):
    """SHA-256 of the canonical JSON of the manifest without its hash field."""
    body = {k: v for k, v in manifest.items() if k != HASH_FIELD}
    return hashlib.sha256(canonical_json(body).encode("ascii")).hexdigest()


def _fraction(val_fraction):
    frac = Fraction(str(val_fraction))
    if not 0 < frac < 1:
        raise ValueError("val_fraction must be between 0 and 1.")
    return frac.numerator, frac.denominator


def stratified_val_counts(class_counts, val_fraction):
    """Per-class validation counts k_c for one client (rules in the module docstring)."""
    num, den = _fraction(val_fraction)
    n = [int(x) for x in class_counts]
    total = sum(n)
    target = max(1, (total * num + den // 2) // den)
    base = [(c * num) // den for c in n]
    remainder = [(c * num) % den for c in n]
    leftover = target - sum(base)
    eligible = [c for c in range(len(n)) if n[c] - base[c] >= 2]
    eligible.sort(key=lambda c: (-remainder[c], c))
    k = list(base)
    for c in eligible[:max(0, leftover)]:
        k[c] += 1
    return k


def _dirichlet_allocation(labels, alpha, seed, num_clients, min_client_size, max_attempts):
    rng = numpy_rng(seed, "partition", alpha_code(alpha))
    for attempt in range(1, max_attempts + 1):
        client_indices = [[] for _ in range(num_clients)]
        for class_id in range(NUM_CLASSES):
            indices = rng.permutation(np.flatnonzero(labels == class_id))
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            counts = rng.multinomial(len(indices), proportions)
            for client_id, split in enumerate(np.split(indices, np.cumsum(counts)[:-1])):
                client_indices[client_id].extend(split.tolist())
        if min(map(len, client_indices)) >= min_client_size:
            return client_indices, attempt
    raise RuntimeError("Could not generate a partition satisfying "
                       f"min_client_size={min_client_size}.")


def make_partition(
    labels,
    alpha,
    seed,
    num_clients=10,
    val_fraction=0.10,
    min_client_size=100,
    max_attempts=1000,
):
    """Create one deterministic, disjoint Dirichlet partition with a manifest hash."""
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    if num_clients < 2:
        raise ValueError("num_clients must be at least 2.")
    _fraction(val_fraction)

    labels = np.asarray(labels, dtype=np.int64)
    a_code = alpha_code(alpha)
    client_indices, attempt = _dirichlet_allocation(
        labels, alpha, seed, num_clients, min_client_size, max_attempts)

    clients = {}
    for client_id, assigned in enumerate(client_indices):
        assigned = np.sort(np.asarray(assigned, dtype=np.int64))
        counts = np.bincount(labels[assigned], minlength=NUM_CLASSES)
        k = stratified_val_counts(counts, val_fraction)
        val, train = [], []
        for class_id in range(NUM_CLASSES):
            members = assigned[labels[assigned] == class_id]            # ascending order
            perm = numpy_rng(seed, "val_split", a_code, client_id, class_id).permutation(members)
            val.extend(perm[:k[class_id]].tolist())
            train.extend(perm[k[class_id]:].tolist())
        train, val = sorted(train), sorted(val)
        clients[str(client_id)] = {
            "train": train,
            "val": val,
            "num_train": len(train),
            "num_val": len(val),
            "class_counts": counts.tolist(),
            "class_counts_train": np.bincount(labels[train], minlength=NUM_CLASSES).tolist(),
            "class_counts_val": np.bincount(labels[val], minlength=NUM_CLASSES).tolist(),
        }

    leaver = int(numpy_rng(seed, "leaver", a_code).integers(0, num_clients))
    total_train = sum(c["num_train"] for c in clients.values())
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "CIFAR-10",
        "index_order": "data_batch_1 through data_batch_5",
        "num_examples": len(labels),
        "num_clients": num_clients,
        "alpha": float(alpha),
        "alpha_code": a_code,
        "seed": int(seed),
        "seed_scheme": SEED_SCHEME,
        "allocation": "per-class Dirichlet proportions, multinomial counts, whole-partition redraw",
        "val_fraction": val_fraction,
        "val_rule": "class-stratified, largest remainder, round half up (see src/partition.py)",
        "min_client_size": min_client_size,
        "max_attempts": max_attempts,
        "generation_attempts": attempt,
        "labels_sha256": labels_digest(labels),
        "numpy_version": np.__version__,
        "leaver": {
            "client_id": str(leaver),
            "rule": "seeded uniform draw over clients, stream ('leaver', alpha_code)",
            "num_train": clients[str(leaver)]["num_train"],
            "p_u": clients[str(leaver)]["num_train"] / total_train,
        },
        "clients": clients,
    }
    manifest[HASH_FIELD] = manifest_hash(manifest)
    validate_partition(manifest, labels)
    return manifest


def validate_partition(manifest, labels=None):
    """Check hash, coverage, disjointness, sizes, histograms and the validation rule.

    With `labels`, histograms are also recomputed from the data and the label digest
    is checked.
    """
    if manifest.get(HASH_FIELD) != manifest_hash(manifest):
        raise AssertionError("Manifest hash mismatch (edited, corrupted or old format).")

    clients = manifest["clients"]
    expected = set(range(manifest["num_examples"]))
    all_indices = []

    if len(clients) != manifest["num_clients"]:
        raise AssertionError("Incorrect number of clients.")
    if sorted(clients, key=int) != [str(i) for i in range(manifest["num_clients"])]:
        raise AssertionError("Client ids must be '0'..'N-1'.")

    for client_id, client in clients.items():
        train = client["train"]
        val = client["val"]

        if set(train) & set(val):
            raise AssertionError("Training/validation overlap.")
        if len(train) != client["num_train"] or len(val) != client["num_val"]:
            raise AssertionError("Incorrect training or validation count.")
        if len(train) + len(val) < manifest["min_client_size"]:
            raise AssertionError(f"Client {client_id} is below min_client_size.")
        total = [a + b for a, b in zip(client["class_counts_train"], client["class_counts_val"])]
        if total != client["class_counts"] or sum(total) != len(train) + len(val):
            raise AssertionError("Incorrect class histogram.")
        if stratified_val_counts(client["class_counts"], manifest["val_fraction"]) \
                != client["class_counts_val"]:
            raise AssertionError(f"Client {client_id}: validation split violates the rule.")
        if labels is not None:
            lab = np.asarray(labels)
            if np.bincount(lab[train], minlength=NUM_CLASSES).tolist() != client["class_counts_train"] \
                    or np.bincount(lab[val], minlength=NUM_CLASSES).tolist() != client["class_counts_val"]:
                raise AssertionError(f"Client {client_id}: histogram does not match labels.")

        all_indices.extend(train)
        all_indices.extend(val)

    if len(all_indices) != len(set(all_indices)):
        raise AssertionError("Duplicate example assignments.")
    if set(all_indices) != expected:
        raise AssertionError("Missing or invalid example indices.")
    if manifest["leaver"]["client_id"] not in clients:
        raise AssertionError("Leaving client is not a client.")
    if labels is not None and labels_digest(labels) != manifest["labels_sha256"]:
        raise AssertionError("Labels do not match the manifest.")

    return True


def save_manifest(manifest, path, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; manifests are never silently replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    return path


def manifest_path(root, seed_set, alpha, seed):
    return Path(root) / seed_set / f"cifar10_alpha{alpha}_seed{seed}.json"


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed-set", choices=["development", "calibration", "evaluation"],
                       help="generate every alpha x seed of this set from configs/seeds.json")
    group.add_argument("--seed", type=int, help="single development manifest")
    parser.add_argument("--alpha", type=float, help="required with --seed")
    parser.add_argument("--output", type=Path, help="required with --seed")
    parser.add_argument("--root", type=Path, default=Path("outputs/partitions"))
    parser.add_argument("--overwrite", action="store_true", help="development manifests only")
    args = parser.parse_args()

    labels = load_training_labels()
    if args.seed is not None:
        if args.alpha is None or args.output is None:
            parser.error("--seed needs --alpha and --output")
        jobs = [(args.alpha, args.seed, args.output)]
    else:
        seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))
        if set(seeds["calibration"]) & set(seeds["evaluation"]):
            raise SystemExit("calibration and evaluation seeds overlap")
        if args.overwrite and args.seed_set != "development":
            raise SystemExit("--overwrite is allowed for development manifests only")
        jobs = [(a, s, manifest_path(args.root, args.seed_set, a, s))
                for a in seeds["alphas"] for s in seeds[args.seed_set]]

    print(f"{'alpha':>5} {'seed':>5} {'min_n':>6} {'max_n':>6} {'leaver':>6} "
          f"{'p_u':>6} {'tries':>5}  manifest_sha256")
    for alpha, seed, out in jobs:
        if out.exists() and not args.overwrite:
            with out.open(encoding="utf-8") as f:
                manifest = json.load(f)
            validate_partition(manifest, labels)
            status = "exists, valid"
        else:
            manifest = make_partition(labels, alpha=alpha, seed=seed)
            save_manifest(manifest, out, overwrite=args.overwrite)
            status = "written"
        sizes = [c["num_train"] + c["num_val"] for c in manifest["clients"].values()]
        print(f"{alpha:>5} {seed:>5} {min(sizes):>6} {max(sizes):>6} "
              f"{manifest['leaver']['client_id']:>6} {manifest['leaver']['p_u']:>6.3f} "
              f"{manifest['generation_attempts']:>5}  {manifest['manifest_sha256'][:16]}  {status}")


if __name__ == "__main__":
    main()
