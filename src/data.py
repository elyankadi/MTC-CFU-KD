"""CIFAR-10 loading and manifest-based federated client datasets.

Preprocessing: uint8 pixels / 255, then per-channel normalization with the CIFAR-10
training-set mean and std. No data augmentation anywhere (decision D7): not in original
training, marking, CFU, retraining or retained-only fine-tuning, and never in
evaluation, marker or probe passes.

Batch order (correction C3, amendment D8.1): the training order of client i in round t
(t >= 1) is the explicit permutation

    torch.randperm(num_train_i, generator=g),  g = fresh CPU torch.Generator seeded with
                                               derive_seed(seed, 'batch_order', t, i)

applied to the client's manifest 'train' list. The loader yields exactly that order
(FixedOrderSampler, no shuffle, no loader generator), in consecutive batches with the
last, smaller batch kept. The order depends on nothing else: not the DataLoader's
internals, not the global RNG, not earlier rounds. A resumed run therefore reproduces an
uninterrupted one, and clients and rounds never share an order.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from src.partition import validate_partition
from src.seeding import derive_seed

DATA_DIR = Path("data/cifar-10-batches-py")
AUGMENTATION = False  # decision D7; there is deliberately no transform argument

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

# MD5 values checked by torchvision's CIFAR10 class (torchvision/datasets/cifar.py).
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
FILE_MD5 = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
    "batches.meta": "5ff9c542aee3614f3951f8cda6e48888",
}


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_cifar_files(data_dir=DATA_DIR):
    """Check every extracted file against its published MD5 (correction C8)."""
    report = {}
    for name, expected in FILE_MD5.items():
        path = Path(data_dir) / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing CIFAR-10 file: {path}")
        got = _md5(path)
        if got != expected:
            raise ValueError(f"MD5 mismatch for {name}: got {got}, expected {expected}")
        report[name] = got
    return report


class CIFAR10Local(Dataset):
    """Load the official extracted CIFAR-10 Python batches."""

    def __init__(self, data_dir=DATA_DIR, train=True):
        import pickle

        self.data_dir = Path(data_dir)
        self.train = train

        filenames = ([f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"])

        images = []
        labels = []

        for filename in filenames:
            with (self.data_dir / filename).open("rb") as file:
                batch = pickle.load(file, encoding="bytes")
            images.append(batch[b"data"])
            labels.extend(batch[b"labels"])

        self.images = np.concatenate(images, axis=0)
        self.labels = np.asarray(labels, dtype=np.int64)

        expected = 50_000 if train else 10_000
        if len(self.labels) != expected:
            raise ValueError(f"Expected {expected} examples, got {len(self.labels)}.")
        if self.images.shape != (expected, 3072) or self.images.dtype != np.uint8:
            raise ValueError("Unexpected CIFAR-10 image shape or dtype.")
        if self.labels.min() < 0 or self.labels.max() > 9:
            raise ValueError("Labels outside 0..9.")
        per_class = 5_000 if train else 1_000
        counts = np.bincount(self.labels, minlength=10)
        if not np.all(counts == per_class):
            raise ValueError(f"Class counts are not {per_class} each: {counts.tolist()}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index].reshape(3, 32, 32)

        # Convert uint8 pixels to normalized float32 tensors. No augmentation (D7).
        image = torch.from_numpy(image.copy()).float() / 255.0
        image = (image - MEAN) / STD

        return image, int(self.labels[index])


def load_manifest(path):
    """Load a saved client partition manifest and check its hash and structure."""
    import json

    with Path(path).open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    validate_partition(manifest)

    if manifest["dataset"] != "CIFAR-10":
        raise ValueError("Unexpected dataset in manifest.")

    return manifest


def verify_manifest_dataset(manifest, dataset):
    """Ensure manifest indices refer to this exact label ordering and histograms."""
    if not dataset.train:
        raise ValueError("Manifest must use CIFAR-10 training data.")
    if len(dataset) != manifest["num_examples"]:
        raise ValueError("Dataset length does not match manifest.")
    try:
        validate_partition(manifest, dataset.labels)  # digest + recomputed histograms
    except AssertionError as exc:
        raise ValueError(f"Dataset does not match the partition manifest: {exc}") from exc
    return True


def get_client_subset(dataset, manifest, client_id, split="train"):
    """Return only one client's train or validation examples."""
    if not dataset.train:
        raise ValueError("Client subsets require training dataset.")
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'.")

    client_id = str(client_id)
    if client_id not in manifest["clients"]:
        raise KeyError(f"Unknown client: {client_id}")

    return Subset(dataset, manifest["clients"][client_id][split])


def leaver_id(manifest):
    return manifest["leaver"]["client_id"]


def retained_client_ids(manifest):
    """All clients except the leaving one, in increasing id order."""
    return [c for c in sorted(manifest["clients"], key=int) if c != leaver_id(manifest)]


def batch_order_seed(manifest, client_id, round_idx, seed=None):
    base = manifest["seed"] if seed is None else seed
    return derive_seed(int(base), "batch_order", int(round_idx), int(client_id))


def batch_permutation(manifest, client_id, round_idx, seed=None):
    """Training order of `client_id` in round `round_idx` (D8.1).

    Returns a CPU int64 tensor holding a permutation of range(num_train): position k of
    the round's order is the client's local training example perm[k], i.e. CIFAR-10
    index manifest['clients'][client]['train'][perm[k]].
    """
    client_key = str(client_id)
    if client_key not in manifest["clients"]:
        raise KeyError(f"Unknown client: {client_id}")
    if round_idx is None or int(round_idx) != round_idx or int(round_idx) < 1:
        raise ValueError(f"round_idx must be an integer >= 1, got {round_idx!r}")
    n = int(manifest["clients"][client_key]["num_train"])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(batch_order_seed(manifest, client_id, round_idx, seed))
    return torch.randperm(n, generator=generator)


class FixedOrderSampler(Sampler):
    """Yields a fixed list of positions, identically on every iteration."""

    def __init__(self, order):
        super().__init__()
        self.order = tuple(int(i) for i in order)

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


def make_client_loader(
    dataset,
    manifest,
    client_id,
    split="train",
    batch_size=64,
    seed=None,
    round_idx=None,
    device="cpu",
):
    """Build a deterministic client DataLoader.

    Training loaders need `round_idx` and yield exactly
    batch_permutation(manifest, client_id, round_idx, seed) (D8.1), with `seed`
    defaulting to the manifest seed. Validation loaders yield manifest order.
    """
    subset = get_client_subset(dataset, manifest, client_id, split)
    if split == "train":
        if round_idx is None:
            raise ValueError("training loaders need round_idx (per-round batch order)")
        order = batch_permutation(manifest, client_id, round_idx, seed).tolist()
    else:
        order = range(len(subset))

    return DataLoader(
        subset,
        batch_size=batch_size,
        sampler=FixedOrderSampler(order),
        shuffle=False,
        drop_last=False,
        num_workers=0,  # Windows-safe; also keeps the order independent of workers.
        pin_memory=(str(device).startswith("cuda")),
    )
