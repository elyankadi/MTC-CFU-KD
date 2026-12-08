"""GPU-resident CIFAR-10 splits (F9.1; candidate for decision D10).

Optional data path. The CPU Dataset + DataLoader path in src.data stays the default and
the reference; this module only changes WHERE the already-preprocessed tensors live.

Equivalence by construction:
  * preprocessing applies the same float32 operations as CIFAR10Local.__getitem__
    (uint8 -> float32, / 255, then (x - MEAN) / STD) to the whole split on the CPU, and
    the result is checked against the Dataset's own items before it is copied to the GPU;
  * training batches use exactly the D8.1 indices (src.data.batch_permutation applied to
    the client's manifest 'train' list), validation batches the manifest 'val' order, test
    batches index order; consecutive slices, last smaller batch kept;
  * model, optimizer, loss, aggregation and evaluation code are shared with the DataLoader
    path (src.client.local_train and src.evaluate.evaluate_loader consume these batches
    unchanged).
F9 showed bit-identical client weights and evaluation counts on six rounds; F9.1 tests
and the F9.1 driver re-check this inside the real runner.
"""

import torch

from src.data import MEAN, STD, CIFAR10Local, batch_permutation


class PreprocessingMismatch(RuntimeError):
    pass


def preprocess_split(cpu_dataset):
    """(images float32 [N,3,32,32], labels int64 [N]) on the CPU, as __getitem__ makes them."""
    x = torch.from_numpy(cpu_dataset.images.reshape(-1, 3, 32, 32).copy()).float() / 255.0
    x = (x - MEAN) / STD
    return x, torch.from_numpy(cpu_dataset.labels.copy())


def check_items(cpu_dataset, x, y, step=1):
    """Compare every `step`-th item (and the last) with the Dataset's own item, exactly."""
    n = len(cpu_dataset)
    positions = list(range(0, n, step))
    if positions[-1] != n - 1:
        positions.append(n - 1)
    for i in positions:
        img, lab = cpu_dataset[i]
        if not torch.equal(img, x[i]) or lab != int(y[i]):
            raise PreprocessingMismatch(f"item {i}: GPU-path preprocessing differs from "
                                        "CIFAR10Local.__getitem__")
    return len(positions)


class DeviceSplit:
    """One CIFAR-10 split held on a CUDA device, served in fixed-order batches."""

    def __init__(self, cpu_dataset, device="cuda", check_step=50):
        if not isinstance(cpu_dataset, CIFAR10Local):
            raise TypeError("DeviceSplit is built from a src.data.CIFAR10Local split")
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("the GPU-resident data path requires a CUDA device")
        x, y = preprocess_split(cpu_dataset)
        self.items_checked = check_items(cpu_dataset, x, y, check_step)
        self.train = cpu_dataset.train
        self.labels = cpu_dataset.labels          # same numpy array as the CPU split
        self.images = x.to(dev)
        self.targets = y.to(dev)
        self.device = self.images.device
        self.nbytes = (self.images.numel() * self.images.element_size()
                       + self.targets.numel() * self.targets.element_size())

    def __len__(self):
        return int(self.targets.shape[0])

    def batches(self, positions, batch_size):
        """Yield (images, labels) for dataset positions in the given order."""
        if torch.is_tensor(positions):
            idx = positions.to(dtype=torch.int64, device=self.device)
        else:
            idx = torch.tensor(list(positions), dtype=torch.int64, device=self.device)
        for s in range(0, idx.numel(), batch_size):
            b = idx[s:s + batch_size]
            yield self.images.index_select(0, b), self.targets.index_select(0, b)


def _check_device(split, device):
    if torch.device(device).type != "cuda" or split.device.type != "cuda":
        raise ValueError("GPU-resident batches need device='cuda'")


def client_train_batches(split, manifest, client_id, round_idx, batch_size, device="cuda"):
    """D8.1 order: position k is manifest train index train[perm[k]]."""
    _check_device(split, device)
    key = str(client_id)
    train = torch.tensor(manifest["clients"][key]["train"], dtype=torch.int64)
    order = train[batch_permutation(manifest, key, round_idx)]
    return split.batches(order, batch_size)


def client_val_batches(split, manifest, client_id, batch_size, device="cuda"):
    _check_device(split, device)
    return split.batches(manifest["clients"][str(client_id)]["val"], batch_size)


def test_batches(split, batch_size, device="cuda"):
    _check_device(split, device)
    return split.batches(range(len(split)), batch_size)
