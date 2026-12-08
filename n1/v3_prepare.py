"""V3 data preparation (n1/V3_PILOT_ADDENDUM.md §A). CPU only; never overwrites.

    python -m n1.v3_prepare <raw_root> <out_root>

Reads the torchvision downloads (MD5-verified by torchvision at download time; re-verified here with torchvision's
own check_integrity) and writes CIFAR-10-layout Python batches:
  <out_root>/fmnist-batches-py     50,000 train (5,000 per class, rng(0) per-class permutation), 10,000 test;
                                   28x28 zero-padded to 32x32, replicated to 3 channels
  <out_root>/cifar100-batches-py   50,000 train / 10,000 test, fine labels 0..99
and n1/v3_data_lock.json with SHA-256 of every raw archive and every written file.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

LOCK = Path("n1/v3_data_lock.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_batches(out, x_tr, y_tr, x_te, y_te):
    out.mkdir(parents=True, exist_ok=False)
    assert x_tr.shape == (50000, 3072) and x_tr.dtype == np.uint8 and x_te.shape == (10000, 3072)
    for i in range(5):
        sl = slice(i * 10000, (i + 1) * 10000)
        with open(out / f"data_batch_{i + 1}", "wb") as f:
            pickle.dump({b"data": x_tr[sl], b"labels": [int(v) for v in y_tr[sl]]}, f)
    with open(out / "test_batch", "wb") as f:
        pickle.dump({b"data": x_te, b"labels": [int(v) for v in y_te]}, f)
    return {p.name: sha(p) for p in sorted(out.iterdir())}


def fmnist(raw, out):
    import torchvision
    tr = torchvision.datasets.FashionMNIST(raw, train=True, download=False)
    te = torchvision.datasets.FashionMNIST(raw, train=False, download=False)
    assert tr._check_exists() and te._check_exists()
    X, Y = tr.data.numpy(), tr.targets.numpy()
    rng = np.random.default_rng(0)
    keep = np.concatenate([np.flatnonzero(Y == c)[rng.permutation(6000)[:5000]] for c in range(10)])
    keep.sort()

    def conv(x):
        x = np.pad(x, ((0, 0), (2, 2), (2, 2)))                       # 28 -> 32, zero padding
        return np.repeat(x[:, None], 3, axis=1).reshape(len(x), 3072).astype(np.uint8)
    files = write_batches(out, conv(X[keep]), Y[keep], conv(te.data.numpy()), te.targets.numpy())
    return files, {"train_kept_indices_sha256": hashlib.sha256(keep.astype(np.int64).tobytes()).hexdigest()}


def cifar100(raw, out):
    import torchvision
    from torchvision.datasets.utils import check_integrity
    tr = torchvision.datasets.CIFAR100(raw, train=True, download=False)
    te = torchvision.datasets.CIFAR100(raw, train=False, download=False)
    for fn, md5 in tr.train_list + tr.test_list:
        assert check_integrity(str(Path(raw) / tr.base_folder / fn), md5), fn
    conv = lambda d: np.ascontiguousarray(d.transpose(0, 3, 1, 2)).reshape(len(d), 3072).astype(np.uint8)  # noqa: E731
    files = write_batches(out, conv(tr.data), np.asarray(tr.targets), conv(te.data), np.asarray(te.targets))
    return files, {}


def main(raw_root, out_root):
    if LOCK.exists():
        raise PermissionError(f"{LOCK} exists; never changed")
    raw_root, out_root = Path(raw_root), Path(out_root)
    lock = {"schema": 1, "kind": "n1_v3_data_lock", "datasets": {}}
    for name, fn, raw, outd in (("fmnist", fmnist, raw_root / "raw_fmnist", out_root / "fmnist-batches-py"),
                                ("cifar100", cifar100, raw_root / "raw_cifar100", out_root / "cifar100-batches-py")):
        files, extra = fn(str(raw), outd)
        raws = {p.relative_to(raw).as_posix(): sha(p) for p in sorted(raw.rglob("*")) if p.is_file()}
        lock["datasets"][name] = {"dir": outd.as_posix(), "files_sha256": files, "raw_sha256": raws, **extra}
        print(name, "written", outd)
    LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True), "utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
