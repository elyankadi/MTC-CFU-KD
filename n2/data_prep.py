"""N2 dataset preparation (CPU).  python -m n2.data_prep emnist <raw_dir> <out_dir>

EMNIST "letters" (the split named in the CFU paper, Sec. VI-A1; 26 classes, labels 1..26 -> 0..25).
The CFU paper's "37 classes" matches no EMNIST split; this deviation is documented in
38_publication_extension/01_CFU_paper_audit_and_implementation_comparison.md.

To reuse the accepted pipeline unchanged (50,000 train / 10,000 test arrays in the CIFAR-10 Python-batch layout),
a stratified subsample is drawn with a fixed generator (numpy default_rng(0)): 50,000 of the 124,800 official
training images (1,923 or 1,924 per class) and 10,000 of the 20,800 official test images (384 or 385 per class).
Images are transposed to upright orientation (EMNIST is stored transposed), zero-padded 28 -> 32 and replicated
to 3 channels, as for Fashion-MNIST in V3. A lock file records every SHA-256.
"""
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from n1.v3_prepare import write_batches, sha

LOCK = Path("n2/data_lock.json")


def _idx(raw):
    magic = int.from_bytes(raw[:4], "big")
    nd = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)


def _alloc(total, n_classes):
    base, extra = divmod(total, n_classes)
    return [base + (1 if c < extra else 0) for c in range(n_classes)]


def emnist(raw_dir, out):
    z = zipfile.ZipFile(Path(raw_dir) / "gzip.zip")
    names = {n.split("/")[-1]: n for n in z.namelist()}

    def load(stem):
        return _idx(gzip.decompress(z.read(names[f"emnist-letters-{stem}.gz"])))
    Xtr, Ytr = load("train-images-idx3-ubyte"), load("train-labels-idx1-ubyte").astype(np.int64) - 1
    Xte, Yte = load("test-images-idx3-ubyte"), load("test-labels-idx1-ubyte").astype(np.int64) - 1
    assert Xtr.shape == (124800, 28, 28) and Xte.shape == (20800, 28, 28)
    assert Ytr.min() == 0 and Ytr.max() == 25 and np.all(np.bincount(Ytr) == 4800) and np.all(np.bincount(Yte) == 800)
    rng = np.random.default_rng(0)
    ktr = np.sort(np.concatenate([np.flatnonzero(Ytr == c)[rng.permutation(4800)[:n]]
                                  for c, n in enumerate(_alloc(50000, 26))]))
    kte = np.sort(np.concatenate([np.flatnonzero(Yte == c)[rng.permutation(800)[:n]]
                                  for c, n in enumerate(_alloc(10000, 26))]))

    def conv(x):
        x = np.ascontiguousarray(x.transpose(0, 2, 1))                 # upright
        x = np.pad(x, ((0, 0), (2, 2), (2, 2)))
        return np.repeat(x[:, None], 3, axis=1).reshape(len(x), 3072).astype(np.uint8)
    files = write_batches(Path(out), conv(Xtr[ktr]), Ytr[ktr], conv(Xte[kte]), Yte[kte])
    return files, {"train_kept_sha256": hashlib.sha256(ktr.astype(np.int64).tobytes()).hexdigest(),
                   "test_kept_sha256": hashlib.sha256(kte.astype(np.int64).tobytes()).hexdigest(),
                   "train_per_class": _alloc(50000, 26), "test_per_class": _alloc(10000, 26)}


def main(argv):
    name, raw, out = argv
    lock = json.loads(LOCK.read_text("utf-8")) if LOCK.exists() else {"datasets": {}}
    if name in lock["datasets"]:
        raise PermissionError(f"{name} already prepared and locked")
    files, extra = {"emnist": emnist}[name](raw, out)
    lock["datasets"][name] = {"dir": Path(out).resolve().as_posix(), "files_sha256": files,
                              "raw_sha256": {"gzip.zip": sha(Path(raw) / "gzip.zip")}, **extra}
    LOCK.write_text(json.dumps(lock, indent=1), "utf-8")
    print(json.dumps(lock["datasets"][name], indent=1)[:1500])




# ---- full official datasets in native shape (added 4 Dec 2026, preferred over the subsampled CIFAR layout) ----
def _npz(out, Xtr, Ytr, Xte, Yte, meta):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    for nm, X, Y in (("train", Xtr, Ytr), ("test", Xte, Yte)):
        np.savez(out / f"{nm}.npz", images=np.ascontiguousarray(X, dtype=np.uint8), labels=np.asarray(Y, np.int64))
    return {p.name: sha(p) for p in sorted(out.iterdir())}, meta


def fmnist_full(raw_dir, out):
    """Official Fashion-MNIST: 60,000 train / 10,000 test, 1x28x28 (torchvision raw idx files)."""
    r = Path(raw_dir) / "FashionMNIST" / "raw"
    rd = lambda n: _idx((r / n).read_bytes())  # noqa: E731
    Xtr, Ytr = rd("train-images-idx3-ubyte"), rd("train-labels-idx1-ubyte").astype(np.int64)
    Xte, Yte = rd("t10k-images-idx3-ubyte"), rd("t10k-labels-idx1-ubyte").astype(np.int64)
    assert Xtr.shape == (60000, 28, 28) and Xte.shape == (10000, 28, 28)
    files, meta = _npz(out, Xtr, Ytr, Xte, Yte, {"train_per_class": np.bincount(Ytr).tolist(),
                                                 "test_per_class": np.bincount(Yte).tolist()})
    meta["raw_sha256"] = {n: sha(r / n) for n in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                                   "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}
    return files, meta


def emnist_full(raw_dir, out):
    """Official EMNIST letters: 124,800 train / 20,800 test, 26 classes, 1x28x28, upright."""
    z = zipfile.ZipFile(Path(raw_dir) / "gzip.zip")
    names = {n.split("/")[-1]: n for n in z.namelist()}
    load = lambda stem: _idx(gzip.decompress(z.read(names[f"emnist-letters-{stem}.gz"])))  # noqa: E731
    Xtr, Ytr = load("train-images-idx3-ubyte"), load("train-labels-idx1-ubyte").astype(np.int64) - 1
    Xte, Yte = load("test-images-idx3-ubyte"), load("test-labels-idx1-ubyte").astype(np.int64) - 1
    assert Xtr.shape == (124800, 28, 28) and Xte.shape == (20800, 28, 28) and Ytr.max() == 25
    up = lambda x: np.ascontiguousarray(x.transpose(0, 2, 1))  # noqa: E731
    files, meta = _npz(out, up(Xtr), Ytr, up(Xte), Yte, {"train_per_class": np.bincount(Ytr).tolist(),
                                                         "test_per_class": np.bincount(Yte).tolist()})
    meta["raw_sha256"] = {"gzip.zip": sha(Path(raw_dir) / "gzip.zip")}
    return files, meta


def main_full(name, raw, out):
    lock = json.loads(LOCK.read_text("utf-8"))
    if name in lock["datasets"]:
        raise PermissionError(f"{name} already prepared and locked")
    files, meta = {"fmnist_full": fmnist_full, "emnist_full": emnist_full}[name](raw, out)
    lock["datasets"][name] = {"dir": Path(out).resolve().as_posix(), "files_sha256": files, "format": "npz_native",
                              **meta}
    LOCK.write_text(json.dumps(lock, indent=1), "utf-8")
    print(name, {k: v for k, v in lock["datasets"][name].items() if k != "train_per_class"})


if __name__ == "__main__":
    (main_full if sys.argv[1].endswith("_full") else lambda *a: main(list(a)))(*sys.argv[1:])
