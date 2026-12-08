"""N2 runtime dataset/model adapter (generalises n1/v3_adapter.py; frozen files are not edited).

apply(name) must be called before any dataset, model or context is created. Supported:
  cifar10   no change (CIFAR-10, CNN3)                                  -- CFU paper dataset
  fmnist    Fashion-MNIST (V3 conversion), TwoLayerCNN, 10 classes      -- CFU paper dataset and model family
  emnist    EMNIST letters (n2/data_prep.py), TwoLayerCNN, 26 classes    -- CFU paper dataset and model family
  cifar100  CIFAR-100 (V3 conversion), CNN3 with 100 outputs            -- generalisation extension (not in CFU)

TwoLayerCNN is the CFU paper's "two-layer CNN" family (Sec. VI-A1) expressed on the pipeline's 3x32x32 input
(28x28 grey image zero-padded and replicated to 3 channels): two 5x5 conv blocks (32, 64 channels; GroupNorm,
ReLU, 2x2 max-pool) -> Linear(4096, 256) + ReLU = z -> head Linear(256, C). It keeps CNN3's f/h interface.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_APPLIED = []
SPEC = {
    "cifar10": None,
    "fmnist": {"lock": "n1/v3_data_lock.json", "classes": 10, "model": "two_layer"},
    "emnist": {"lock": "n2/data_lock.json", "classes": 26, "model": "two_layer"},
    "cifar100": {"lock": "n1/v3_data_lock.json", "classes": 100, "model": "cnn3"},
    # full official datasets, native 1x28x28 (preferred; added 4 Dec 2026)
    "fmnist_full": {"lock": "n2/data_lock.json", "classes": 10, "model": "two_layer_native", "native": True},
    "emnist_full": {"lock": "n2/data_lock.json", "classes": 26, "model": "two_layer_native", "native": True},
}
NATIVE_SHAPE = (1, 28, 28)


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def applied():
    return _APPLIED[0] if _APPLIED else None


def apply(name, root="."):
    if _APPLIED:
        raise RuntimeError(f"adapter already applied ({_APPLIED[0]})")
    if name not in SPEC:
        raise ValueError(name)
    if SPEC[name] is None:
        _APPLIED.append(name)
        return {"dataset": name, "classes": 10, "model": "cnn3"}
    sp_ = SPEC[name]
    lock = json.loads((Path(root) / sp_["lock"]).read_text("utf-8"))["datasets"][name]
    d = Path(lock["dir"])
    NC = sp_["classes"]

    import torch
    from torch import nn
    import src.data as sd
    import src.partition as sp
    from rc1 import integrity

    def verify(data_dir=d):
        rep = {}
        for fn, h in lock["files_sha256"].items():
            if _sha(Path(data_dir) / fn) != h:
                raise ValueError(f"N2 data SHA-256 mismatch for {fn}")
            rep[fn] = h
        return rep

    base = sd.CIFAR10Local

    class N2Local(base):
        def __init__(self, data_dir=d, train=True):
            import pickle
            self.data_dir, self.train = Path(data_dir), train
            fns = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
            imgs, labs = [], []
            for fn in fns:
                with (self.data_dir / fn).open("rb") as f:
                    b = pickle.load(f, encoding="bytes")
                imgs.append(b[b"data"]); labs.extend(b[b"labels"])
            self.images = np.concatenate(imgs, 0); self.labels = np.asarray(labs, dtype=np.int64)
            n = 50_000 if train else 10_000
            if self.images.shape != (n, 3072) or self.images.dtype != np.uint8:
                raise ValueError("N2: unexpected image array")
            if self.labels.max() >= NC or len(np.bincount(self.labels)) != NC:
                raise ValueError("N2: unexpected classes")

    if sp_.get("native"):
        tr = np.load(d / "train.npz")
        mean = float(tr["images"].astype(np.float64).mean() / 255.0)
        std = float((tr["images"].astype(np.float64) / 255.0).std())
        MEAN1 = torch.tensor([mean]).view(1, 1, 1)
        STD1 = torch.tensor([std]).view(1, 1, 1)

        class N2Local(base):          # noqa: F811  (native full dataset)
            shape = NATIVE_SHAPE
            norm = (mean, std)

            def __init__(self, data_dir=d, train=True):
                self.data_dir, self.train = Path(data_dir), train
                z = np.load(self.data_dir / ("train.npz" if train else "test.npz"))
                self.images = z["images"].reshape(len(z["labels"]), -1)
                self.labels = z["labels"].astype(np.int64)
                if self.images.dtype != np.uint8 or self.images.shape[1] != 784 or self.labels.max() >= NC:
                    raise ValueError("N2 native: unexpected arrays")

            def __getitem__(self, index):
                image = torch.from_numpy(self.images[index].reshape(NATIVE_SHAPE).copy()).float() / 255.0
                return (image - MEAN1) / STD1, int(self.labels[index])

        import src.gpu_data as gd
        import n1.mcgr as nm

        def preprocess_split(cpu_dataset):
            x = torch.from_numpy(cpu_dataset.images.reshape(-1, *NATIVE_SHAPE).copy()).float() / 255.0
            return (x - MEAN1) / STD1, torch.from_numpy(cpu_dataset.labels.copy())

        def _tensors(dataset, idx, device):
            idx = np.asarray(idx, dtype=np.int64)
            img = torch.from_numpy(dataset.images[idx].reshape(-1, *NATIVE_SHAPE).copy()).float() / 255.0
            x = (img - MEAN1.view(1, 1, 1, 1)) / STD1.view(1, 1, 1, 1)
            y = torch.from_numpy(np.asarray(dataset.labels)[idx].copy()).long()
            return x.to(device), y.to(device)

        def load_training_labels(data_dir=d):
            lab = np.load(Path(data_dir) / "train.npz")["labels"].astype(np.int64)
            if not np.all((lab >= 0) & (lab < NC)):
                raise ValueError("invalid labels")
            return lab
        gd.preprocess_split = preprocess_split
        nm._tensors = _tensors
        sp.load_training_labels = load_training_labels
    integrity.DATA_DIR = d
    sd.DATA_DIR = d
    sp.DATA_DIR = d
    sd.verify_cifar_files = verify
    integrity.check_data = lambda data_dir=d: verify(data_dir)
    for mod in list(sys.modules.values()):
        if getattr(mod, "CIFAR10Local", None) is base:
            mod.CIFAR10Local = N2Local

    from src import model as sm
    import src.cfu_checkpoint, src.cfu_metrics, src.cfu_round, src.contrastive, src.retrain, src.evaluate  # noqa: E401,F401
    import src.dfkd, src.calibrate, src.hard_prior  # noqa: E401,F401
    import rc1.trajectories, n1.stage2, n1.mcgr_prelim, n1.pga, n1.recovery_baselines, n1.mtc_eval  # noqa: E401,F401
    from rc1 import metrics as rm  # noqa: F401
    from n1 import mcgr, mtc_dc  # noqa: F401
    Base = sm.CNN3
    kind = sp_["model"]

    class CNN3(Base):
        def __init__(self, num_classes=NC, feature_dim=256):
            super().__init__(num_classes=NC, feature_dim=feature_dim)
            if kind == "two_layer":
                self.encoder = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=5, padding=2), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=5, padding=2), nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Flatten())
                self.projection = nn.Linear(64 * 8 * 8, feature_dim)
                self.head = nn.Linear(feature_dim, NC)
            elif kind == "two_layer_native":     # the paper's two-layer CNN on 1x28x28
                self.encoder = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=5, padding=2), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=5, padding=2), nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Flatten())
                self.projection = nn.Linear(64 * 7 * 7, feature_dim)
                self.head = nn.Linear(feature_dim, NC)
    CNN3.__name__ = "CNN3"
    CNN3.n2_kind = kind
    for mod in list(sys.modules.values()):
        if getattr(mod, "CNN3", None) is Base:
            mod.CNN3 = CNN3
    for mod in list(sys.modules.values()):
        if (getattr(mod, "__name__", "") or "").split(".")[0] in ("src", "rc1", "n1", "n2") and \
                getattr(mod, "NUM_CLASSES", None) == 10:
            mod.NUM_CLASSES = NC
    # test-split class counts (equal for FMNIST and CIFAR-100; 384/385 for EMNIST)
    te = N2Local(d, train=False)
    src.cfu_metrics.TEST_PER_CLASS = np.bincount(te.labels, minlength=NC)
    src.cfu_metrics.TEST_SIZE = len(te.labels)
    el = src.evaluate.evaluate_loader
    el.__defaults__ = tuple(NC if v == 10 else v for v in el.__defaults__)
    for cls in vars(src.dfkd).values():
        init = getattr(cls, "__init__", None)
        if isinstance(cls, type) and getattr(init, "__defaults__", None) and cls.__module__ == "src.dfkd":
            init.__defaults__ = tuple(NC if v == 10 else v for v in init.__defaults__)

    _APPLIED.append(name)
    return {"dataset": name, "dir": d.as_posix(), "classes": NC, "model": kind, "data_sha256": verify(),
            "normalization": getattr(N2Local, "norm", "cifar10_train_mean_std"), "n_train": len(N2Local(d).labels),
            "n_test": len(te.labels)}
