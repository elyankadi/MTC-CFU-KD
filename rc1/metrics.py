"""RC-1 accuracy evaluator and the ToW metric (DR-3'). Accuracy level only.

No membership quantity (S, MSR, AUC_V, TE, UF) is computed anywhere in RC-1.

Evaluation sets of a manifest (indices into CIFAR-10 train unless stated):
    u_train   the leaver's `train` list                         (D_u; ACC_u, every variant)
    r_train   the pooled `train` lists of the 9 retained clients (ACC_r, ToW-A, primary)
    r_val     the pooled `val` lists of the 9 retained clients   (ACC_r, ToW-B, R3)
    u_val     the leaver's `val` list                           (reported only)
    test      the CIFAR-10 test set                             (ACC_r, ToW-C, reported)
Counts use the accepted src.evaluate.evaluate_loader over a fixed-order loader with a private
generator (the global RNG is untouched). Accuracies are pooled top-1 fractions.

ToW (Eq. 3 / Eq. 35, accuracies as fractions):
    ToW = (1 - |ACC_u - ACC_u*|) * (1 - |ACC_r - ACC_r*|)
Check against Table I (CIFAR-10, alpha 0.5): CFU 0.9892, CFU_W 0.8939.
"""

import math
from collections import OrderedDict

import torch
from torch.utils.data import DataLoader, Subset

from src.data import leaver_id, retained_client_ids
from src.evaluate import evaluate_loader
from src.model import CNN3

SETS = ("u_train", "r_train", "r_val", "u_val", "test")
VARIANTS = {"A": "r_train", "B": "r_val", "C": "test"}
EVAL_BATCH = 1000


class MetricsError(ValueError):
    pass


def eval_indices(manifest):
    """{set name: list of indices} (test is None: the whole test split)."""
    leaver = str(leaver_id(manifest))
    retained = [str(c) for c in retained_client_ids(manifest)]
    clients = manifest["clients"]
    out = OrderedDict()
    out["u_train"] = list(clients[leaver]["train"])
    out["r_train"] = [i for c in retained for i in clients[c]["train"]]
    out["r_val"] = [i for c in retained for i in clients[c]["val"]]
    out["u_val"] = list(clients[leaver]["val"])
    out["test"] = None
    if set(out["u_train"]) & set(out["r_train"]):
        raise MetricsError("leaver and retained training lists overlap")
    if (set(out["u_train"]) | set(out["r_train"])) & (set(out["r_val"]) | set(out["u_val"])):
        raise MetricsError("training and validation lists overlap")
    return out


def _model(state, device):
    with torch.random.fork_rng(devices=[]):
        model = CNN3(num_classes=10, feature_dim=256)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _loader(dataset, indices, batch_size, device):
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    ds = dataset if indices is None else Subset(dataset, list(indices))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0,
                      pin_memory=torch.device(device).type == "cuda", generator=g)


def evaluate_state(state, train_dataset, test_dataset, manifest, device="cpu",
                   batch_size=EVAL_BATCH):
    """{set: {"n", "correct", "acc"}} for every set in SETS."""
    for k, v in state.items():
        if not bool(torch.isfinite(v).all()):
            raise MetricsError(f"state entry {k} is not finite")
    model = _model(state, device)
    idx = eval_indices(manifest)
    out = OrderedDict()
    for name in SETS:
        ds = test_dataset if name == "test" else train_dataset
        indices = idx[name]
        if indices is not None and len(indices) == 0:
            out[name] = {"n": 0, "correct": 0, "acc": None}
            continue
        c = evaluate_loader(model, _loader(ds, indices, batch_size, device), device)
        expected = len(ds) if indices is None else len(indices)
        if c["n"] != expected:
            raise MetricsError(f"{name}: evaluated {c['n']} examples, expected {expected}")
        out[name] = {"n": c["n"], "correct": c["correct"], "acc": c["correct"] / c["n"]}
    return out


def _frac(name, x):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) \
            or not 0.0 <= x <= 1.0:
        raise MetricsError(f"{name} must be a fraction in [0, 1], got {x!r}")
    return float(x)


def tow(acc_u, acc_r, acc_u_ref, acc_r_ref):
    """Eq. 35 with fractions."""
    a, b = _frac("acc_u", acc_u), _frac("acc_r", acc_r)
    a0, b0 = _frac("acc_u_ref", acc_u_ref), _frac("acc_r_ref", acc_r_ref)
    return (1.0 - abs(a - a0)) * (1.0 - abs(b - b0))


def tow_variant(ev, ev_ref, variant):
    """ToW-A/B/C of evaluation `ev` against reference `ev_ref` (both from evaluate_state)."""
    r_set = VARIANTS[variant]
    return tow(ev["u_train"]["acc"], ev[r_set]["acc"], ev_ref["u_train"]["acc"],
               ev_ref[r_set]["acc"])


def table_i_check():
    """(CFU, CFU_W) ToW from the paper's Table I values; expected 0.9892 and 0.8939."""
    return (tow(0.6214, 0.6823, 0.6299, 0.6846), tow(0.7266, 0.6742, 0.6299, 0.6846))
