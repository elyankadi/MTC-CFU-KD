"""Evaluation for FedAvg pretraining (F4; config evaluation section, D11).

Metrics per round:
  weighted_val_acc_all_clients  pooled validation accuracy over all clients,
                                sum(correct) / sum(n_val). The decision metric
                                (config evaluation.decision_metric; used by the T_l rule).
  retained_val_acc              the same, excluding the manifest's leaving client.
  per_client_val                {client_id: {n, correct, acc, loss}} on manifest 'val' lists.
  train_loss_running            sum(sum_loss) / sum(num_examples) over the F3 local_train
                                stats of the round (sample-weighted running training loss).
  test                          test accuracy and loss: REPORT ONLY, never used to decide.
  diagnostics.per_class         per-class n, correct and loss sums (pooled validation and
                                test): REPORT ONLY; they feed no training, T_l, CFU or
                                controller decision.
Rules:
  * evaluate_round checks the config and the manifest's seed set before any evaluation;
    evaluation seeds are refused (config.check_manifest_allowed).
  * Validation uses only the manifest 'val' lists; the test set only the CIFAR-10 test
    split. Training indices are never evaluated here.
  * The input state is never modified; a private model copy is used, built without
    touching the global torch RNG. Evaluation uses no randomness at all.
  * Per-sample losses are computed in float32 and summed in float64.
  * argmax ties resolve to the lowest class index (torch.argmax behaviour).
  * Data path (F9.1): the datasets may be CPU CIFAR10Local splits (DataLoader, default)
    or src.gpu_data.DeviceSplit objects; both feed the same evaluate_loader in the same
    batch order, so the counts and sums are identical.
"""

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import check_manifest_allowed, validate_config
from src.data import leaver_id, make_client_loader
from src.gpu_data import DeviceSplit, client_val_batches, test_batches
from src.model import build_model

NUM_CLASSES = 10
REPORT_ONLY = "report_only"


def _sorted_ids(ids):
    return sorted(ids, key=int)


def _private_generator():
    """Fresh CPU generator for a DataLoader.

    Every DataLoader iterator draws its internal base seed from `loader.generator`, or
    from the global torch RNG when that is None, even with shuffle=False and
    num_workers=0. A private generator keeps evaluation from advancing the global RNG.
    The value is never used to order data (the samplers here are fixed) or to seed
    workers (num_workers=0), so a constant seed is sufficient.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    return generator


def model_from_state(state, device="cpu"):
    """Private eval-mode copy of the model; `state` is copied, never aliased or modified."""
    model = build_model(seed=0)          # init values overwritten; seed keeps global RNG untouched
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def evaluate_loader(model, loader, device="cpu", num_classes=NUM_CLASSES):
    """Counts over one loader: n, correct, loss_sum, plus per-class diagnostics.

    The model's train/eval mode is restored afterwards.
    """
    was_training = model.training
    model.eval()
    n = torch.zeros((), dtype=torch.int64, device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    # Per-class sums are accumulated on the CPU: scatter-style ops (index_add_, weighted
    # bincount) are not guaranteed deterministic on CUDA, while CPU accumulation is.
    pc_n = torch.zeros(num_classes, dtype=torch.int64)
    pc_correct = torch.zeros(num_classes, dtype=torch.int64)
    pc_loss = torch.zeros(num_classes, dtype=torch.float64)
    try:
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(images)
                losses = F.cross_entropy(logits, labels, reduction="none").to(torch.float64)
                hit = logits.argmax(dim=1) == labels
                n += labels.shape[0]
                correct += hit.sum()
                loss_sum += losses.sum()
                y_cpu, hit_cpu, loss_cpu = labels.cpu(), hit.cpu(), losses.cpu()
                pc_n += torch.bincount(y_cpu, minlength=num_classes)
                pc_correct += torch.bincount(y_cpu[hit_cpu], minlength=num_classes)
                pc_loss.index_add_(0, y_cpu, loss_cpu)
    finally:
        model.train(was_training)
    n, correct, loss = int(n.item()), int(correct.item()), float(loss_sum.item())
    if n == 0:
        raise ValueError("empty evaluation loader")
    if not math.isfinite(loss):
        raise FloatingPointError("non-finite evaluation loss")
    return {
        "n": n, "correct": correct, "loss_sum": loss,
        "per_class": {"n": pc_n.tolist(), "correct": pc_correct.tolist(),
                      "loss_sum": pc_loss.tolist()},
    }


def _summary(counts):
    return {"n": counts["n"], "correct": counts["correct"],
            "acc": counts["correct"] / counts["n"], "loss": counts["loss_sum"] / counts["n"]}


def _add_per_class(total, part):
    for key in ("n", "correct", "loss_sum"):
        total[key] = [a + b for a, b in zip(total[key], part[key])]


def client_val_metrics(state, train_dataset, manifest, cfg, device="cpu", model=None):
    """Validation metrics on every client's manifest 'val' list (all clients, leaver included)."""
    validate_config(cfg)
    check_manifest_allowed(cfg, manifest)
    if not getattr(train_dataset, "train", False):
        raise ValueError("validation splits live in the CIFAR-10 training set")
    model = model_from_state(state, device) if model is None else model
    batch = cfg["evaluation"]["batch_size"]
    leaver = leaver_id(manifest)

    per_client = {}
    per_class = {"n": [0] * NUM_CLASSES, "correct": [0] * NUM_CLASSES,
                 "loss_sum": [0.0] * NUM_CLASSES}
    tot = {"n": 0, "correct": 0, "loss_sum": 0.0}
    ret = {"n": 0, "correct": 0}
    for cid in _sorted_ids(manifest["clients"]):
        if isinstance(train_dataset, DeviceSplit):          # F9.1 GPU-resident path
            loader = client_val_batches(train_dataset, manifest, cid, batch, device=device)
        else:
            loader = make_client_loader(train_dataset, manifest, cid, "val",
                                        batch_size=batch, device=device)
            loader.generator = _private_generator()   # keep the global RNG untouched
        counts = evaluate_loader(model, loader, device)
        if counts["n"] != int(manifest["clients"][cid]["num_val"]):
            raise RuntimeError(f"client {cid}: evaluated {counts['n']} validation examples, "
                               f"manifest says {manifest['clients'][cid]['num_val']}")
        per_client[cid] = _summary(counts)
        for key in tot:
            tot[key] += counts[key]
        if cid != leaver:
            ret["n"] += counts["n"]
            ret["correct"] += counts["correct"]
        _add_per_class(per_class, counts["per_class"])

    return {
        "weighted_val_acc_all_clients": tot["correct"] / tot["n"],
        "weighted_val_loss": tot["loss_sum"] / tot["n"],
        "retained_val_acc": ret["correct"] / ret["n"],
        "val_n": tot["n"],
        "per_client_val": per_client,
        "per_class_val": per_class,
    }


def test_metrics(state, test_dataset, cfg, device="cpu", model=None):
    """CIFAR-10 test accuracy and loss. REPORT ONLY: never used for any decision."""
    validate_config(cfg)
    if getattr(test_dataset, "train", True) or len(test_dataset) != 10_000:
        raise ValueError("test_metrics needs the CIFAR-10 test split (10,000 images)")
    model = model_from_state(state, device) if model is None else model
    if isinstance(test_dataset, DeviceSplit):               # F9.1 GPU-resident path
        loader = test_batches(test_dataset, cfg["evaluation"]["batch_size"], device=device)
    else:
        loader = DataLoader(test_dataset, batch_size=cfg["evaluation"]["batch_size"],
                            shuffle=False, num_workers=0,
                            pin_memory=str(device).startswith("cuda"),
                            generator=_private_generator())
    counts = evaluate_loader(model, loader, device)
    out = _summary(counts)
    out["use"] = REPORT_ONLY
    out["per_class"] = counts["per_class"]
    return out


def train_loss_running(local_stats, manifest, round_idx):
    """sum(sum_loss) / sum(num_examples) over F3 local_train stats of one round."""
    stats = list(local_stats)
    if not stats:
        raise ValueError("no local_train stats")
    ids = [s["client_id"] for s in stats]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate client stats: {ids}")
    for s in stats:
        if s["round"] != int(round_idx):
            raise ValueError(f"stats of client {s['client_id']} are from round {s['round']}, "
                             f"not {round_idx}")
        if s["num_examples"] != int(manifest["clients"][s["client_id"]]["num_train"]):
            raise ValueError(f"client {s['client_id']}: num_examples does not match manifest")
        if not math.isfinite(s["sum_loss"]):
            raise FloatingPointError(f"client {s['client_id']}: non-finite sum_loss")
    return sum(s["sum_loss"] for s in stats) / sum(s["num_examples"] for s in stats)


def evaluate_round(state, round_idx, train_dataset, test_dataset, manifest, cfg,
                   device="cpu", local_stats=None):
    """All per-round metrics; no file I/O (logging belongs to the runner, F6)."""
    # Permission and config checks come first, before any data or model is touched.
    validate_config(cfg)
    seed_set = check_manifest_allowed(cfg, manifest)
    if int(round_idx) != round_idx or round_idx < 0:
        raise ValueError(f"round_idx must be an integer >= 0, got {round_idx!r}")
    ev = cfg["evaluation"]
    decision_key = ev["decision_metric"]
    if decision_key != "weighted_val_acc_all_clients":
        raise ValueError(f"unexpected decision metric {decision_key!r}")

    train_loss = (None if local_stats is None
                  else train_loss_running(local_stats, manifest, round_idx))
    model = model_from_state(state, device)
    val = client_val_metrics(state, train_dataset, manifest, cfg, device, model=model)
    test = None
    if round_idx % ev["test_every"] == 0:
        test = test_metrics(state, test_dataset, cfg, device, model=model)

    return {
        "round": int(round_idx),
        "seed_set": seed_set,
        decision_key: val["weighted_val_acc_all_clients"],
        "weighted_val_loss": val["weighted_val_loss"],
        "retained_val_acc": val["retained_val_acc"],
        "val_n": val["val_n"],
        "per_client_val": val["per_client_val"],
        "train_loss_running": train_loss,
        "test": None if test is None else {k: test[k] for k in ("n", "correct", "acc",
                                                                 "loss", "use")},
        "diagnostics": {
            "use": REPORT_ONLY,
            "per_class": {"val_all_clients": val["per_class_val"],
                          "test": None if test is None else test["per_class"]},
        },
    }
