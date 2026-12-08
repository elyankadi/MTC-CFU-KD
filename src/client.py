"""Local client training for FedAvg pretraining (F3; config local_training section, D11).

One call = one client, one round:
  * a private copy of the global model is built and loaded; the caller's state is
    never modified, and the returned state shares no storage with it;
  * exactly cfg epochs (= 1, frozen) over the client's manifest 'train' list, in the
    D8.1 order for (round, client), batches of 64, last partial batch kept;
  * a fresh SGD optimizer (lr 0.01, momentum 0.9, dampening 0, no Nesterov, weight
    decay 0) is created on every call, so no momentum carries across rounds;
  * mean cross-entropy per batch, float32, no AMP, no clipping, no augmentation (D7).
Determinism: the caller runs src.env.configure_determinism() once per process. The
result then depends only on (global_state, manifest, client_id, round_idx, cfg, device).

Data path (F9.1): `dataset` is either the CPU CIFAR10Local split (DataLoader path, the
default and reference) or a src.gpu_data.DeviceSplit (GPU-resident path). Only the source
of the batches differs; the batches, their order and the training loop are identical.
"""

import math
import time

import torch
import torch.nn.functional as F

from src.config import validate_config
from src.data import make_client_loader
from src.gpu_data import DeviceSplit, client_train_batches
from src.model import build_model


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def make_local_optimizer(model, lt):
    """Fresh SGD exactly as frozen in the config's local_training section."""
    return torch.optim.SGD(
        model.parameters(),
        lr=lt["lr"],
        momentum=lt["momentum"],
        dampening=lt["dampening"],
        weight_decay=lt["weight_decay"],
        nesterov=lt["nesterov"],
    )


def local_train(global_state, dataset, manifest, client_id, round_idx, cfg, device="cpu"):
    """Train a copy of the global model on one client for one round.

    Returns (state, stats):
      state  OrderedDict of float32 tensors on `device`, new storage, same keys as
             global_state; input to src.fedavg.fedavg_aggregate.
      stats  {"client_id", "round", "num_examples", "num_batches", "sum_loss",
              "mean_loss", "seconds"}; num_examples equals the manifest's num_train
             (the FedAvg weight); sum_loss is the sum over batches of
             mean-batch-loss x batch-size, so mean_loss = sum_loss / num_examples is
             the sample-weighted running training loss.
    """
    validate_config(cfg)
    lt = cfg["local_training"]
    if lt["epochs"] != 1:
        raise ValueError("D8.1 defines one batch order per (round, client); epochs must be 1")
    client_key = str(client_id)
    expected_n = int(manifest["clients"][client_key]["num_train"])

    # The init values are overwritten by load_state_dict; a fixed seed is passed only so
    # that building the copy never touches the global torch RNG.
    model = build_model(seed=0)
    model.load_state_dict(global_state, strict=True)
    model.to(device)
    model.train()
    optimizer = make_local_optimizer(model, lt)

    if isinstance(dataset, DeviceSplit):
        loader = client_train_batches(dataset, manifest, client_key, round_idx,
                                      lt["batch_size"], device=device)
    else:
        loader = make_client_loader(dataset, manifest, client_key, "train",
                                    batch_size=lt["batch_size"], round_idx=round_idx,
                                    device=device)

    _sync(device)
    start = time.perf_counter()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    num_examples = 0
    num_batches = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels, reduction="mean")
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach().to(torch.float64) * labels.shape[0]
        num_examples += int(labels.shape[0])
        num_batches += 1
    _sync(device)
    seconds = time.perf_counter() - start

    if num_examples != expected_n:
        raise RuntimeError(f"client {client_key}: trained on {num_examples} examples, "
                           f"manifest says {expected_n}")
    if num_batches != math.ceil(expected_n / lt["batch_size"]):
        raise RuntimeError(f"client {client_key}: {num_batches} batches, expected "
                           f"{math.ceil(expected_n / lt['batch_size'])}")
    sum_loss = float(loss_sum.item())
    if not math.isfinite(sum_loss):
        raise FloatingPointError(f"non-finite training loss: client {client_key}, "
                                 f"round {round_idx}")

    state = type(model.state_dict())(
        (k, v.detach().clone()) for k, v in model.state_dict().items())
    stats = {
        "client_id": client_key,
        "round": int(round_idx),
        "num_examples": num_examples,
        "num_batches": num_batches,
        "sum_loss": sum_loss,
        "mean_loss": sum_loss / num_examples,
        "seconds": seconds,
    }
    return state, stats
