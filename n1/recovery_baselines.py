"""ADAPTED comparison baselines for the MCGR preliminary evaluation (n1/MCGR_SPEC.md section 6).

These are adaptations of published ideas to our protocol (CNN3, D11 FedAvg recipe, T_u = 20
recovery rounds, same start states as MCGR). They are NOT exact reproductions of the papers.

  FEDOSD_STYLE  (after Pan et al., FedOSD, AAAI 2025: post-training projection that removes the
                 component of the update pointing back to the pre-unlearning model omega0 = M0).
                 Adapted: applied to each round's retained FedAvg aggregate, global (all layers),
                 starting from the PGA kappa*=2 output; FedOSD's UCE unlearning step is not used.
                     v = M0 - theta_t;  a = <Delta, v>;  if a > 0: Delta <- Delta - a v / ||v||^2
  FEDCARE_STYLE (after FedCARE, arXiv 2601.22589: recovery with frozen backbone, head-only updates
                 and a filter on the head rollback direction). Adapted: retained clients train the
                 head only (same D8.1 batches, SGD lr 0.01 m 0.9); the aggregated head update has
                 its component toward the pre-unlearning head removed; start = PGA output.
  MEMPRUNE_STYLE(after Wei et al., FedMemPrune, KDD 2026: reset parameters with small retained-data
                 gradient saliency to their initialisation, then FedAvg fine-tuning on retained
                 clients). Adapted: saliency |grad CE(M0; all retained training data)|, global
                 lowest rho = 0.4 fraction (paper's CIFAR-10 non-IID value) reset to a fresh CNN3
                 initialisation (derived seed), then T_u rounds of D11 retained-only FedAvg.
                 Paper uses Adam lr 1e-4, 3 local epochs, 30 rounds; we keep D11 for comparability.
"""

from collections import OrderedDict

import torch
import torch.nn.functional as F

from src.data import make_client_loader
from src.fedavg import fedavg_aggregate
from src.model import build_model
from src.retrain import theta_init

from n1.pga import n1_derive_seed

MEMPRUNE_RHO = 0.4


def _dot(a, b, keys):
    return sum(float((a[k].double() * b[k].double()).sum()) for k in keys)


def fedosd_style(theta_t, new_state, m0):
    keys = list(theta_t)
    d = OrderedDict((k, new_state[k] - theta_t[k]) for k in keys)
    v = OrderedDict((k, m0[k].to(theta_t[k].device) - theta_t[k]) for k in keys)
    a, n2 = _dot(d, v, keys), _dot(v, v, keys)
    removed = 0.0
    if a > 0 and n2 > 0:
        d = OrderedDict((k, d[k] - (a / n2) * v[k]) for k in keys)
        removed = a * a / n2 / max(_dot(OrderedDict((k, new_state[k] - theta_t[k]) for k in keys),
                                        OrderedDict((k, new_state[k] - theta_t[k]) for k in keys),
                                        keys), 1e-30)
    return OrderedDict((k, theta_t[k] + d[k]) for k in keys), {"a": a, "frac_removed": removed}


def head_only_round(state, t, participants, weights, dataset, manifest, fed_cfg, device):
    """One FedAvg round in which retained clients train only the head (backbone frozen)."""
    lt = fed_cfg["local_training"]
    uploads = OrderedDict()
    for cid in participants:
        model = build_model(seed=0)
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.train()
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("head."))
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lt["lr"],
                              momentum=lt["momentum"], dampening=lt["dampening"],
                              nesterov=lt["nesterov"], weight_decay=lt["weight_decay"])
        loader = make_client_loader(dataset, manifest, str(cid), "train",
                                    batch_size=lt["batch_size"], round_idx=t, device=device)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()
        uploads[cid] = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
    return fedavg_aggregate(uploads, dict(weights))


def fedcare_style_filter(theta_t, new_state, m0):
    hk = [k for k in theta_t if k.startswith("head.")]
    out = OrderedDict((k, v.clone()) for k, v in new_state.items())
    d = OrderedDict((k, new_state[k] - theta_t[k]) for k in hk)
    v = OrderedDict((k, m0[k].to(theta_t[k].device) - theta_t[k]) for k in hk)
    a, n2 = _dot(d, v, hk), _dot(v, v, hk)
    if a > 0 and n2 > 0:
        for k in hk:
            out[k] = theta_t[k] + d[k] - (a / n2) * v[k]
    for k in theta_t:                       # backbone frozen: exactly unchanged
        if not k.startswith("head."):
            out[k] = theta_t[k].clone()
    return out, {"a": a}


def memprune_reset(m0, dataset, r_idx, seed, device, rho=MEMPRUNE_RHO, bs=2000):
    """Reset the globally lowest-rho fraction of |grad CE(M0; retained train)| to a fresh init."""
    from rc1.metrics import _model  # noqa: PLC0415  (eval-mode CNN3 from a state)
    import numpy as np
    model = _model(OrderedDict((k, v.to(device)) for k, v in m0.items()), device)
    model.requires_grad_(True)
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    acc = [torch.zeros_like(p) for p in params]
    r_idx = np.asarray(r_idx, dtype=np.int64)
    from n1.mcgr import _tensors  # noqa: PLC0415
    n = len(r_idx)
    for i in range(0, n, bs):
        x, y = _tensors(dataset, r_idx[i:i + bs], device)
        loss = F.cross_entropy(model(x), y, reduction="sum") / n
        for a, g in zip(acc, torch.autograd.grad(loss, params)):
            a += g
    sal = torch.cat([a.abs().reshape(-1) for a in acc])
    k = int(rho * sal.numel())
    thr = torch.kthvalue(sal.cpu(), k).values.item() if k > 0 else -1.0
    init = theta_init(n1_derive_seed(int(seed), "n1_memprune_init"))
    out = OrderedDict()
    n_reset = 0
    for nm, a in zip(names, acc):
        mask = (a.abs() <= thr).cpu()
        n_reset += int(mask.sum())
        out[nm] = torch.where(mask, init[nm].cpu(), m0[nm].cpu())
    return out, {"rho": rho, "threshold": thr, "n_reset": n_reset, "n_params": int(sal.numel())}
