"""PGA (Halimi, Kadhe, Rawat, Baracaldo, arXiv:2207.05521 v3; official code
github.com/IBM/federated-unlearning, federated_unlearning.ipynb) adapted as frozen in
n1/STAGE2_PREREGISTRATION.md section 1.3. A published method, not a new algorithm.

Unlearning step (run by the leaver u after the last learning round T = T_l):

  w_ref = (w^T - p_u * w_u^T) / (1 - p_u)       n_i-weighted mean of the other clients'
                                                round-T models (ADAPTED: the paper/code
                                                use the unweighted (N w^T - w_u^T)/(N-1))
  w <- w_ref;  SGD(lr 0.01, momentum 0.9) on  -CE(w; leaver batch)   (gradient ascent)
  clip_grad_norm_(5);  step;  if ||w - w_ref||_2 > delta: w <- w_ref + delta (w - w_ref)/||.||
  stop as soon as ||w - w_u^T||_2 > tau          (code direction; tau = kappa * d0, ADAPTED)
  at most E_u = 5 epochs, batch 128 (code value), epoch e in D8.1 order of round T_l + e

  delta_P = mean_k ||w_ref - r_k|| / 3                     (paper, App. A)
  delta_C = sqrt(mean_k ||w_ref - r_k||^2 / 3)             (code: threshold = mean d^2 / 3,
                                                            projection radius sqrt(threshold))
  r_k = theta_init(n1_derive_seed(seed, "n1_pga_random", k)), k = 1..10 (fresh CNN3 inits)

Post-training (retained-only FedAvg) is run by the caller with rc1.trajectories.retained_only.
Nothing here writes a file.
"""

import hashlib
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F

from src.data import leaver_id, make_client_loader
from src.model import build_model
from src.retrain import theta_init
from src.seeding import PURPOSES, SEED_SCHEME

LR = 0.01
MOMENTUM = 0.9
CLIP = 5.0
BATCH = 128
MAX_EPOCHS = 5
N_RANDOM = 10
RANDOM_PURPOSE = "n1_pga_random"
KAPPA_GRID = (1.5, 2.0, 3.0, 5.0)
_MASK_63 = (1 << 63) - 1


class PGAError(RuntimeError):
    """Contract error (programming or input error): never a numerical outcome."""


class PGANumericalFailure(FloatingPointError):
    """Non-finite loss or parameter in the PGA ascent: a recorded outcome of the arm."""


def _derive(seed, purpose, *parts):
    """The accepted src.seeding.derive_seed formula (SHA-256 of 'vgfu-seed-v1|seed|purpose|..')."""
    key = "|".join([SEED_SCHEME, str(int(seed)), purpose, *(str(int(p)) for p in parts)])
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "little") & _MASK_63


def n1_derive_seed(seed, purpose, *parts):
    """derive_seed for N1-only purposes. The accepted function admits only its registered
    purposes, so the identical formula is applied here; an accepted purpose is refused so
    that no N1 stream can alias an accepted one (e.g. 'init', used by Retrain-B/C)."""
    if purpose in PURPOSES or not purpose.startswith("n1_"):
        raise PGAError(f"purpose {purpose!r} is not an N1-only purpose")
    vals = (seed, *parts)
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        raise PGAError("seed and parts must be ints")
    return _derive(seed, purpose, *parts)


def _keys(state):
    return list(state.keys())


def _vec64(state, keys, device=None):
    return torch.cat([state[k].detach().to(device if device is not None else state[k].device)
                      .reshape(-1).to(torch.float64) for k in keys])


def l2(a, b):
    """||a - b||_2 over all entries (float64)."""
    if _keys(a) != _keys(b):
        raise PGAError("state keys differ")
    dev = next(iter(a.values())).device
    return float(torch.linalg.vector_norm(_vec64(a, _keys(a), dev) - _vec64(b, _keys(a), dev)))


def _check_f32(*states):
    keys = _keys(states[0])
    for s in states:
        if _keys(s) != keys:
            raise PGAError("state keys differ")
        for k, v in s.items():
            if v.dtype != torch.float32:
                raise PGAError(f"{k} is not float32")
            if not bool(torch.isfinite(v).all()):
                raise PGAError(f"{k} is not finite")


def reference_model(global_state, leaver_state, p_u):
    """Weighted 'average of the other clients': (w^T - p_u w_u^T) / (1 - p_u), float64 -> f32."""
    if not (isinstance(p_u, float) and 0.0 < p_u < 1.0):
        raise PGAError(f"p_u must be a float in (0, 1), got {p_u!r}")
    _check_f32(global_state, leaver_state)
    out = OrderedDict()
    for k in global_state:
        g = global_state[k].to(torch.float64)
        u = leaver_state[k].to(g.device, torch.float64)
        out[k] = ((g - p_u * u) / (1.0 - p_u)).to(torch.float32)
    return out


def random_distances(w_ref, seed, n=N_RANDOM):
    """||w_ref - r_k||_2 for r_k = theta_init(n1_derive_seed(seed, 'n1_pga_random', k))."""
    out = []
    for k in range(1, n + 1):
        r = theta_init(n1_derive_seed(int(seed), RANDOM_PURPOSE, k))
        out.append(l2(OrderedDict((kk, v.detach().cpu()) for kk, v in w_ref.items()), r))
    return out


def radii(distances):
    d = [float(x) for x in distances]
    if len(d) != N_RANDOM or not all(math.isfinite(x) and x > 0 for x in d):
        raise PGAError("need 10 finite positive distances")
    return {"delta_P": sum(d) / len(d) / 3.0,
            "delta_C": math.sqrt(sum(x * x for x in d) / len(d) / 3.0)}


def project_(params, ref_vec64, delta):
    """In place: project the parameter vector onto ||w - ref||_2 <= delta. Returns (norm
    before, projected?)."""
    v = torch.nn.utils.parameters_to_vector(params).detach().to(torch.float64)
    diff = v - ref_vec64
    n = float(torch.linalg.vector_norm(diff))
    if n > delta:
        new = (ref_vec64 + diff * (delta / n)).to(torch.float32)
        torch.nn.utils.vector_to_parameters(new, params)
        return n, True
    return n, False


def pga_unlearn(w_ref, w_u, dataset, manifest, t_l, delta, tau, device="cpu", lr=LR,
                momentum=MOMENTUM, clip=CLIP, batch_size=BATCH, max_epochs=MAX_EPOCHS):
    """Projected gradient ascent of the leaver's CE from w_ref. Returns (state, info).

    The returned state is a CPU OrderedDict (float32). Raises PGANumericalFailure on a
    non-finite loss or parameter (a recorded outcome), PGAError on a contract error."""
    _check_f32(w_ref, w_u)
    if not (delta > 0 and tau > 0 and math.isfinite(delta) and math.isfinite(tau)):
        raise PGAError("delta and tau must be finite and positive")
    dev = torch.device(device)
    model = build_model(seed=0)
    model.load_state_dict(w_ref, strict=True)
    model.to(dev)
    model.train()
    names = [n for n, _ in model.named_parameters()]
    if names != _keys(w_ref) or len(list(model.buffers())) != 0:
        raise PGAError("parameter order differs from the state keys, or the model has buffers")
    params = list(model.parameters())
    ref64 = _vec64(w_ref, names, dev)
    u64 = _vec64(w_u, names, dev)
    d0 = float(torch.linalg.vector_norm(ref64 - u64))
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, dampening=0.0, weight_decay=0.0,
                          nesterov=False)
    leaver = leaver_id(manifest)
    steps = proj_steps = 0
    stop, first_loss, last_loss, du = "epoch_cap", None, None, d0
    for e in range(1, max_epochs + 1):
        loader = make_client_loader(dataset, manifest, leaver, "train", batch_size=batch_size,
                                    round_idx=int(t_l) + e, device=dev)
        for images, labels in loader:
            images = images.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels, reduction="mean")
            lv = float(loss.detach())
            if not math.isfinite(lv):
                raise PGANumericalFailure(f"non-finite CE in the PGA ascent (step {steps + 1})")
            (-loss).backward()                       # gradient ASCENT on the leaver's loss
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            steps += 1
            first_loss = lv if first_loss is None else first_loss
            last_loss = lv
            with torch.no_grad():
                _, projected = project_(params, ref64, delta)
                proj_steps += int(projected)
                v = torch.nn.utils.parameters_to_vector(params).to(torch.float64)
                if not bool(torch.isfinite(v).all()):
                    raise PGANumericalFailure(f"non-finite parameter after PGA step {steps}")
                du = float(torch.linalg.vector_norm(v - u64))
            if du > tau:
                stop = "tau"
                break
        if stop == "tau":
            break
    state = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    with torch.no_grad():
        dref = float(torch.linalg.vector_norm(_vec64(state, names) - ref64.cpu()))
    info = {"d0": d0, "delta": float(delta), "tau": float(tau), "steps": steps,
            "epochs_started": e, "stop": stop, "projected_steps": proj_steps,
            "first_batch_ce": first_loss, "last_batch_ce": last_loss,
            "final_dist_ref": dref, "final_dist_leaver": du, "lr": lr, "momentum": momentum,
            "clip": clip, "batch_size": batch_size, "max_epochs": max_epochs}
    return state, info
