"""CFU server-side calibration of the global classifier head (F10.3).

Paper: Jiang et al., IEEE TMC, DOI 10.1109/TMC.2026.3725778, Eqs. 12-13 and Alg. 1
lines 22-27. Plan items C25-C30. Development configuration only.

For the FedAvg aggregate omega_g^t (state_pre) of unlearning round t:

    y ~ p_used (the F10.2 hard-class prior; +KL in development),  eps ~ N(0, I)
    z_r = G_r(eps | y),  z_u = G_u(eps | y)       same eps and y for both terms (H1)
    L_cal = (1 - gamma) * CE(h(z_r), y) - gamma * CE(h(z_u), y),   h(z) = z W^T + b

Only the global classifier head (head.weight, head.bias) is updated. The feature
extractor is not part of the computation (the generated z enter the head directly), and
the generators are only called, under no_grad. Minimising L_cal lowers CE on generated
retained features and RAISES CE on generated leaver features (gradient ascent): the
objective is unbounded below. Safeguards (plan C28): a fixed number of steps, a fixed
learning rate, total-L2 gradient clipping, head-norm logging, and a finite check of the
loss, the generated features and the gradients at every step before the update. With
plain SGD the head moves at most steps * lr * clip_max_norm in L2 norm; this is checked.

PROVISIONAL, development only (not stated in the paper): gamma 0.5, SGD lr 0.001,
momentum 0, weight decay 0, 50 steps, batch 128, clip 5.0 (read from configs/cfu_dev.json),
and H1-H8 of the F10.3 proposal (shared eps and y, fresh draws every step, a 1,024-pair
probe batch, clip_grad_norm_(foreach=False), a report-only runaway flag at head-norm ratio
2.0, a functional head, refusal of unimplemented alternatives).

Interpretation: the diagnostics describe the optimisation of Eq. 13 on generator outputs.
They are not evidence of unlearning (see INTERPRETATION). Nothing here asserts that the
objective decreased; that is checked only by the bounded development fixture.

Randomness: calibration draws come from the CPU stream (seed, "generator", t, 2, 3)
reserved in F10.2, the probe batch from (seed, "generator", t, 2, 4). No nn.Module is
built and torch.manual_seed is never called, so no global RNG (Python, NumPy, torch CPU,
torch CUDA) is touched.
"""

import math
import time
from collections import OrderedDict

import torch
import torch.nn.functional as F

from src.cfu_config import check_seed_allowed, cfu_config_sha256, validate_cfu_config, value
from src.checkpoint import weights_sha256
from src.dfkd import (GROUP_SHARED, PURPOSE_CALIBRATION, PURPOSE_DIAGNOSTIC,
                      check_generator_pair, cpu_generator, stream_seed)
from src.hard_prior import SUM_TOL

HEAD_KEYS = ("head.weight", "head.bias")
NUM_CLASSES = 10
FEATURE_DIM = 256
PROBE_SAMPLES = 1024           # H3, provisional: fixed probe batch, measurement only
PURPOSE_PROBE = PURPOSE_DIAGNOSTIC   # probe stream (t, 2, 4); group 2 purpose 4 unused before
RUNAWAY_RATIO = 2.0            # H5, provisional: report-only flag, never stops calibration
BOUND_REL_TOL = 1e-5           # float32 slack on the steps * lr * max_norm movement bound
INTERPRETATION = (
    "Calibration diagnostics describe the optimization of Eq. 13 on generator outputs. "
    "A decreasing signed loss or an increasing cross-entropy on generated leaver features "
    "is not evidence of unlearning. Forgetting is assessed only later, against retraining "
    "and independent verification.")


class CalibrationError(RuntimeError):
    """A contract, integrity or configuration check failed; nothing was returned."""


# --- objective and helpers ------------------------------------------------------------------
def calibration_objective(logits_r, logits_u, y, gamma):
    """(L_cal, CE_r, CE_u) with L_cal = (1 - gamma) * CE_r - gamma * CE_u (batch means)."""
    ce_r = F.cross_entropy(logits_r, y)
    ce_u = F.cross_entropy(logits_u, y)
    return (1.0 - gamma) * ce_r - gamma * ce_u, ce_r, ce_u


def head_sha256(state):
    return weights_sha256(OrderedDict((k, state[k]) for k in HEAD_KEYS))


def extractor_sha256(state):
    """Hash of every entry except the classifier head (the feature extractor)."""
    return weights_sha256(OrderedDict((k, v) for k, v in state.items() if k not in HEAD_KEYS))


def sample_batch(g, p_used, batch, noise_dim):
    """y ~ p_used (with replacement) then eps ~ N(0, I), both from CPU generator g."""
    y = torch.multinomial(p_used, batch, replacement=True, generator=g)
    eps = torch.randn(batch, noise_dim, generator=g)
    return y, eps


def make_head_optimizer(params, lr):
    """Plain SGD over the head tensors only (U2; momentum and weight decay 0)."""
    return torch.optim.SGD(params, lr=lr, momentum=0.0, dampening=0.0, weight_decay=0.0,
                           nesterov=False, foreach=False)


def _features(pair, y, eps, device):
    with torch.no_grad():
        y_d, e_d = y.to(device), eps.to(device)
        return pair.G_r(e_d, y_d), pair.G_u(e_d, y_d), y_d


def _check_step(step, tensors):
    flags = torch.stack([torch.isfinite(t).all() for t in tensors])
    if not bool(flags.all()):
        raise FloatingPointError(f"calibration step {step}: non-finite generated feature, "
                                 "loss or gradient; no update applied")


def probe_objective(W, b, pair, probe, gamma, device):
    """Signed objective and both CE terms on the fixed probe batch (no gradient)."""
    y, eps = probe
    z_r, z_u, y_d = _features(pair, y, eps, device)
    with torch.no_grad():
        L, ce_r, ce_u = calibration_objective(F.linear(z_r, W, b), F.linear(z_u, W, b), y_d,
                                              gamma)
    out = {"L": float(L), "ce_r": float(ce_r), "ce_u": float(ce_u)}
    if not all(math.isfinite(v) for v in out.values()):
        raise FloatingPointError("non-finite probe objective")
    return out


def head_pass(W, b, pair, p_used, g, *, gamma, lr, steps, batch, max_norm, noise_dim,
              device="cpu"):
    """Low-level calibration loop on head tensors W, b (requires_grad). Updates them in place.

    Each step: draw (y, eps) from g; z_r, z_u under no_grad; L_cal; backward; finite check
    of z_r, z_u, L, CE_r, CE_u and both gradients (before any update); total-L2 clipping;
    SGD step. Returns per-step logs. Values are explicit so that tests can vary them.
    """
    opt = make_head_optimizer([W, b], lr)
    log = {"L": [], "ce_r": [], "ce_u": [], "grad_norm_pre_clip": [], "head_norm": [],
           "max_abs_logit": []}
    hist = torch.zeros(NUM_CLASSES, dtype=torch.int64)
    clipped = 0
    for step in range(steps):
        y, eps = sample_batch(g, p_used, batch, noise_dim)
        hist += torch.bincount(y, minlength=NUM_CLASSES)
        z_r, z_u, y_d = _features(pair, y, eps, device)
        opt.zero_grad(set_to_none=True)
        logits_r, logits_u = F.linear(z_r, W, b), F.linear(z_u, W, b)
        L, ce_r, ce_u = calibration_objective(logits_r, logits_u, y_d, gamma)
        L.backward()
        _check_step(step, [z_r, z_u, L, ce_r, ce_u, W.grad, b.grad])
        total = torch.nn.utils.clip_grad_norm_([W, b], max_norm, norm_type=2.0, foreach=False)
        opt.step()
        total = float(total)
        clipped += int(total > max_norm)
        with torch.no_grad():
            head_norm = float(torch.sqrt((W.double() ** 2).sum() + (b.double() ** 2).sum()))
            max_logit = float(torch.maximum(logits_r.detach().abs().max(),
                                            logits_u.detach().abs().max()))
        log["L"].append(float(L))
        log["ce_r"].append(float(ce_r))
        log["ce_u"].append(float(ce_u))
        log["grad_norm_pre_clip"].append(total)
        log["head_norm"].append(head_norm)
        log["max_abs_logit"].append(max_logit)
    for name, p in (("head.weight", W), ("head.bias", b)):
        if not bool(torch.isfinite(p).all()):
            raise FloatingPointError(f"non-finite {name} after calibration")
    log["clipped_steps"] = clipped
    log["label_histogram"] = [int(v) for v in hist]
    return log


# --- contract checks -------------------------------------------------------------------------
def _check_settings(cfg):
    validate_cfu_config(cfg)
    required = {"calibration.enabled": True, "calibration.params": "head_only",
                "calibration.grad_clip": True, "calibration.fixed_steps_and_lr": True,
                "calibration.loss": "eq13"}
    for key, want in required.items():
        if value(cfg, key) != want:
            raise CalibrationError(f"{key} = {value(cfg, key)!r}; F10.3 requires {want!r}")
    if value(cfg, "calibration.optimizer") != "sgd":
        raise CalibrationError("calibration optimizer other than sgd: not implemented (H7)")
    if value(cfg, "calibration.clip_type") != "total_l2_norm":
        raise CalibrationError("clip type other than total_l2_norm: not implemented (H7)")
    if value(cfg, "calibration.momentum") != 0.0 or value(cfg, "calibration.weight_decay") != 0.0:
        raise CalibrationError("calibration momentum/weight decay other than 0: not implemented")


def _check_pair_and_prior(pair, prior, cfg, seed, t):
    if pair.cfu_config_sha256 != cfu_config_sha256(cfg):
        raise CalibrationError("generator pair was distilled under a different configuration")
    if pair.seed != seed or pair.t != t:
        raise CalibrationError(f"generator pair is for seed {pair.seed}, t {pair.t}; "
                               f"calibration is for seed {seed}, t {t}")
    check_generator_pair(pair)
    for key in ("p_used", "p_plus", "p_minus", "sign_used", "t", "G_u_sha256", "G_r_sha256"):
        if key not in prior:
            raise CalibrationError(f"prior has no {key!r}")
    if prior["t"] != t:
        raise CalibrationError(f"prior is for t {prior['t']}, calibration is for t {t}")
    if prior["G_u_sha256"] != pair.G_u_sha256 or prior["G_r_sha256"] != pair.G_r_sha256:
        raise CalibrationError("prior was computed from a different generator pair")
    sign = value(cfg, "prior.sign")
    if prior["sign_used"] != sign:
        raise CalibrationError(f"prior direction {prior['sign_used']!r} != config {sign!r}")
    p = prior["p_used"]
    if not (torch.is_tensor(p) and p.dtype == torch.float64 and tuple(p.shape) == (NUM_CLASSES,)
            and p.device.type == "cpu"):
        raise CalibrationError("p_used must be a CPU float64 tensor of 10 class probabilities")
    if not bool(torch.isfinite(p).all()) or bool((p < 0).any()) \
            or abs(float(p.sum()) - 1.0) > SUM_TOL:
        raise CalibrationError("p_used is not a valid probability vector")
    expected = prior["p_plus"] if sign == "plus" else prior["p_minus"]
    if not torch.equal(p, expected):
        raise CalibrationError("p_used does not match the configured direction")
    return p


def _check_state(state):
    for key in HEAD_KEYS:
        if key not in state:
            raise CalibrationError(f"state has no {key}")
    w, b = state["head.weight"], state["head.bias"]
    if tuple(w.shape) != (NUM_CLASSES, FEATURE_DIM) or tuple(b.shape) != (NUM_CLASSES,):
        raise CalibrationError("head shapes differ from [10, 256] and [10]")
    for key, v in state.items():
        if not torch.is_tensor(v) or v.dtype != torch.float32:
            raise CalibrationError(f"{key} is not a float32 tensor")
    if not (bool(torch.isfinite(w).all()) and bool(torch.isfinite(b).all())):
        raise CalibrationError("non-finite head in the input state")


# --- public entry point --------------------------------------------------------------------------
def calibrate_head(state_pre, pair, prior, cfg, seed, t, device="cpu", expected_pre_sha256=None):
    """Eq. 13 head calibration of omega_g^t. Returns (state_post, stats).

    state_pre  FedAvg aggregate of round t (OrderedDict of float32 tensors); not modified
    pair       dfkd.GeneratorPair of round t (frozen; checked before and after)
    prior      hard_prior.hard_class_prior(pair, ...) of round t; only p_used is used
    state_post has state_pre's keys and order, every non-head tensor bit-identical (cloned),
    and the calibrated head; all tensors on `device`. F10.4 passes it on as omega_g^t.
    """
    check_seed_allowed(cfg, seed)                         # gate before any input is read
    _check_settings(cfg)
    stream_seed(seed, t, GROUP_SHARED, PURPOSE_CALIBRATION)   # validates seed and t types
    p_used = _check_pair_and_prior(pair, prior, cfg, seed, t)
    _check_state(state_pre)
    pre_sha = weights_sha256(state_pre)
    if expected_pre_sha256 is not None and pre_sha != expected_pre_sha256:
        raise CalibrationError(f"input state {pre_sha} != declared {expected_pre_sha256}")
    ext_pre = extractor_sha256(state_pre)
    head_pre = head_sha256(state_pre)

    gamma = value(cfg, "calibration.gamma")
    lr = value(cfg, "calibration.lr")
    steps = value(cfg, "calibration.steps")
    batch = value(cfg, "calibration.batch_size")
    max_norm = value(cfg, "calibration.clip_max_norm")
    nd = value(cfg, "generator.noise_dim")
    device = torch.device(device)

    W = state_pre["head.weight"].detach().to(device).clone().requires_grad_(True)
    b = state_pre["head.bias"].detach().to(device).clone().requires_grad_(True)
    W0, b0 = W.detach().clone(), b.detach().clone()
    probe = sample_batch(cpu_generator(seed, t, GROUP_SHARED, PURPOSE_PROBE), p_used,
                         PROBE_SAMPLES, nd)
    probe_before = probe_objective(W, b, pair, probe, gamma, device)

    g = cpu_generator(seed, t, GROUP_SHARED, PURPOSE_CALIBRATION)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    log = head_pass(W, b, pair, p_used, g, gamma=gamma, lr=lr, steps=steps, batch=batch,
                    max_norm=max_norm, noise_dim=nd, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    probe_after = probe_objective(W, b, pair, probe, gamma, device)
    check_generator_pair(pair)

    with torch.no_grad():
        delta = math.sqrt(float(((W.double() - W0.double()) ** 2).sum()
                                + ((b.double() - b0.double()) ** 2).sum()))
        norm_pre = math.sqrt(float((W0.double() ** 2).sum() + (b0.double() ** 2).sum()))
    bound = steps * lr * max_norm
    if delta > bound * (1.0 + BOUND_REL_TOL):
        raise CalibrationError(f"head moved {delta} > bound {bound}: implementation error")

    state_post = OrderedDict()
    for key, v in state_pre.items():
        if key == "head.weight":
            state_post[key] = W.detach().clone()
        elif key == "head.bias":
            state_post[key] = b.detach().clone()
        else:
            state_post[key] = v.detach().to(device).clone()
    if extractor_sha256(state_post) != ext_pre:
        raise CalibrationError("feature extractor changed during calibration")
    if weights_sha256(state_pre) != pre_sha:
        raise CalibrationError("the caller's input state was modified")
    if list(state_post) != list(state_pre):
        raise CalibrationError("state key order changed")

    norm_post = log["head_norm"][-1] if log["head_norm"] else norm_pre
    ratio = norm_post / norm_pre if norm_pre > 0 else float("inf")
    stats = {
        "t": int(t), "seed": int(seed), "device": str(device),
        "gamma": gamma, "lr": lr, "steps": steps, "batch_size": batch,
        "clip_max_norm": max_norm,
        "pre_sha256": pre_sha, "post_sha256": weights_sha256(state_post),
        "extractor_sha256": ext_pre,
        "head_sha256_pre": head_pre, "head_sha256_post": head_sha256(state_post),
        "G_u_sha256": pair.G_u_sha256, "G_r_sha256": pair.G_r_sha256,
        "cfu_config_sha256": pair.cfu_config_sha256,
        "p_used": p_used.tolist(), "sign_used": prior["sign_used"],
        "prior_noise_sha256": prior.get("noise_sha256"),
        "stream_seeds": {"calibration": stream_seed(seed, t, GROUP_SHARED, PURPOSE_CALIBRATION),
                         "probe": stream_seed(seed, t, GROUP_SHARED, PURPOSE_PROBE)},
        "trajectory": {k: log[k] for k in ("L", "ce_r", "ce_u", "grad_norm_pre_clip",
                                           "head_norm", "max_abs_logit")},
        "label_histogram": log["label_histogram"],
        "clipped_steps": log["clipped_steps"],
        "head_norm_pre": norm_pre, "head_norm_post": norm_post,
        "head_norm_max": max([norm_pre] + log["head_norm"]),
        "head_norm_ratio": ratio,
        "runaway_flag": ratio > RUNAWAY_RATIO, "runaway_ratio_threshold": RUNAWAY_RATIO,
        "head_delta_l2": delta, "head_delta_bound": bound,
        "probe": {"samples": PROBE_SAMPLES,
                  "L_before": probe_before["L"], "L_after": probe_after["L"],
                  "ce_r_before": probe_before["ce_r"], "ce_r_after": probe_after["ce_r"],
                  "ce_u_before": probe_before["ce_u"], "ce_u_after": probe_after["ce_u"]},
        "interpretation": INTERPRETATION,
        "seconds": seconds,
    }
    return state_post, stats
