"""CFU hard-class prior, Eq. 11, with the accepted C24 mapping (F10.2).

Paper: Eq. 11, p~(y) = Softmax(KL_{y ~ p_bar(y)}(z_u || z_r)), uniform p_bar. The paper does
not say how KL applies to representation vectors; the accepted plan (C24) fixes it:

    for each class y: eps_1..eps_k ~ N(0, I), SHARED by both generators (G4)
        q(z)    = softmax(z / T_z) over the d = 256 features
        P_y^u   = (1/k) sum_j q(G_u(eps_j | y)),   P_y^r likewise
        KL_y    = sum_m P_{y,m}^u log(P_{y,m}^u / P_{y,m}^r)
    p_plus  = softmax_y(+KL)   development primary (D2 "+KL as published")
    p_minus = softmax_y(-KL)   pre-registered sensitivity
T_z = 1 and k = 64 come from the config (plan: "fixed before the pilot").

Numerics (float64): log q by log_softmax; log P by logsumexp_j(log q_j) - log k; KL from
log P directly, so nothing overflows and no log 0 occurs. Checks, failing closed:
  * every KL_y is finite and KL_y >= -tol_y, with
        tol_y = 16 * eps64 * (1 + sum_m P_{y,m}^u (|log P_{y,m}^u| + |log P_{y,m}^r|)),
    a bound on the float64 rounding of the computed sum (true KL >= 0);
  * p_plus and p_minus are finite, non-negative and |sum - 1| <= SUM_TOL = 1e-13 (a
    10-term float64 softmax is accurate to ~1e-15).
Both directions are always returned; config `prior.sign` selects `p_used`. Draws come
from the shared CPU stream (seed, "generator", t, 2, 2); the global RNG is untouched.
"""

import hashlib
import math

import torch

from src.cfu_config import check_seed_allowed, validate_cfu_config, value
from src.dfkd import (GROUP_SHARED, NUM_CLASSES, PURPOSE_PRIOR, check_generator_pair,
                      cpu_generator, stream_seed)

FLOAT64_EPS = 2.220446049250313e-16
KL_TOL_FACTOR = 16.0
SUM_TOL = 1e-13


class PriorError(RuntimeError):
    """The prior failed a numerical check."""


def class_log_distributions(gen, eps_by_class, t_z, device="cpu"):
    """log P_y for every class: [10, d] float64. eps_by_class: [10, k, noise_dim] CPU."""
    rows = []
    k = eps_by_class.shape[1]
    with torch.no_grad():
        for c in range(eps_by_class.shape[0]):
            y = torch.full((k,), c, dtype=torch.long, device=device)
            z = gen(eps_by_class[c].to(device), y)
            if not bool(torch.isfinite(z).all()):
                raise PriorError(f"non-finite generator output for class {c}")
            log_q = torch.log_softmax(z.to(torch.float64) / t_z, dim=1)       # [k, d]
            rows.append(torch.logsumexp(log_q, dim=0) - math.log(k))          # [d]
    return torch.stack(rows)


def kl_with_tolerance(log_p_u, log_p_r):
    """Row-wise KL(P_u || P_r) from log-probabilities, and its rounding tolerance."""
    p_u = torch.exp(log_p_u)
    kl = (p_u * (log_p_u - log_p_r)).sum(dim=1)
    tol = KL_TOL_FACTOR * FLOAT64_EPS * (
        1.0 + (p_u * (log_p_u.abs() + log_p_r.abs())).sum(dim=1))
    return kl, tol


def _check_distribution(p, name):
    if not bool(torch.isfinite(p).all()) or bool((p < 0).any()):
        raise PriorError(f"{name} is not finite and non-negative")
    if abs(float(p.sum()) - 1.0) > SUM_TOL:
        raise PriorError(f"{name} sums to {float(p.sum())!r}")


def hard_class_prior(pair, cfg, seed, t, device="cpu"):
    """Eq. 11 with the C24 mapping. Returns a dict of CPU float64 tensors and metadata."""
    check_seed_allowed(cfg, seed)                         # gate before any computation
    validate_cfu_config(cfg)
    if value(cfg, "prior.mapping") != "softmax_over_features_mean_over_k_then_kl":
        raise PriorError("unsupported Eq. 11 mapping")
    check_generator_pair(pair)
    t_z, k = value(cfg, "prior.t_z"), value(cfg, "prior.k")
    nd = value(cfg, "generator.noise_dim")

    draws = cpu_generator(seed, t, GROUP_SHARED, PURPOSE_PRIOR)
    eps = torch.randn(NUM_CLASSES, k, nd, generator=draws)     # shared by G_u and G_r (G4)
    log_p_u = class_log_distributions(pair.G_u, eps, t_z, device).cpu()
    log_p_r = class_log_distributions(pair.G_r, eps, t_z, device).cpu()
    kl, tol = kl_with_tolerance(log_p_u, log_p_r)
    if not bool(torch.isfinite(kl).all()):
        raise PriorError("non-finite KL")
    if bool((kl < -tol).any()):
        raise PriorError(f"KL below its rounding tolerance: {kl.tolist()}")
    p_plus = torch.softmax(kl, dim=0)
    p_minus = torch.softmax(-kl, dim=0)
    _check_distribution(p_plus, "p_plus")
    _check_distribution(p_minus, "p_minus")
    check_generator_pair(pair)

    sign = value(cfg, "prior.sign")
    return {
        "kl": kl, "kl_tolerance": tol, "p_plus": p_plus, "p_minus": p_minus,
        "sign_used": sign, "p_used": p_plus if sign == "plus" else p_minus,
        "sensitivity_sign": value(cfg, "prior.sensitivity_sign"),
        "t_z": t_z, "k": k, "t": int(t),
        "stream_seed": stream_seed(seed, t, GROUP_SHARED, PURPOSE_PRIOR),
        "noise_sha256": hashlib.sha256(eps.numpy().tobytes()).hexdigest(),
        "G_u_sha256": pair.G_u_sha256, "G_r_sha256": pair.G_r_sha256,
    }


def prior_to_json(prior):
    """Plain-data copy of a prior result (for logs and reports)."""
    out = {}
    for key, val in prior.items():
        out[key] = val.tolist() if torch.is_tensor(val) else val
    return out
