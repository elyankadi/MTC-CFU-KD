"""Arms A1 (CFU, re-executed), A2 (rescaled leaver step) and A3 (separated phases).

A1/A2 share one round function that calls the accepted functions of src.cfu_round in the
same order (Alg. 1 lines 7-27). The only difference is step 3, the server aggregation:

  A1  state_pre = F = fedavg_aggregate(all 10 uploads, n_i/n)
                = P + p_u*Du + (1-p_u)*Dr
  A2  state_pre = F + (1-p_u)*(L - P)
                = P + 1*Du + (1-p_u)*Dr

A3: rounds 1..T_f   omega_t = leaver_update(omega_{t-1})        (no aggregation, no calibration)
    rounds T_f+1..  retained-only FedAvg (rc1.trajectories.retained_only)
Nothing here writes a file.
"""

from collections import OrderedDict

import torch

from src import cfu_round as cr
from src import contrastive as cl
from src.calibrate import calibrate_head, extractor_sha256
from src.cfu_config import (check_fedavg_link, check_manifest_allowed, check_seed_allowed,
                            validate_cfu_config)
from src.checkpoint import weights_sha256
from src.client import local_train
from src.config import recipe_sha256, validate_config
from src.dfkd import distill_pair
from src.fedavg import client_weights, fedavg_aggregate
from src.hard_prior import hard_class_prior

from rc1 import trajectories as tj

MODES = ("fedavg", "full")      # A1, A2


class ArmError(RuntimeError):
    pass


def rescaled_aggregate(fed_state, leaver_state, prev_state, p_u):
    """A2 aggregation: F + (1 - p_u) * (L - P), per tensor, float32."""
    if not (0.0 < p_u < 1.0):
        raise ArmError(f"p_u must be in (0, 1), got {p_u!r}")
    if list(fed_state) != list(leaver_state) or list(fed_state) != list(prev_state):
        raise ArmError("state keys differ")
    c = 1.0 - p_u
    out = OrderedDict()
    for k in fed_state:
        f, l, p = fed_state[k], leaver_state[k], prev_state[k]
        if f.dtype != torch.float32 or l.dtype != torch.float32 or p.dtype != torch.float32:
            raise ArmError(f"{k} is not float32")
        out[k] = f + c * (l - p)
    return out


def weighted_cfu_round(state_prev, t, t_l, refs, dataset, manifest, cfg, fed_cfg, device,
                       mode, expected_prev_sha256=None):
    """One CFU round with aggregation `mode` ('fedavg' = A1, 'full' = A2).

    Returns (state_pre, state_post, info) where info holds the hashes needed for the A1
    equivalence check."""
    if mode not in MODES:
        raise ArmError(f"unknown mode {mode!r}")
    seed = manifest["seed"]
    check_seed_allowed(cfg, seed)
    check_manifest_allowed(cfg, manifest)
    validate_cfu_config(cfg)
    check_fedavg_link(cfg)
    validate_config(fed_cfg)
    if recipe_sha256(fed_cfg) != cfg["fedavg_recipe_sha256"]:
        raise ArmError("fed_cfg is not the frozen FedAvg recipe (D11)")
    dev = torch.device(device)
    r = t_l + t
    _, leaver, retained, p_u = cr._check_manifest(manifest, cfg)
    cl.check_references(refs)
    prev_sha = cr._check_state(state_prev, dev, expected_prev_sha256)

    # 1. leaver
    leaver_state, _ = cl.leaver_update(state_prev, refs, dataset, manifest, r, cfg, device=dev,
                                       expected_start_sha256=prev_sha)
    # 2. retained clients, ascending id, each from state_prev
    retained_states = OrderedDict()
    for cid in retained:
        retained_states[cid], _ = local_train(state_prev, dataset, manifest, cid, r, fed_cfg,
                                              device=dev)
    # 3. aggregation
    weights = client_weights(manifest)
    uploads = OrderedDict(retained_states)
    uploads[leaver] = leaver_state
    if set(uploads) != set(weights):
        raise ArmError("uploads do not match the manifest clients")
    fed = fedavg_aggregate(uploads, weights)
    if weights[leaver] / sum(weights.values()) != p_u:
        raise ArmError("aggregation p_u differs from the manifest p_u")
    state_pre = fed if mode == "fedavg" else rescaled_aggregate(fed, leaver_state, state_prev,
                                                                p_u)
    pre_sha = weights_sha256(state_pre)
    # 4-6. generators, prior, head calibration (accepted, unchanged)
    pair = distill_pair(leaver, leaver_state, retained_states, cfg, seed, t, device=dev,
                        previous_global_state=state_prev)
    prior = hard_class_prior(pair, cfg, seed, t, device=dev)
    state_post, cal = calibrate_head(state_pre, pair, prior, cfg, seed, t, device=dev,
                                     expected_pre_sha256=pre_sha)
    if extractor_sha256(state_pre) != extractor_sha256(state_post):
        raise ArmError("calibration changed the feature extractor")
    if weights_sha256(state_prev) != prev_sha:
        raise ArmError("state_prev was modified during the round")
    info = {"t": t, "prev_sha256": prev_sha, "pre_sha256": pre_sha,
            "post_sha256": weights_sha256(state_post), "p_u": p_u, "mode": mode}
    return state_pre, state_post, info


def weighted_cfu_trajectory(m0_state, t_l, rounds, refs, dataset, manifest, cfg, fed_cfg,
                            device, mode):
    """A1/A2 trajectory from M0. Returns dict(final_state, rounds, failed)."""
    out = {"final_state": None, "rounds": [], "failed": None}
    state = tj._to(m0_state, device)
    prev_sha = weights_sha256(state)
    for t in range(1, rounds + 1):
        try:
            _, state, info = weighted_cfu_round(state, t, t_l, refs, dataset, manifest, cfg,
                                                fed_cfg, device, mode,
                                                expected_prev_sha256=prev_sha)
        except Exception as exc:
            if tj.numerical_failure(exc):
                out["failed"] = tj._failed(t, exc)
                return out
            raise
        if not tj._finite(state):
            out["failed"] = tj._failed(t)
            return out
        prev_sha = info["post_sha256"]
        out["rounds"].append(info)
    out["final_state"] = tj._cpu(state)
    return out


def separated_trajectory(m0_state, t_l, t_forget, t_recover, refs, dataset, manifest, cfg,
                         fed_cfg, rt_cfg, device):
    """A3: t_forget leaver-only rounds, then t_recover retained-only FedAvg rounds."""
    out = {"final_state": None, "forget_hashes": [], "after_forget_state": None,
           "failed": None}
    validate_cfu_config(cfg)
    check_manifest_allowed(cfg, manifest)
    state = tj._to(m0_state, device)
    prev_sha = weights_sha256(state)
    for t in range(1, t_forget + 1):
        try:
            state, _ = cl.leaver_update(state, refs, dataset, manifest, t_l + t, cfg,
                                        device=torch.device(device),
                                        expected_start_sha256=prev_sha)
        except Exception as exc:
            if tj.numerical_failure(exc):
                out["failed"] = tj._failed(t, exc)
                return out
            raise
        if not tj._finite(state):
            out["failed"] = tj._failed(t)
            return out
        prev_sha = weights_sha256(state)
        out["forget_hashes"].append(prev_sha)
    out["after_forget_state"] = tj._cpu(state)
    try:
        saved = tj.retained_only(state, t_l + t_forget, t_recover, {t_recover}, manifest,
                                 dataset, fed_cfg, rt_cfg, device)
    except tj.IntegrityStop as exc:
        out["failed"] = {"t": None, "site": "P1-recovery", "type": "IntegrityStop",
                         "message": str(exc)}
        return out
    out["final_state"] = saved[t_recover]
    return out
