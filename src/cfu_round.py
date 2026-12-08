"""One complete CFU unlearning round, in memory (F10.4). Development only.

Paper: Jiang et al., IEEE TMC, DOI 10.1109/TMC.2026.3725778, Alg. 1 (lines 7-27), Eqs. 1,
4-13. Plan items C4-C30. Approved F10.4 proposal and Revision 1 (K1-K13).

For unlearning round t (1 <= t <= T_u) with global round index r = T_l + t:

  0  gates and contract checks, before any stage runs (development seed only)
  1  leaver update from omega_g^(t-1)          src.contrastive.leaver_update   (F10.1)
  2  each retained client, ascending id         src.client.local_train          (FedAvg F3)
  3  FedAvg over all 10 uploads, n_i/n          src.fedavg.fedavg_aggregate     (FedAvg F2)
       -> state_pre  (omega_g^t before calibration)
  4  G_u from the leaver upload, G_r from the 9 retained uploads
                                                src.dfkd.distill_pair           (F10.2)
  5  Eq. 11 hard-class prior (+KL primary)      src.hard_prior.hard_class_prior (F10.2)
  6  head-only Eq. 13 calibration of state_pre  src.calibrate.calibrate_head    (F10.3)
       -> state_post (omega_g^t; the next round's start, plan C30)
  7  post-round checks and the record

Every accepted function is called unchanged. Nothing here writes a file, a checkpoint or a
log, evaluates accuracy, verifies, or controls anything.

Records. `record` is plain JSON data (it is its own JSON round trip). All wall-clock
values sit in the single top-level group record["timing"]: the per-step seconds measured
here and the `seconds` fields of the F10.1-F10.3 stats, which are MOVED there (no
`seconds` key exists anywhere else). deterministic_view(record) drops exactly the keys in
VOLATILE = ("timing",); deterministic_json(record) is its canonical JSON, and two
records are deterministic-equal iff those strings are equal (floats compare exactly).
Timing is diagnostic only: no check or decision uses it, and it is never asserted.

Round-level RNG property (K6). Accepted sub-steps reseed the global CUDA RNG
(build_model's torch.manual_seed) and the accepted DataLoader draws its base seed from the
global CPU RNG; neither affects any value. The round's outputs are independent of the
incoming global RNG states; `global_rng_changed` records which global RNGs changed during
the round, as a measurement.

Interpretation: see INTERPRETATION. Nothing in a record is evidence of unlearning.
"""

import copy
import json
import math
import random
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

from src.calibrate import calibrate_head, extractor_sha256, head_sha256
from src.cfu_config import (FEDAVG_RECIPE_SHA256, cfu_config_sha256, cfu_recipe_sha256,
                            check_fedavg_link, check_manifest_allowed, check_seed_allowed,
                            validate_cfu_config, value)
from src.checkpoint import weights_sha256
from src.client import local_train
from src.config import recipe_sha256, validate_config
from src.contrastive import check_references, leaver_update
from src.data import leaver_id, retained_client_ids
from src.dfkd import distill_pair
from src.fedavg import client_weights, fedavg_aggregate
from src.hard_prior import hard_class_prior, prior_to_json
from src.model import CNN3
from src.partition import canonical_json, manifest_hash

SCHEMA = 1
VOLATILE = ("timing",)
TIMING_NOTE = "diagnostic only; not a performance measurement"
STEP_NAMES = ("1_leaver_update", "2_retained_local_training", "3_aggregation",
              "4_generators", "5_prior", "6_calibration")
RECORD_KEYS = (
    "schema", "t", "t_l", "global_round", "seed", "seed_set", "device",
    "manifest_sha256", "cfu_config_sha256", "cfu_recipe_sha256", "fedavg_recipe_sha256",
    "prev_sha256", "pre_sha256", "post_sha256", "extractor_sha256",
    "head_sha256_prev", "head_sha256_pre", "head_sha256_post",
    "clients", "references", "generators", "prior", "calibration",
    "global_rng_changed", "interpretation", "timing")
INTERPRETATION = (
    "These records describe the execution of one CFU round. Loss values, generator "
    "statistics and calibration diagnostics are not evidence of unlearning; forgetting is "
    "assessed only later, against retraining and independent verification.")


class RoundError(RuntimeError):
    """A round-level contract or integrity check failed; no result was returned."""


@dataclass(frozen=True)
class RoundResult:
    """Outputs of one round. state_post is omega_g^t (post-calibration)."""
    state_pre: OrderedDict
    state_post: OrderedDict
    record: dict

    def next_state(self):
        """The state the next round must start from: the post-calibration state (C30)."""
        return self.state_post


# --- record helpers -------------------------------------------------------------------------
def deterministic_view(record):
    """Deep copy of `record` without the top-level VOLATILE keys (only "timing")."""
    out = copy.deepcopy(record)
    for key in VOLATILE:
        out.pop(key, None)
    return out


def deterministic_json(record):
    """Canonical JSON of deterministic_view(record); equal strings = equal records."""
    return canonical_json(deterministic_view(record))


def round_record_to_json(record):
    """Canonical JSON of the full record (timing included)."""
    return canonical_json(record)


def _split_seconds(stats):
    """(copy of stats without "seconds", seconds)."""
    out = copy.deepcopy(stats)
    return out, out.pop("seconds")


# --- RNG measurement --------------------------------------------------------------------------
def _rng_snapshot():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _rng_changed(a, b):
    out = []
    if a[0] != b[0]:
        out.append("python")
    if not (a[1][0] == b[1][0] and np.array_equal(a[1][1], b[1][1]) and a[1][2:] == b[1][2:]):
        out.append("numpy")
    if not torch.equal(a[2], b[2]):
        out.append("torch_cpu")
    if len(a[3]) != len(b[3]) or not all(torch.equal(x, y) for x, y in zip(a[3], b[3])):
        out.append("torch_cuda")
    return out


# --- contract checks ----------------------------------------------------------------------------
def _expected_schema():
    """[(key, shape)] of CNN3, built without leaving any trace on a global RNG."""
    with torch.random.fork_rng(devices=[]):
        model = CNN3(num_classes=10, feature_dim=256)
    return [(k, tuple(v.shape)) for k, v in model.state_dict().items()]


def _int(name, v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise RoundError(f"{name} must be an int, got {v!r}")
    return v


def _check_state(state, device, expected_sha256):
    if not isinstance(state, dict):
        raise RoundError("state_prev must be a state dict")
    got = [(k, tuple(v.shape)) if torch.is_tensor(v) else (k, None) for k, v in state.items()]
    if got != _expected_schema():
        raise RoundError("state_prev keys, order or shapes differ from CNN3")
    devices = {v.device for v in state.values()}
    if len(devices) != 1:
        raise RoundError(f"state_prev is spread over several devices: {sorted(map(str, devices))}")
    dev, target = devices.pop(), torch.device(device)
    same = dev.type == target.type and (dev.index is None or target.index is None
                                        or dev.index == target.index)
    if dev.type != "cpu" and not same:
        raise RoundError(f"state_prev is on {dev}; the round runs on {device} (one device "
                         "per round, K10)")
    for k, v in state.items():
        if v.dtype != torch.float32:
            raise RoundError(f"state_prev {k} is not float32")
        if not bool(torch.isfinite(v).all()):
            raise RoundError(f"state_prev {k} is not finite")
    sha = weights_sha256(state)
    if expected_sha256 is not None and sha != expected_sha256:
        raise RoundError(f"state_prev {sha} != declared {expected_sha256}")
    return sha


def _check_manifest(manifest, cfg):
    mhash = manifest_hash(manifest)
    if manifest.get("manifest_sha256") != mhash:
        raise RoundError("manifest canonical hash does not match its recorded hash")
    leaver = str(leaver_id(manifest))
    retained = [str(c) for c in retained_client_ids(manifest)]
    n_clients = value(cfg, "federation.num_clients")
    if len(manifest["clients"]) != n_clients or len(retained) != n_clients - 1 \
            or leaver not in manifest["clients"] or leaver in retained:
        raise RoundError(f"manifest must hold the leaver and exactly {n_clients - 1} "
                         f"retained clients; got leaver {leaver}, retained {retained}")
    sizes = {c: int(manifest["clients"][c]["num_train"]) for c in manifest["clients"]}
    p_u = sizes[leaver] / sum(sizes.values())
    recorded = manifest["leaver"].get("p_u")
    if recorded != p_u:
        raise RoundError(f"manifest p_u {recorded!r} != n_u/n = {p_u!r}")
    if "num_train" in manifest["leaver"] and int(manifest["leaver"]["num_train"]) != sizes[leaver]:
        raise RoundError("manifest leaver num_train differs from the client entry")
    return mhash, leaver, retained, p_u


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


# --- the round ------------------------------------------------------------------------------------
def cfu_round(state_prev, t, t_l, refs, dataset, manifest, cfg, fed_cfg, device="cpu",
              expected_prev_sha256=None):
    """Execute CFU unlearning round t from omega_g^(t-1) = state_prev.

    t        unlearning round, 1 <= t <= unlearning.rounds
    t_l      learning-phase length T_l; explicit, no default (D9 pending); r = t_l + t
    refs     contrastive.References built once per run by the caller (K2); verified here
    cfg      CFU config (development only); fed_cfg the frozen FedAvg config (D11)
    Returns RoundResult(state_pre, state_post, record). Inputs are never modified. Any
    failed check or stage raises; no partial result is ever returned.
    The caller runs src.env.configure_determinism() first.
    """
    # 0. gates first: nothing but the manifest seed is read before this
    seed = manifest["seed"]
    seed_set = check_seed_allowed(cfg, seed)
    check_manifest_allowed(cfg, manifest)
    validate_cfu_config(cfg)
    check_fedavg_link(cfg)
    validate_config(fed_cfg)
    fed_recipe = recipe_sha256(fed_cfg)
    if fed_recipe != FEDAVG_RECIPE_SHA256 or fed_recipe != cfg["fedavg_recipe_sha256"]:
        raise RoundError("fed_cfg is not the frozen FedAvg recipe (D11)")
    _int("seed", seed)
    dev = torch.device(device)
    t, t_l = _int("t", t), _int("t_l", t_l)
    if not 1 <= t <= value(cfg, "unlearning.rounds"):
        raise RoundError(f"t = {t} outside 1..{value(cfg, 'unlearning.rounds')}")
    if t_l < 1:
        raise RoundError(f"t_l must be >= 1, got {t_l}")
    r = t_l + t
    mhash, leaver, retained, p_u = _check_manifest(manifest, cfg)
    check_references(refs)
    for name, model in (("omega_pre", refs.omega_pre), ("omega_ran", refs.omega_ran)):
        devs = {p.device for p in model.parameters()}
        if len(devs) != 1 or next(iter(devs)).type != dev.type:
            raise RoundError(f"{name} is on {sorted(map(str, devs))}; the round runs on "
                             f"{dev} (one device per round, K10)")
    if refs.omega_ran_seed != seed:
        raise RoundError(f"omega_ran seed {refs.omega_ran_seed} != manifest seed {seed}")
    prev_sha = _check_state(state_prev, dev, expected_prev_sha256)
    cfg_sha = cfu_config_sha256(cfg)
    manifest_canon = canonical_json(manifest)

    rng_before = _rng_snapshot()
    steps = {}
    total_start = time.perf_counter()

    # 1. leaver
    _sync(dev)
    t0 = time.perf_counter()
    leaver_state, leaver_stats = leaver_update(state_prev, refs, dataset, manifest, r, cfg,
                                               device=dev, expected_start_sha256=prev_sha)
    _sync(dev)
    steps["1_leaver_update"] = time.perf_counter() - t0

    # 2. retained clients, ascending id, each from state_prev
    t0 = time.perf_counter()
    retained_states, retained_stats = OrderedDict(), OrderedDict()
    for cid in retained:
        retained_states[cid], retained_stats[cid] = local_train(
            state_prev, dataset, manifest, cid, r, fed_cfg, device=dev)
    _sync(dev)
    steps["2_retained_local_training"] = time.perf_counter() - t0

    # 3. FedAvg over all 10 uploads (the leaver with weight p_u)
    t0 = time.perf_counter()
    weights = client_weights(manifest)
    uploads = OrderedDict(retained_states)
    uploads[leaver] = leaver_state
    if set(uploads) != set(weights):
        raise RoundError(f"uploads {sorted(uploads)} != weights {sorted(weights)}")
    state_pre = fedavg_aggregate(uploads, weights)
    pre_sha = weights_sha256(state_pre)
    p_u_weights = weights[leaver] / sum(weights.values())
    if p_u_weights != p_u:
        raise RoundError(f"aggregation p_u {p_u_weights!r} != manifest p_u {p_u!r}")
    _sync(dev)
    steps["3_aggregation"] = time.perf_counter() - t0

    # 4. generators from this round's uploads
    t0 = time.perf_counter()
    pair = distill_pair(leaver, leaver_state, retained_states, cfg, seed, t, device=dev,
                        previous_global_state=state_prev)
    _sync(dev)
    steps["4_generators"] = time.perf_counter() - t0

    # 5. hard-class prior
    t0 = time.perf_counter()
    prior = hard_class_prior(pair, cfg, seed, t, device=dev)
    steps["5_prior"] = time.perf_counter() - t0

    # 6. head calibration of state_pre
    t0 = time.perf_counter()
    state_post, cal_stats = calibrate_head(state_pre, pair, prior, cfg, seed, t, device=dev,
                                           expected_pre_sha256=pre_sha)
    _sync(dev)
    steps["6_calibration"] = time.perf_counter() - t0
    total = time.perf_counter() - total_start
    rng_changed = _rng_changed(rng_before, _rng_snapshot())

    # 7. post-round checks
    ext_pre, ext_post = extractor_sha256(state_pre), extractor_sha256(state_post)
    if ext_pre != ext_post:
        raise RoundError("feature extractor of state_post differs from state_pre")
    post_sha = weights_sha256(state_post)
    if cal_stats["pre_sha256"] != pre_sha or cal_stats["post_sha256"] != post_sha:
        raise RoundError("calibration did not receive state_pre or did not return state_post")
    if weights_sha256(state_pre) != pre_sha:
        raise RoundError("state_pre changed during calibration")
    if list(state_post) != list(state_prev) or any(
            state_post[k].dtype != torch.float32 or state_post[k].device.type != dev.type
            for k in state_post):
        raise RoundError("state_post keys, order, dtype or device differ from the contract")
    if weights_sha256(state_prev) != prev_sha:
        raise RoundError("state_prev was modified during the round")
    check_references(refs)
    if canonical_json(manifest) != manifest_canon or cfu_config_sha256(cfg) != cfg_sha:
        raise RoundError("manifest or configuration was modified during the round")
    if pair.stats["leaver_id"] != leaver or pair.stats["retained_ids"] != retained:
        raise RoundError("generator teachers are not this round's uploads")

    # record
    timing = {"unit": "seconds", "note": TIMING_NOTE, "steps": steps, "total": total,
              "stage_internal": {}}
    leaver_rec, timing["stage_internal"]["leaver"] = _split_seconds(leaver_stats)
    leaver_rec["upload_sha256"] = weights_sha256(leaver_state)
    retained_rec = OrderedDict()
    timing["stage_internal"]["retained"] = OrderedDict()
    for cid in retained:
        rec, timing["stage_internal"]["retained"][cid] = _split_seconds(retained_stats[cid])
        rec["upload_sha256"] = weights_sha256(retained_states[cid])
        retained_rec[cid] = rec
    gen_u, timing["stage_internal"]["G_u"] = _split_seconds(pair.stats["G_u"])
    gen_r, timing["stage_internal"]["G_r"] = _split_seconds(pair.stats["G_r"])
    cal_rec, timing["stage_internal"]["calibration"] = _split_seconds(cal_stats)

    record = {
        "schema": SCHEMA, "t": t, "t_l": t_l, "global_round": r,
        "seed": seed, "seed_set": seed_set, "device": str(dev),
        "manifest_sha256": mhash, "cfu_config_sha256": cfg_sha,
        "cfu_recipe_sha256": cfu_recipe_sha256(cfg), "fedavg_recipe_sha256": fed_recipe,
        "prev_sha256": prev_sha, "pre_sha256": pre_sha, "post_sha256": post_sha,
        "extractor_sha256": ext_pre,
        "head_sha256_prev": head_sha256(state_prev),
        "head_sha256_pre": head_sha256(state_pre), "head_sha256_post": head_sha256(state_post),
        "clients": {"leaver_id": leaver, "retained_ids": list(retained), "p_u": p_u,
                    "weights": dict(weights), "leaver": leaver_rec, "retained": retained_rec},
        "references": {"omega_pre_sha256": refs.omega_pre_sha256,
                       "omega_pre_identity": refs.omega_pre_identity,
                       "omega_ran_sha256": refs.omega_ran_sha256,
                       "omega_ran_seed": refs.omega_ran_seed},
        "generators": {"G_u_sha256": pair.G_u_sha256, "G_r_sha256": pair.G_r_sha256,
                       "leaver_head_equals_previous_global_head":
                           pair.stats["leaver_head_equals_previous_global_head"],
                       "G_u": gen_u, "G_r": gen_r},
        "prior": prior_to_json(prior),
        "calibration": cal_rec,
        "global_rng_changed": rng_changed,
        "interpretation": INTERPRETATION,
        "timing": timing,
    }
    try:
        record = json.loads(json.dumps(record, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise RoundError(f"round record is not finite plain JSON data: {exc}") from exc
    if tuple(record) != RECORD_KEYS:
        raise RoundError("round record keys differ from schema 1")
    if not math.isfinite(record["timing"]["total"]):
        raise RoundError("non-finite timing")
    return RoundResult(state_pre=state_pre, state_post=state_post, record=record)
