"""RC-1 trajectories. Composes accepted functions only; nothing here writes a file.

Every function must be called inside registry.accepted_gate_view(seed, registry) for the
manifest's seed, after src.env.configure_determinism(). Global round indices (D8.1 batch
order) follow the accepted conventions:

  M0        FedAvg, all 10 clients, rounds 1..T_l from theta_init(seed)
            accepted: src.client.local_train, src.fedavg.client_weights/fedavg_aggregate
  Retrain   retained-only FedAvg, rounds 1..120 from theta_init(seed); states at 100 and 120
            accepted: src.retrain.retrain_round (gate: src.retrain.check_retrain_seed)
  Retrain-B the same on views.OrderSeedView (theta_init(b), batch order from b)
  RO_20     retained-only continuation of M0, rounds T_l+1..T_l+20
  CFU(c)    accepted src.cfu_round.cfu_round, t = 1..T_u, from M0 (next round starts from
            state_post, plan C30); references built once per run (accepted make_references,
            omega_pre = M0, omega_ran from the manifest seed)
  CFU_W     Alg. 1 lines 7-21 only, t = 1..T_u: accepted leaver_update at round T_l+t,
            accepted local_train of each retained client at T_l+t, accepted fedavg_aggregate
            over all 10 uploads with n_i/n. Lines 22-27 (generators, prior, calibration) are
            omitted. For identical inputs one CFU_W round equals cfu_round's state_pre.

CFU_FAILED. An exception matching one of the frozen R5-P pinned sites (NUMERICAL_SITES, exact
type, full-match message, exact cause), or a non-finite post-round state (P1), inside a
CFU(c) or CFU_W round is recorded in the result (the cell is ineligible; the stage
continues). Every other exception, including any failure in M0, Retrain or RO, propagates
and stops the stage. For CFU_W only N1-N3 and P1 are reachable (RC-1 extension; the pilot
had no CFU_W).
"""

import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

from src import cfu_round as cr
from src import contrastive as cl
from src import retrain as rt
from src.cfu_config import check_manifest_allowed as cfu_check_manifest_allowed
from src.checkpoint import weights_sha256
from src.client import local_train
from src.config import check_manifest_allowed as fed_check_manifest_allowed
from src.config import recipe_sha256, validate_config
from src.data import leaver_id, retained_client_ids
from src.fedavg import client_weights, fedavg_aggregate

from rc1.views import OrderSeedView

FEDAVG_RECIPE_SHA256 = "45dbb4a00a3e00e1dafe866792978e21dcff102761e11223692cd3fb6896c661"

# CFU_FAILED sites: the frozen R5-P definition (protocol 4.7, delivery r4), reproduced here
# verbatim as data (the pilot code is not imported). (site, exception module, exception
# qualname, full-match pattern of the accepted message, required exact cause type or None).
# Excluded by design (they propagate and stop): "non-finite timing", the finite hard-prior
# checks, "a generator parameter has no gradient", every contract or integrity error, and
# "state_prev ... is not finite" (N14: the round's input, i.e. M0, is not finite).
NUMERICAL_SITES = (
    ("N1", "builtins", "FloatingPointError",
     r"non-finite contrastive loss in the leaver pass", None),
    ("N2", "builtins", "FloatingPointError",
     r"non-finite parameter after the leaver pass", None),
    ("N3", "builtins", "FloatingPointError",
     r"non-finite training loss: client \S+, round \d+", None),
    ("N4", "src.dfkd", "TeacherError", r"client \S+: non-finite head", None),
    ("N5", "builtins", "FloatingPointError",
     r"step \d+: non-finite generator loss or gradient; no update applied", None),
    ("N6", "builtins", "FloatingPointError",
     r"non-finite generator parameter after training", None),
    ("N7", "src.hard_prior", "PriorError", r"non-finite generator output for class \d+", None),
    ("N8", "src.hard_prior", "PriorError", r"\S+ is not finite and non-negative", None),
    ("N9", "src.hard_prior", "PriorError", r"non-finite KL", None),
    ("N10", "builtins", "FloatingPointError",
     r"calibration step \d+: non-finite generated feature, loss or gradient; no update applied",
     None),
    ("N11", "builtins", "FloatingPointError", r"non-finite probe objective", None),
    ("N12", "builtins", "FloatingPointError",
     r"non-finite head\.(?:weight|bias) after calibration", None),
    ("N13", "src.calibrate", "CalibrationError", r"non-finite head in the input state", None),
    ("N15", "src.cfu_round", "RoundError", r"round record is not finite plain JSON data: .*",
     "ValueError"),
)
POST_STATE_SITE = "P1"          # a post-round state with non-finite values


class IntegrityStop(RuntimeError):
    """A trajectory that must be finite (M0, Retrain, RO) is not; the stage stops."""


@dataclass
class CfuResult:
    kind: str                       # "CFU" or "CFU_W"
    final_state: OrderedDict = None
    round_hashes: list = field(default_factory=list)       # post states, t = 1..T_u
    records: list = field(default_factory=list)            # deterministic per-round records
    failed: dict = None                                    # CFU_FAILED provenance or None

    @property
    def ok(self):
        return self.failed is None


def _cpu(state):
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in state.items())


def _to(state, device):
    return OrderedDict((k, v.to(device)) for k, v in state.items())


def _finite(state):
    return all(bool(torch.isfinite(v).all()) for v in state.values())


def _check_fed_cfg(fed_cfg):
    validate_config(fed_cfg)
    if recipe_sha256(fed_cfg) != FEDAVG_RECIPE_SHA256:
        raise IntegrityStop("fed_cfg is not the frozen FedAvg recipe (D11)")


def numerical_failure_site(exc):
    """The pinned site id if `exc` is an accepted numerical failure, else None.

    Exact type identity (subclasses never match), full-match message, exact cause type."""
    key = (type(exc).__module__, type(exc).__qualname__)
    msg = str(exc)
    for site, module, qualname, pattern, cause in NUMERICAL_SITES:
        if key != (module, qualname) or re.fullmatch(pattern, msg, flags=re.S) is None:
            continue
        if cause is not None:
            c = exc.__cause__
            if c is None or (type(c).__module__, type(c).__qualname__) != ("builtins", cause):
                continue
        return site
    return None


def numerical_failure(exc):
    """True if `exc` is a pinned CFU_FAILED site; never for M0 itself or a contract error."""
    return numerical_failure_site(exc) is not None


def _failed(t, exc=None):
    if exc is None:
        return {"t": t, "site": POST_STATE_SITE, "type": None,
                "message": "non-finite post-round state"}
    return {"t": t, "site": numerical_failure_site(exc),
            "type": f"{type(exc).__module__}.{type(exc).__qualname__}", "message": str(exc)}


# --- learning phase and retained-only trajectories ------------------------------------------------
def fedavg_all(manifest, dataset, fed_cfg, rounds, save_at, device, hashes_out=None):
    """M0: FedAvg over all clients from theta_init(seed). Returns {round: CPU state}.

    With a list `hashes_out`, weights_sha256 of rounds 0..rounds is appended to it."""
    fed_check_manifest_allowed(fed_cfg, manifest)            # accepted gate (via the view)
    _check_fed_cfg(fed_cfg)
    seed = int(manifest["seed"])
    weights = client_weights(manifest)
    ids = list(weights)
    state = _to(rt.theta_init(seed), device)
    saved = {0: _cpu(state)} if 0 in save_at else {}
    if hashes_out is not None:
        hashes_out.append(weights_sha256(state))
    for t in range(1, rounds + 1):
        uploads = OrderedDict()
        for cid in ids:
            uploads[cid], st = local_train(state, dataset, manifest, cid, t, fed_cfg,
                                           device=device)
            if st["num_examples"] != weights[cid] or st["round"] != t:
                raise IntegrityStop(f"M0 round {t}: client {cid} stats do not match")
        state = fedavg_aggregate(uploads, dict(weights))
        if not _finite(state):
            raise IntegrityStop(f"M0 round {t}: non-finite state")
        if hashes_out is not None:
            hashes_out.append(weights_sha256(state))
        if t in save_at:
            saved[t] = _cpu(state)
    return saved


def retained_only(start_state, start_round, length, save_at, manifest, dataset, fed_cfg,
                  rt_cfg, device, view=None):
    """`length` retained-only rounds at global rounds start_round+1..start_round+length.

    The accepted retraining gate is applied to the source manifest's seed first. With a
    view (Retrain-B), rounds run on the view. Returns {offset: CPU state}.
    """
    rt.check_retrain_seed(rt_cfg, int(manifest["seed"]))
    _check_fed_cfg(fed_cfg)
    m = view if view is not None else manifest
    participants = rt.retained_participants(m)
    weights = rt.retrain_weights(m)
    state = _to(start_state, device)
    saved = {0: _cpu(state)} if 0 in save_at else {}
    for k in range(1, length + 1):
        state, _, _ = rt.retrain_round(state, start_round + k, participants, weights, dataset,
                                       m, fed_cfg, device)
        if not _finite(state):
            raise IntegrityStop(f"retained-only round {start_round + k}: non-finite state")
        if k in save_at:
            saved[k] = _cpu(state)
    return saved


def retrain(manifest, dataset, fed_cfg, rt_cfg, save_at, device, replica=False):
    """Retrain A (replica=False) or Retrain-B (replica=True) from fresh weights.

    Returns ({round: CPU state}, provenance)."""
    rounds = max(save_at)
    if replica:
        view = OrderSeedView(manifest)
        init = rt.theta_init(int(view.base_seed))
        prov = view.provenance
    else:
        view = None
        init = rt.theta_init(int(manifest["seed"]))
        prov = {"kind": "retrain_a", "seed": int(manifest["seed"])}
    prov["theta_init_sha256"] = weights_sha256(init)
    saved = retained_only(init, 0, rounds, set(save_at), manifest, dataset, fed_cfg, rt_cfg,
                          device, view=view)
    return saved, prov


# --- unlearning-phase trajectories ------------------------------------------------------------------
def make_refs(m0_state, m0_identity, manifest, device):
    """omega_pre = M0, omega_ran from the manifest seed (accepted make_references)."""
    return cl.make_references(_to(m0_state, device), m0_identity, int(manifest["seed"]), device)


def _round_core(record):
    out = cr.deterministic_view(record)
    out.pop("global_rng_changed", None)
    return out


def cfu_trajectory(m0_state, t_l, rounds, refs, dataset, manifest, cfg, fed_cfg, device):
    """CFU(c): the accepted cfu_round loop from M0."""
    res = CfuResult(kind="CFU")
    state = _to(m0_state, device)
    prev_sha = weights_sha256(state)
    for t in range(1, rounds + 1):
        try:
            out = cr.cfu_round(state, t, t_l, refs, dataset, manifest, cfg, fed_cfg,
                               device=device, expected_prev_sha256=prev_sha)
        except Exception as exc:              # classified; non-numerical errors re-raised
            if numerical_failure(exc):
                res.failed = _failed(t, exc)
                return res
            raise
        state = out.next_state()
        if not _finite(state):
            res.failed = _failed(t)
            return res
        prev_sha = out.record["post_sha256"]
        res.round_hashes.append(prev_sha)
        res.records.append(_round_core(out.record))
    res.final_state = _cpu(state)
    return res


def cfu_w_round(state_prev, t, t_l, refs, dataset, manifest, cfg, fed_cfg, device):
    """Alg. 1 lines 7-21 for round t (no generators, prior or calibration)."""
    cfu_check_manifest_allowed(cfg, manifest)                # accepted CFU gate (via the view)
    _check_fed_cfg(fed_cfg)
    r = t_l + t
    prev_sha = weights_sha256(state_prev)
    leaver = str(leaver_id(manifest))
    retained = [str(c) for c in retained_client_ids(manifest)]
    leaver_state, leaver_stats = cl.leaver_update(state_prev, refs, dataset, manifest, r, cfg,
                                                  device=device, expected_start_sha256=prev_sha)
    uploads = OrderedDict()
    retained_sha = OrderedDict()
    for cid in retained:
        uploads[cid], _ = local_train(state_prev, dataset, manifest, cid, r, fed_cfg,
                                      device=device)
        retained_sha[cid] = weights_sha256(uploads[cid])
    uploads[leaver] = leaver_state
    weights = client_weights(manifest)
    if set(uploads) != set(weights):
        raise IntegrityStop("CFU_W uploads do not match the manifest clients")
    new = fedavg_aggregate(uploads, weights)
    if weights_sha256(state_prev) != prev_sha:
        raise IntegrityStop("CFU_W round modified its input state")
    leaver_stats = {k: v for k, v in leaver_stats.items() if k != "seconds"}
    record = {"t": t, "global_round": r, "prev_sha256": prev_sha,
              "post_sha256": weights_sha256(new), "leaver_id": leaver,
              "leaver_upload_sha256": weights_sha256(leaver_state),
              "retained_upload_sha256": dict(retained_sha),
              "p_u": weights[leaver] / sum(weights.values()),
              "leaver": json.loads(json.dumps(leaver_stats, default=str))}
    return new, record


def cfu_w_trajectory(m0_state, t_l, rounds, refs, dataset, manifest, cfg, fed_cfg, device):
    res = CfuResult(kind="CFU_W")
    state = _to(m0_state, device)
    for t in range(1, rounds + 1):
        try:
            state, rec = cfu_w_round(state, t, t_l, refs, dataset, manifest, cfg, fed_cfg,
                                     device)
        except Exception as exc:
            if numerical_failure(exc):
                res.failed = _failed(t, exc)
                return res
            raise
        if not _finite(state):
            res.failed = _failed(t)
            return res
        res.round_hashes.append(rec["post_sha256"])
        res.records.append(rec)
    res.final_state = _cpu(state)
    return res


def deterministic_equal(a, b):
    """Two CfuResults agree in every final hash, round hash and round record."""
    if a.kind != b.kind or (a.failed is None) != (b.failed is None):
        return False
    if a.failed is not None:
        return a.failed == b.failed
    return (weights_sha256(a.final_state) == weights_sha256(b.final_state)
            and a.round_hashes == b.round_hashes
            and json.dumps(a.records, sort_keys=True) == json.dumps(b.records, sort_keys=True))


def is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
