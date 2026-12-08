"""Retrained reference model M_RT: in-memory retraining core (F11.1). Development only.

Approved F11 proposal, Revision 2 (R-1 to R-7, R-14 to R-17, R-21 to R-23, R-25).

M_RT is the model the accepted FedAvg learning phase would have produced had the leaving
client never participated:
  participants  the 9 retained clients of the manifest, original ids, ascending (R-5)
  data          their manifest `train` lists; the leaver's `train` and `val` are never read
  recipe        the accepted FedAvg recipe unchanged (configs/fedavg.json, D11 as recorded:
                proposed), via the accepted src.client.local_train (R-1)
  weights       n_i / sum_{j != u} n_j, via fedavg.client_weights(manifest, retained) and the
                accepted fedavg_aggregate (R-6)
  init          theta_init = build_model(seed=manifest seed): the same untrained weights
                M0's round 0 started from, built fresh (R-3); never a trained state
  batch order   D8.1 at (round t, original client id), unchanged (R-4)
  evaluation    per round (0..R): retained clients' `val` lists only, report only; no test
                split, no leaver data (R-7). Leaver and test metrics are computed later,
                outside this module.
Data path: the accepted DataLoader path only (R-25); a GPU-resident DeviceSplit is refused.

Not here: files, checkpoints, a runner, resume (F11.2); comparison and ToW (F11.3); any
calibration or evaluation run. The gate refuses every seed set other than development
before the dataset is touched. D9 (T_l) is reserved and D10 reserved; D11 is proposed;
this module records those statuses and changes none of them.

Interpretation: see INTERPRETATION. M_RT is a reference, not evidence of forgetting.
"""

import copy
import hashlib
import json
import math
import time
from collections import OrderedDict
from pathlib import Path

import torch

from src.checkpoint import weights_sha256
from src.client import local_train
from src.config import recipe_sha256, seed_set_of, validate_config
from src.data import leaver_id, make_client_loader, retained_client_ids, verify_manifest_dataset
from src.evaluate import evaluate_loader
from src.fedavg import client_weights, fedavg_aggregate
from src.gpu_data import DeviceSplit
from src.model import CNN3, build_model
from src.partition import canonical_json, manifest_hash, validate_partition

SCHEMA = 1
KIND = "f11_retrain_core"
REPORT_ONLY = "report_only"
VOLATILE = ("timing",)
NUM_CLIENTS = 10
FEDAVG_RECIPE_SHA256 = "45dbb4a00a3e00e1dafe866792978e21dcff102761e11223692cd3fb6896c661"
TIMING_NOTE = "diagnostic only; not a performance measurement"
INTERPRETATION = (
    "M_RT is a retrained reference: FedAvg on the retained clients only, from fresh "
    "untrained weights. It is one sample of retraining. Closeness of another model to it "
    "in accuracy is not evidence that information about the leaver's data has been "
    "removed.")
RT_CONFIG_FIXED = {
    "schema_version": 1,
    "config_name": "retrain_dev_v1",
    "purpose": "development",
    "allowed_seed_sets": ["development"],
    "engine": "fedavg_retrain_reference",
    "fedavg_config": "configs/fedavg.json",
    "fedavg_recipe_sha256": FEDAVG_RECIPE_SHA256,
    "participants": "manifest_retained_clients",
    "excluded": "manifest_leaver",
    "aggregation_weights": "num_train_over_participants",
    "initialization": "build_model_manifest_seed_init_stream",
    "batch_order": "d8_1_original_client_ids",
    "per_round_evaluation": "retained_val_only_rounds_0_to_R",
    "data_path": "loader",
    "max_rounds": 200,
    "t_l": None,
    "decision_status": {"D9": "reserved", "D10": "reserved", "D11": "proposed"},
}
RECORD_KEYS = ("schema", "kind", "use", "interpretation", "identity", "participants",
               "excluded_client", "excluded_num_train", "weights", "theta_init_sha256",
               "rounds_requested", "rounds", "final_sha256", "timing")


class RetrainError(RuntimeError):
    """A retraining contract, gate or integrity check failed; nothing was returned."""


# --- configuration and gate ------------------------------------------------------------------
def validate_retrain_config(rt_cfg):
    """Exact keys; every value fixed for F11.1 (development only); `note` a non-empty str."""
    if not isinstance(rt_cfg, dict):
        raise RetrainError("retrain config must be a JSON object")
    want = set(RT_CONFIG_FIXED) | {"note"}
    if set(rt_cfg) != want:
        raise RetrainError(f"retrain config keys {sorted(rt_cfg)} != {sorted(want)}")
    for key, val in RT_CONFIG_FIXED.items():
        if canonical_json(rt_cfg[key]) != canonical_json(val):
            raise RetrainError(f"retrain config {key} = {rt_cfg[key]!r}; F11.1 requires {val!r}")
    if not (isinstance(rt_cfg["note"], str) and rt_cfg["note"].strip()):
        raise RetrainError("retrain config note must be a non-empty string")
    return True


def retrain_config_sha256(rt_cfg):
    return hashlib.sha256(canonical_json(rt_cfg).encode("ascii")).hexdigest()


def load_retrain_config(path):
    raw = Path(path).read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    validate_retrain_config(cfg)
    return cfg, {"config_path": Path(path).as_posix(), "config_sha256": retrain_config_sha256(cfg),
                 "file_sha256": hashlib.sha256(raw).hexdigest()}


def check_retrain_seed(rt_cfg, seed):
    """Seed set of `seed`, or PermissionError. Evaluation is always refused."""
    validate_retrain_config(rt_cfg)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RetrainError(f"seed must be an int, got {seed!r}")
    seed_set = seed_set_of(seed)
    if seed_set == "evaluation":
        raise PermissionError(f"seed {seed} is an evaluation seed: refused until Gate C")
    if seed_set not in rt_cfg["allowed_seed_sets"]:
        raise PermissionError(f"{rt_cfg['config_name']} may not run on {seed_set} seed {seed}")
    return seed_set


def _check_fed_cfg(fed_cfg, rt_cfg):
    validate_config(fed_cfg)
    got = recipe_sha256(fed_cfg)
    if got != FEDAVG_RECIPE_SHA256 or got != rt_cfg["fedavg_recipe_sha256"]:
        raise RetrainError("fed_cfg is not the frozen FedAvg recipe (D11, as recorded)")
    return got


# --- participants, weights, initialization ------------------------------------------------------
def _check_manifest(manifest):
    try:
        validate_partition(manifest)
    except AssertionError as exc:
        raise RetrainError(f"manifest does not validate: {exc}") from exc
    if manifest_hash(manifest) != manifest.get("manifest_sha256"):
        raise RetrainError("manifest canonical hash does not match its recorded hash")


def retained_participants(manifest):
    """The 9 retained client ids, ascending; the leaver is never among them."""
    leaver = str(leaver_id(manifest))
    clients = sorted((str(c) for c in manifest["clients"]), key=int)
    retained = [str(c) for c in retained_client_ids(manifest)]
    if len(clients) != NUM_CLIENTS or leaver not in clients:
        raise RetrainError(f"manifest must hold {NUM_CLIENTS} clients including the leaver")
    if leaver in retained or len(retained) != NUM_CLIENTS - 1 or \
            retained != [c for c in clients if c != leaver]:
        raise RetrainError("retained clients are not exactly the non-leaving clients")
    return retained


def retrain_weights(manifest):
    """{i: num_train(i)} for the retained clients (fedavg_aggregate normalises by their sum)."""
    weights = client_weights(manifest, client_ids=retained_participants(manifest))
    for cid, w in weights.items():
        if w != int(manifest["clients"][cid]["num_train"]) or w <= 0:
            raise RetrainError(f"weight of client {cid} differs from its num_train")
    return weights


def theta_init(seed):
    """Fresh, untrained CNN3 weights from stream ('init',): M0's round-0 weights."""
    state = build_model(seed=int(seed)).state_dict()
    return OrderedDict((k, v.detach().clone()) for k, v in state.items())


# --- one round ---------------------------------------------------------------------------------
def _round(state, t, participants, weights, dataset, manifest, fed_cfg, device):
    """Local training of `participants` from `state` at round t, then FedAvg over them."""
    uploads, stats, seconds = OrderedDict(), OrderedDict(), OrderedDict()
    t0 = time.perf_counter()
    for cid in participants:
        upload, st = local_train(state, dataset, manifest, cid, t, fed_cfg, device=device)
        if st["num_examples"] != weights[cid] or st["round"] != t or st["client_id"] != cid:
            raise RetrainError(f"client {cid}: local_train stats do not match round {t}")
        uploads[cid] = upload
        seconds[cid] = st["seconds"]
        stats[cid] = {k: st[k] for k in ("num_examples", "num_batches", "sum_loss", "mean_loss")}
    t1 = time.perf_counter()
    new = fedavg_aggregate(uploads, dict(weights))
    return new, stats, {"local_s": t1 - t0, "aggregate_s": time.perf_counter() - t1,
                        "clients": seconds}


def retrain_round(state, t, participants, weights, dataset, manifest, fed_cfg, device="cpu"):
    """One M_RT round. `participants` must be exactly the manifest's retained clients."""
    want = retained_participants(manifest)
    if list(participants) != want:
        raise RetrainError(f"participants {list(participants)} != retained clients {want}")
    if dict(weights) != dict(retrain_weights(manifest)):
        raise RetrainError("weights are not the retained clients' num_train")
    if isinstance(t, bool) or not isinstance(t, int) or t < 1:
        raise RetrainError(f"round t must be an int >= 1, got {t!r}")
    return _round(state, t, want, weights, dataset, manifest, fed_cfg, device)


def _fedavg_rounds(state0, participants, weights, rounds, dataset, manifest, fed_cfg, device,
                   keep_states=False):
    """PRIVATE, test-only (R-17): FedAvg over an explicit participant list from state0.

    Used only by the F11.1 fixture to reproduce the frozen F7 run with all 10 clients.
    Production code never calls it; the public API derives the participants itself.
    """
    state = OrderedDict((k, v.to(device)) for k, v in state0.items())
    history = [{"t": 0, "weights_sha256": weights_sha256(state), "clients": {}}]
    states = [state] if keep_states else None
    for t in range(1, rounds + 1):
        state, stats, _ = _round(state, t, list(participants), weights, dataset, manifest,
                                 fed_cfg, device)
        history.append({"t": t, "weights_sha256": weights_sha256(state), "clients": stats})
        if keep_states:
            states.append(state)
    return state, history, states


# --- retained validation (report only) ------------------------------------------------------------
def _eval_model(state, device):
    """Eval copy built without a seeding call (no CUDA reseed); frozen."""
    with torch.random.fork_rng(devices=[]):
        model = CNN3(num_classes=10, feature_dim=256)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def retained_val_counts(state, participants, dataset, manifest, fed_cfg, device="cpu"):
    """Counts on the retained clients' `val` lists only (accepted loader and counter)."""
    want = retained_participants(manifest)
    if list(participants) != want:
        raise RetrainError("validation is restricted to the retained clients")
    model = _eval_model(state, device)
    batch = fed_cfg["evaluation"]["batch_size"]
    per = OrderedDict()
    tot = {"n": 0, "correct": 0, "loss_sum": 0.0}
    for cid in want:
        n_val = int(manifest["clients"][cid]["num_val"])
        if n_val == 0:
            per[cid] = {"n": 0, "correct": 0, "loss_sum": 0.0}
            continue
        loader = make_client_loader(dataset, manifest, cid, "val", batch_size=batch, device=device)
        g = torch.Generator(device="cpu")
        g.manual_seed(0)
        loader.generator = g                     # global RNG untouched by the loader
        c = evaluate_loader(model, loader, device)
        if c["n"] != n_val:
            raise RetrainError(f"client {cid}: evaluated {c['n']} val examples, manifest {n_val}")
        per[cid] = {"n": c["n"], "correct": c["correct"], "loss_sum": c["loss_sum"]}
        for k in tot:
            tot[k] += per[cid][k]
    pooled = {"n": tot["n"], "correct": tot["correct"],
              "acc": tot["correct"] / tot["n"] if tot["n"] else None,
              "loss": tot["loss_sum"] / tot["n"] if tot["n"] else None,
              "loss_sum": tot["loss_sum"]}
    return {"use": REPORT_ONLY, "per_client": per, "pooled": pooled}


# --- the public entry point --------------------------------------------------------------------------
def deterministic_view(record):
    out = copy.deepcopy(record)
    for key in VOLATILE:
        out.pop(key, None)
    return out


def deterministic_json(record):
    return canonical_json(deterministic_view(record))


def retrain_in_memory(manifest, dataset, fed_cfg, rt_cfg, rounds, device="cpu"):
    """Train M_RT for `rounds` rounds in memory. Returns (final state, record).

    The participants, weights and initial state are derived here from the manifest; the
    caller cannot pass them. The caller runs src.env.configure_determinism() first.
    """
    seed_set = check_retrain_seed(rt_cfg, manifest["seed"])    # gate before anything else
    fed_recipe = _check_fed_cfg(fed_cfg, rt_cfg)
    if isinstance(rounds, bool) or not isinstance(rounds, int) \
            or not 1 <= rounds <= rt_cfg["max_rounds"] \
            or rounds > fed_cfg["rounds"]["pilot_rounds"]:
        raise RetrainError(f"rounds must be an int in 1..{rt_cfg['max_rounds']}")
    if isinstance(dataset, DeviceSplit):
        raise RetrainError("the GPU-resident data path is not authorized before D10 (R-25)")
    _check_manifest(manifest)
    try:
        verify_manifest_dataset(manifest, dataset)            # labels digest and histograms
    except ValueError as exc:
        raise RetrainError(f"dataset does not match the manifest: {exc}") from exc
    participants = retained_participants(manifest)
    weights = retrain_weights(manifest)
    leaver = str(leaver_id(manifest))
    seed = int(manifest["seed"])
    manifest_canon = canonical_json(manifest)
    dev = torch.device(device)

    start = time.perf_counter()
    state = OrderedDict((k, v.to(dev)) for k, v in theta_init(seed).items())
    init_sha = weights_sha256(state)
    t0 = time.perf_counter()
    val = retained_val_counts(state, participants, dataset, manifest, fed_cfg, dev)
    rounds_rec = [{"t": 0, "weights_sha256": init_sha, "clients": {}, "retained_val": val}]
    timing_rounds = [{"t": 0, "eval_s": time.perf_counter() - t0}]
    for t in range(1, rounds + 1):
        r0 = time.perf_counter()
        state, stats, tm = retrain_round(state, t, participants, weights, dataset, manifest,
                                         fed_cfg, dev)
        e0 = time.perf_counter()
        val = retained_val_counts(state, participants, dataset, manifest, fed_cfg, dev)
        tm["eval_s"] = time.perf_counter() - e0
        tm["round_s"] = time.perf_counter() - r0
        rounds_rec.append({"t": t, "weights_sha256": weights_sha256(state), "clients": stats,
                           "retained_val": val})
        timing_rounds.append(dict(t=t, **tm))
    if canonical_json(manifest) != manifest_canon:
        raise RetrainError("the manifest was modified during retraining")

    record = {
        "schema": SCHEMA, "kind": KIND, "use": REPORT_ONLY, "interpretation": INTERPRETATION,
        "identity": {"seed": seed, "seed_set": seed_set,
                     "manifest_sha256": manifest["manifest_sha256"],
                     "retrain_config_sha256": retrain_config_sha256(rt_cfg),
                     "fedavg_recipe_sha256": fed_recipe, "device": str(dev),
                     "data_path": rt_cfg["data_path"],
                     "decision_status": dict(rt_cfg["decision_status"])},
        "participants": list(participants), "excluded_client": leaver,
        "excluded_num_train": int(manifest["clients"][leaver]["num_train"]),
        "weights": dict(weights), "theta_init_sha256": init_sha,
        "rounds_requested": rounds, "rounds": rounds_rec,
        "final_sha256": weights_sha256(state),
        "timing": {"unit": "seconds", "note": TIMING_NOTE, "rounds": timing_rounds,
                   "total": time.perf_counter() - start},
    }
    try:
        record = json.loads(json.dumps(record, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise RetrainError(f"retrain record is not finite plain JSON data: {exc}") from exc
    if tuple(record) != RECORD_KEYS or not math.isfinite(record["timing"]["total"]):
        raise RetrainError("retrain record does not match schema 1")
    return state, record
