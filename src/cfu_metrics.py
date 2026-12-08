"""CFU metrics: deterministic, report-only evaluation of one model state (F10.5).

Development only (seed 42). Approved F10.5 proposal and Revision 1 (M1-M16, Q1-Q10).

Primary metrics (paper Sec. V-A-3; plan C4, C36; config metrics.*):
  ACC_u     accuracy on the leaver's manifest `train` list D_u          denominator n_u
  ACC_r     POOLED accuracy on the retained clients' `train` lists D_r  denominator sum n_i
  ACC_test  accuracy on the CIFAR-10 test split (10,000)                report only (D11)
Diagnostics (report only; never a substitute for the primary metrics):
  acc_r_client_mean  unweighted mean of the 9 retained per-client training accuracies
  per_client_train   every client's training-list counts, by role
  per_class          leaver_train, retained_train and test: n, correct, loss_sum, acc
                     (acc is null when n = 0); class-macro over classes with n > 0
  validation         the manifest `val` lists (held-out client data): leaver_val,
                     retained_val (pooled), all_clients_val (pooled), per_client_val
Accuracy is a fraction in [0, 1]; counts are always stored.

Inference: a private CNN3 copy, constructed on CPU under torch.random.fork_rng(devices=[])
without any seeding call, loaded, moved, eval(), requires_grad_(False); batches of
fed_cfg evaluation.batch_size in manifest order through a DataLoader with a private
generator; counts by the accepted src.evaluate.evaluate_loader (F4) unchanged. The
Python, NumPy, torch CPU and torch CUDA RNG states are compared before and after every
evaluation and must be identical; the input state must be unchanged.

Separation: this module returns measurements only. It never compares states, selects,
ranks, thresholds or decides; no CFU stage imports it. Records carry use: report_only.

Interpretation: see INTERPRETATION. Accuracy is not evidence of forgetting.
"""

import copy
import hashlib
import json
import random
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.cfu_config import (FEDAVG_RECIPE_SHA256, cfu_config_sha256, cfu_recipe_sha256,
                            check_fedavg_link, check_manifest_allowed, check_seed_allowed,
                            validate_cfu_config, value)
from src.checkpoint import weights_sha256
from src.config import recipe_sha256, validate_config
from src.data import leaver_id, retained_client_ids, verify_manifest_dataset
from src.evaluate import evaluate_loader
from src.model import CNN3
from src.partition import canonical_json, labels_digest, manifest_hash, validate_partition

SCHEMA = 1
KIND = "cfu_metrics"
REPORT_ONLY = "report_only"
DIAGNOSTIC_USE = "report_only_diagnostic"
VOLATILE = ("timing",)
NUM_CLASSES = 10
TEST_SIZE = 10_000
TEST_PER_CLASS = 1_000
HEAD_KEYS = ("head.weight", "head.bias")
ROLES = ("pre_unlearning", "cfu_round")
PHASES = {"pre_unlearning": ("start",), "cfu_round": ("pre_calibration", "post_calibration")}
SERIES = {"start": "primary", "post_calibration": "primary", "pre_calibration": "diagnostic"}
LABEL_KEYS = ("role", "t", "t_l", "global_round", "phase", "series", "state_sha256",
              "prev_sha256")
SOURCE_TYPES = ("checkpoint", "cfu_round_record")
MARKER_EXCLUSION = "none (unmarked development fixture)"
VALIDATION_NOTE = "held-out client data; not ACC_u or ACC_r"
TIMING_NOTE = "diagnostic only; not a performance measurement"
EVAL_PROTOCOL = {"order": "manifest_order", "dtype": "float32", "tie_rule": "lowest_class_index",
                 "loss": "cross_entropy_float32_per_sample_float64_sums",
                 "counter": "src.evaluate.evaluate_loader (F4, unchanged)",
                 "model_copy": "CNN3 under torch.random.fork_rng(devices=[]), no seeding"}
RECORD_KEYS = ("schema", "kind", "use", "interpretation", "series", "identity", "eval_sets",
               "label", "state", "source", "metrics", "checks", "timing")
INTERPRETATION = (
    "These are accuracy measurements of one model state. ACC_u is accuracy on the leaver's "
    "training data; a low or decreasing ACC_u is not evidence of unlearning. The retrained "
    "reference is generally far from zero on these data, accuracy can fall through general "
    "damage to the model, and forgetting is assessed only later, against retraining (ToW, "
    "Eq. 35) and independent verification.")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MetricsError(RuntimeError):
    """An integrity, contract or determinism check failed; no record was returned."""


# --- helpers ----------------------------------------------------------------------------------
def _sha(obj):
    return hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()


def _hex(name, v):
    if not (isinstance(v, str) and _HEX64.match(v)):
        raise MetricsError(f"{name} must be a 64-hex SHA-256, got {v!r}")


def _int(name, v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise MetricsError(f"{name} must be an int, got {v!r}")
    return v


def extractor_sha256(state):
    return weights_sha256(OrderedDict((k, v) for k, v in state.items() if k not in HEAD_KEYS))


def head_sha256(state):
    return weights_sha256(OrderedDict((k, state[k]) for k in HEAD_KEYS))


def deterministic_view(record):
    """Deep copy of `record` without the top-level VOLATILE keys (only "timing")."""
    out = copy.deepcopy(record)
    for key in VOLATILE:
        out.pop(key, None)
    return out


def deterministic_json(record):
    return canonical_json(deterministic_view(record))


def metrics_to_json(record):
    return canonical_json(record)


# --- RNG measurement ----------------------------------------------------------------------------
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


# --- evaluation sets --------------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalSets:
    """Index lists of one manifest, read only; hashed so that any change is detected."""
    seed: int
    seed_set: str
    manifest_sha256: str
    labels_sha256: str
    test_labels_sha256: str
    num_examples: int
    leaver_id: str
    retained_ids: tuple
    train: tuple                 # ((client_id, (index, ...)), ...) ascending id
    val: tuple
    class_counts_train: tuple    # ((client_id, (n_0..n_9)), ...)
    class_counts_val: tuple
    test_class_counts: tuple
    batch_size: int
    cfu_config_sha256: str
    cfu_recipe_sha256: str
    fedavg_recipe_sha256: str
    hashes: tuple                # ((name, sha256), ...)

    def train_of(self, cid):
        return dict(self.train)[cid]

    def val_of(self, cid):
        return dict(self.val)[cid]

    def hash_of(self, name):
        return dict(self.hashes)[name]


def _set_hashes(leaver, retained, train, val):
    tr, va = dict(train), dict(val)
    return (("leaver_train_indices_sha256", _sha(list(tr[leaver]))),
            ("retained_train_indices_sha256", _sha({c: list(tr[c]) for c in retained})),
            ("leaver_val_indices_sha256", _sha(list(va[leaver]))),
            ("retained_val_indices_sha256", _sha({c: list(va[c]) for c in retained})))


def _eval_sets_body(es):
    return {"seed": es.seed, "seed_set": es.seed_set, "manifest_sha256": es.manifest_sha256,
            "labels_sha256": es.labels_sha256, "test_labels_sha256": es.test_labels_sha256,
            "num_examples": es.num_examples, "leaver_id": es.leaver_id,
            "retained_ids": list(es.retained_ids),
            "set_hashes": dict(_set_hashes(es.leaver_id, es.retained_ids, es.train, es.val)),
            "class_counts_train": {c: list(v) for c, v in es.class_counts_train},
            "class_counts_val": {c: list(v) for c, v in es.class_counts_val},
            "test_class_counts": list(es.test_class_counts), "batch_size": es.batch_size,
            "cfu_config_sha256": es.cfu_config_sha256,
            "cfu_recipe_sha256": es.cfu_recipe_sha256,
            "fedavg_recipe_sha256": es.fedavg_recipe_sha256}


def _check_configs(cfg, fed_cfg):
    validate_cfu_config(cfg)
    check_fedavg_link(cfg)
    validate_config(fed_cfg)
    fed_recipe = recipe_sha256(fed_cfg)
    if fed_recipe != FEDAVG_RECIPE_SHA256 or fed_recipe != cfg["fedavg_recipe_sha256"]:
        raise MetricsError("fed_cfg is not the frozen FedAvg recipe (D11)")
    batch = fed_cfg["evaluation"]["batch_size"]
    if _int("evaluation.batch_size", batch) < 1:
        raise MetricsError("evaluation.batch_size must be >= 1")
    return fed_recipe, batch


def _test_labels(test_dataset):
    if getattr(test_dataset, "train", True) is not False:
        raise MetricsError("the test dataset must be the CIFAR-10 test split (train=False)")
    labels = np.asarray(test_dataset.labels, dtype=np.int64)
    if len(test_dataset) != TEST_SIZE or labels.shape != (TEST_SIZE,):
        raise MetricsError(f"the test split must hold {TEST_SIZE} examples")
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    if counts.shape != (NUM_CLASSES,) or not np.all(counts == TEST_PER_CLASS):
        raise MetricsError(f"test class counts are not {TEST_PER_CLASS} each: {counts.tolist()}")
    return labels, tuple(int(c) for c in counts)


def build_eval_sets(manifest, train_dataset, test_dataset, cfg, fed_cfg):
    """Validated, hashed, read-only index lists of `manifest` (no new split is made)."""
    seed = manifest["seed"]
    seed_set = check_seed_allowed(cfg, seed)                 # gate before anything else
    check_manifest_allowed(cfg, manifest)
    _int("seed", seed)
    fed_recipe, batch = _check_configs(cfg, fed_cfg)
    try:
        validate_partition(manifest)
        verify_manifest_dataset(manifest, train_dataset)     # label digest and histograms
    except (AssertionError, ValueError) as exc:
        raise MetricsError(f"manifest does not validate against the training data: {exc}") \
            from exc
    if manifest_hash(manifest) != manifest["manifest_sha256"]:
        raise MetricsError("manifest canonical hash does not match its recorded hash")
    leaver = str(leaver_id(manifest))
    retained = tuple(str(c) for c in retained_client_ids(manifest))
    n_clients = value(cfg, "federation.num_clients")
    if len(manifest["clients"]) != n_clients or len(retained) != n_clients - 1:
        raise MetricsError(f"expected the leaver and {n_clients - 1} retained clients")
    ids = (leaver,) + retained
    order = tuple(sorted(ids, key=int))
    train = tuple((c, tuple(int(i) for i in manifest["clients"][c]["train"])) for c in order)
    val = tuple((c, tuple(int(i) for i in manifest["clients"][c]["val"])) for c in order)
    tr = dict(train)
    if set(tr[leaver]) & set(i for c in retained for i in tr[c]):
        raise MetricsError("leaver and retained training lists overlap")
    for c in order:
        if len(tr[c]) != int(manifest["clients"][c]["num_train"]):
            raise MetricsError(f"client {c}: train list length != num_train")
    test_labels, test_counts = _test_labels(test_dataset)
    es = EvalSets(
        seed=seed, seed_set=seed_set, manifest_sha256=manifest["manifest_sha256"],
        labels_sha256=manifest["labels_sha256"], test_labels_sha256=labels_digest(test_labels),
        num_examples=int(manifest["num_examples"]), leaver_id=leaver, retained_ids=retained,
        train=train, val=val,
        class_counts_train=tuple((c, tuple(int(v) for v in manifest["clients"][c]
                                           ["class_counts_train"])) for c in order),
        class_counts_val=tuple((c, tuple(int(v) for v in manifest["clients"][c]
                                         ["class_counts_val"])) for c in order),
        test_class_counts=test_counts, batch_size=batch,
        cfu_config_sha256=cfu_config_sha256(cfg), cfu_recipe_sha256=cfu_recipe_sha256(cfg),
        fedavg_recipe_sha256=fed_recipe, hashes=())
    hashes = _set_hashes(leaver, retained, train, val)
    body = _eval_sets_body(es)
    return replace(es, hashes=hashes + (("eval_sets_sha256", _sha(body)),))


def _check_eval_sets(es, cfg, fed_recipe, batch):
    if not isinstance(es, EvalSets):
        raise MetricsError("eval_sets must come from build_eval_sets")
    want = dict(_set_hashes(es.leaver_id, es.retained_ids, es.train, es.val))
    got = dict(es.hashes)
    if any(got.get(k) != v for k, v in want.items()) \
            or got.get("eval_sets_sha256") != _sha(_eval_sets_body(es)):
        raise MetricsError("evaluation sets were modified after build_eval_sets")
    if es.cfu_config_sha256 != cfu_config_sha256(cfg) or es.fedavg_recipe_sha256 != fed_recipe \
            or es.batch_size != batch:
        raise MetricsError("configuration differs from the one the evaluation sets were built with")


# --- labels and sources -----------------------------------------------------------------------------
def make_label(role, t, t_l, phase, state_sha256, prev_sha256=None):
    label = {"role": role, "t": t, "t_l": t_l,
             "global_round": (t_l + t) if isinstance(t, int) and isinstance(t_l, int) else None,
             "phase": phase, "series": SERIES.get(phase), "state_sha256": state_sha256,
             "prev_sha256": prev_sha256}
    check_label(label)
    return label


def label_from_round_record(record, phase):
    """Label of state_pre or state_post of an F10.4 round record (values copied, checked)."""
    if record.get("schema") != 1 or record.get("global_round") != record.get("t_l", 0) + \
            record.get("t", 0):
        raise MetricsError("not a consistent F10.4 round record (schema 1)")
    if phase not in PHASES["cfu_round"]:
        raise MetricsError(f"phase {phase!r} is not a cfu_round phase")
    sha = record["pre_sha256"] if phase == "pre_calibration" else record["post_sha256"]
    return make_label("cfu_round", record["t"], record["t_l"], phase, sha, record["prev_sha256"])


def check_label(label):
    if not isinstance(label, dict) or tuple(label) != LABEL_KEYS:
        raise MetricsError(f"label keys must be {LABEL_KEYS}")
    role, phase = label["role"], label["phase"]
    if role not in ROLES or phase not in PHASES[role]:
        raise MetricsError(f"role {role!r} with phase {phase!r} is not allowed")
    t, t_l = _int("t", label["t"]), _int("t_l", label["t_l"])
    if t_l < 1:
        raise MetricsError("t_l must be >= 1")
    if role == "pre_unlearning" and (t != 0 or label["prev_sha256"] is not None):
        raise MetricsError("pre_unlearning states have t = 0 and no prev_sha256")
    if role == "cfu_round":
        if t < 1:
            raise MetricsError("cfu_round states have t >= 1")
        _hex("prev_sha256", label["prev_sha256"])
    if label["global_round"] != t_l + t:
        raise MetricsError("global_round must equal t_l + t")
    if label["series"] != SERIES[phase]:
        raise MetricsError(f"series must be {SERIES[phase]!r} for phase {phase!r}")
    _hex("state_sha256", label["state_sha256"])


def source_from_checkpoint(path, file_sha256):
    _hex("file_sha256", file_sha256)
    return {"type": "checkpoint", "path": str(path), "file_sha256": file_sha256}


def source_from_round_record(record):
    """Identity of an F10.4 record: SHA-256 of its canonical JSON without `timing`."""
    view = {k: v for k, v in record.items() if k != "timing"}
    return {"type": "cfu_round_record",
            "record_sha256": hashlib.sha256(canonical_json(view).encode("ascii")).hexdigest()}


def _check_source(source, label):
    if source is None:
        return None
    if not isinstance(source, dict) or source.get("type") not in SOURCE_TYPES:
        raise MetricsError("source must be None or built by source_from_*")
    want = "checkpoint" if label["role"] == "pre_unlearning" else "cfu_round_record"
    if source["type"] != want:
        raise MetricsError(f"a {label['role']} state needs a {want} source")
    _hex("source hash", source.get("file_sha256") or source.get("record_sha256"))
    return copy.deepcopy(source)


# --- state and model ------------------------------------------------------------------------------
def _expected_schema():
    with torch.random.fork_rng(devices=[]):
        model = CNN3(num_classes=10, feature_dim=256)
    return [(k, tuple(v.shape)) for k, v in model.state_dict().items()]


def _check_state(state, device):
    if not isinstance(state, dict):
        raise MetricsError("state must be a state dict")
    got = [(k, tuple(v.shape)) if torch.is_tensor(v) else (k, None) for k, v in state.items()]
    if got != _expected_schema():
        raise MetricsError("state keys, order or shapes differ from CNN3")
    devices = {v.device for v in state.values()}
    target = torch.device(device)
    if len(devices) != 1:
        raise MetricsError("state is spread over several devices")
    dev = next(iter(devices))
    if dev.type != "cpu" and dev.type != target.type:
        raise MetricsError(f"state is on {dev}; evaluation runs on {target}")
    for k, v in state.items():
        if v.dtype != torch.float32:
            raise MetricsError(f"state {k} is not float32")
        if not bool(torch.isfinite(v).all()):
            raise MetricsError(f"state {k} is not finite")


def _private_model(state, device):
    """Eval copy of `state`; built without any seeding call, so no global RNG changes."""
    with torch.random.fork_rng(devices=[]):
        model = CNN3(num_classes=10, feature_dim=256)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _loader(dataset, indices, batch_size, device):
    """Fixed manifest order, fixed batches, private generator (global RNG untouched)."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    return DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=False,
                      drop_last=False, num_workers=0,
                      pin_memory=torch.device(device).type == "cuda", generator=generator)


# --- counting --------------------------------------------------------------------------------------
def _empty_counts():
    return {"n": 0, "correct": 0, "loss_sum": 0.0,
            "per_class": {"n": [0] * NUM_CLASSES, "correct": [0] * NUM_CLASSES,
                          "loss_sum": [0.0] * NUM_CLASSES}}


def _count(model, dataset, indices, batch_size, device):
    if len(indices) == 0:
        return _empty_counts()
    return evaluate_loader(model, _loader(dataset, indices, batch_size, device), device)


def _summary(c):
    n = c["n"]
    return {"n": n, "correct": c["correct"], "acc": (c["correct"] / n) if n else None,
            "loss_sum": c["loss_sum"], "loss": (c["loss_sum"] / n) if n else None}


def _pool(parts):
    out = _empty_counts()
    for p in parts:
        out["n"] += p["n"]
        out["correct"] += p["correct"]
        out["loss_sum"] += p["loss_sum"]
        for key in ("n", "correct", "loss_sum"):
            out["per_class"][key] = [a + b for a, b in zip(out["per_class"][key],
                                                           p["per_class"][key])]
    return out


def _per_class(c):
    pc = c["per_class"]
    acc = [(k / n) if n else None for k, n in zip(pc["correct"], pc["n"])]
    inc = [y for y in range(NUM_CLASSES) if pc["n"][y] > 0]
    return {"n": list(pc["n"]), "correct": list(pc["correct"]), "loss_sum": list(pc["loss_sum"]),
            "acc": acc, "macro_acc": (sum(acc[y] for y in inc) / len(inc)) if inc else None,
            "classes_included": inc,
            "classes_excluded_zero": [y for y in range(NUM_CLASSES) if pc["n"][y] == 0]}


def _expect(counts, n, per_class, what):
    if counts["n"] != n or counts["per_class"]["n"] != list(per_class):
        raise MetricsError(f"{what}: evaluated counts differ from the manifest "
                           f"(n {counts['n']} vs {n})")


# --- the evaluation ---------------------------------------------------------------------------------
def evaluate_state(state, label, eval_sets, train_dataset, test_dataset, cfg, fed_cfg,
                   device="cpu", source=None):
    """Metrics record of one state. Measurements only; inputs and global RNGs unchanged.

    The caller runs src.env.configure_determinism() first.
    """
    check_seed_allowed(cfg, eval_sets.seed)                 # gate before anything is read
    fed_recipe, batch = _check_configs(cfg, fed_cfg)
    _check_eval_sets(eval_sets, cfg, fed_recipe, batch)
    check_label(label)
    label = copy.deepcopy(label)
    source = _check_source(source, label)
    if getattr(train_dataset, "train", False) is not True \
            or len(train_dataset) != eval_sets.num_examples \
            or labels_digest(np.asarray(train_dataset.labels)) != eval_sets.labels_sha256:
        raise MetricsError("training dataset differs from the one the sets were built from")
    test_labels, _ = _test_labels(test_dataset)
    if labels_digest(test_labels) != eval_sets.test_labels_sha256:
        raise MetricsError("test split differs from the one the sets were built from")
    _check_state(state, device)
    sha = weights_sha256(state)
    if sha != label["state_sha256"]:
        raise MetricsError(f"state {sha} != label {label['state_sha256']}")
    dev = torch.device(device)

    rng_before = _rng_snapshot()
    start = time.perf_counter()
    model = _private_model(state, dev)
    if weights_sha256(model.state_dict()) != sha:
        raise MetricsError("private model copy differs from the state")
    leaver, retained = eval_sets.leaver_id, eval_sets.retained_ids
    cc_train, cc_val = dict(eval_sets.class_counts_train), dict(eval_sets.class_counts_val)
    train_counts, val_counts = OrderedDict(), OrderedDict()
    for cid, idx in eval_sets.train:
        train_counts[cid] = _count(model, train_dataset, idx, batch, dev)
        _expect(train_counts[cid], len(idx), cc_train[cid], f"client {cid} train")
    for cid, idx in eval_sets.val:
        val_counts[cid] = _count(model, train_dataset, idx, batch, dev)
        _expect(val_counts[cid], len(idx), cc_val[cid], f"client {cid} val")
    test_counts = _count(model, test_dataset, range(TEST_SIZE), batch, dev)
    _expect(test_counts, TEST_SIZE, eval_sets.test_class_counts, "test")
    copy_unchanged = weights_sha256(model.state_dict()) == sha
    del model
    total = time.perf_counter() - start
    rng_changed = _rng_changed(rng_before, _rng_snapshot())
    if rng_changed:
        raise MetricsError(f"evaluation changed global RNG states: {rng_changed}")
    if weights_sha256(state) != sha or not copy_unchanged:
        raise MetricsError("the state or its private copy changed during evaluation")

    u = train_counts[leaver]
    r = _pool(train_counts[c] for c in retained)
    acc_u, acc_r, test = _summary(u), _summary(r), _summary(test_counts)
    if not (u["n"] > 0 and r["n"] > 0):
        raise MetricsError("empty leaver or retained training set")
    client_accs = [train_counts[c]["correct"] / train_counts[c]["n"] for c in retained
                   if train_counts[c]["n"] > 0]
    client_mean = sum(client_accs) / len(client_accs) if client_accs else None
    test["use"] = REPORT_ONLY
    per_client_train = OrderedDict(
        (c, dict(role="leaver" if c == leaver else "retained", split="train",
                 **_summary(train_counts[c]))) for c in train_counts)
    validation = {
        "use": DIAGNOSTIC_USE, "note": VALIDATION_NOTE,
        "leaver_val": _summary(val_counts[leaver]),
        "retained_val": _summary(_pool(val_counts[c] for c in retained)),
        "all_clients_val": _summary(_pool(val_counts.values())),
        "per_client_val": OrderedDict(
            (c, dict(role="leaver" if c == leaver else "retained", split="val",
                     **_summary(val_counts[c]))) for c in val_counts),
    }
    record = {
        "schema": SCHEMA, "kind": KIND, "use": REPORT_ONLY, "interpretation": INTERPRETATION,
        "series": label["series"],
        "identity": {"seed": eval_sets.seed, "seed_set": eval_sets.seed_set,
                     "manifest_sha256": eval_sets.manifest_sha256,
                     "labels_sha256": eval_sets.labels_sha256,
                     "test_labels_sha256": eval_sets.test_labels_sha256,
                     "cfu_config_sha256": eval_sets.cfu_config_sha256,
                     "cfu_recipe_sha256": eval_sets.cfu_recipe_sha256,
                     "fedavg_recipe_sha256": eval_sets.fedavg_recipe_sha256,
                     "eval_protocol": dict(EVAL_PROTOCOL, batch_size=batch, device=str(dev))},
        "eval_sets": {"leaver_id": leaver, "retained_ids": list(retained),
                      **dict(eval_sets.hashes), "marker_exclusion": MARKER_EXCLUSION},
        "label": label,
        "state": {"sha256": sha, "extractor_sha256": extractor_sha256(state),
                  "head_sha256": head_sha256(state)},
        "source": source,
        "metrics": {
            "primary": {"acc_u": acc_u, "acc_r": acc_r, "test": test},
            "diagnostics": {
                "use": DIAGNOSTIC_USE,
                "acc_r_client_mean": {"value": client_mean, "clients": len(client_accs)},
                "per_client_train": per_client_train,
                "per_class": {"leaver_train": _per_class(u), "retained_train": _per_class(r),
                              "test": _per_class(test_counts)},
                "validation": validation,
            },
        },
        "checks": {"state_unchanged": True, "model_copy_matches_state": True,
                   "global_rng_changed": [], "counts_match_manifest": True},
        "timing": {"unit": "seconds", "note": TIMING_NOTE, "total": total},
    }
    try:
        record = json.loads(json.dumps(record, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise MetricsError(f"metrics record is not finite plain JSON data: {exc}") from exc
    if tuple(record) != RECORD_KEYS:
        raise MetricsError("metrics record keys differ from schema 1")
    return record
