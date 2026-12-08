"""Frozen FedAvg configuration: loading, strict validation, hashing, run permissions (F1).

    python -m src.config configs/fedavg.json

Two hashes are recorded in every future checkpoint:
  config_sha256  SHA-256 of the canonical JSON of the whole validated config.
  recipe_sha256  SHA-256 of the sections that change trained weights only
                 (data, model, federation, local_training). Two runs with equal
                 recipe hashes, manifest and seed produce identical weights at every
                 round, so a pilot checkpoint may be reused as pretraining only if its
                 recipe hash equals the main run's.
Canonical JSON is the one used for manifest hashes (src.partition.canonical_json).

Validation is strict: no unknown or missing keys, exact types (0.0 is not 0, so the
hash cannot drift), and the values fixed by the decision log (FROZEN) must match.
Changing a frozen value is a decision-log entry plus a code change, never a config edit.

Run permissions: a config lists the seed sets it may be used with. Evaluation seeds
(201-210) are refused by every config until Gate C; no evaluation config exists yet.
"""

import argparse
import hashlib
import json
from pathlib import Path

from src.partition import canonical_json

SEEDS_PATH = Path("configs/seeds.json")
RECIPE_SECTIONS = ("data", "model", "federation", "local_training")
PURPOSES = ("development", "calibration_pilot")   # "evaluation" is added at Gate C
SEED_SETS = ("development", "calibration", "evaluation")

# Schema: section -> {key: type}. bool is checked before int (bool is an int in Python).
SCHEMA = {
    None: {"schema_version": int, "config_name": str, "purpose": str,
           "allowed_seed_sets": list, "decisions": list, "data": dict, "model": dict,
           "federation": dict, "local_training": dict, "rounds": dict,
           "evaluation": dict, "checkpoints": dict, "provenance": dict},
    "data": {"dataset": str, "num_clients": int, "val_fraction": float,
             "augmentation": bool, "normalization": str},
    "model": {"arch": str, "norm": str, "feature_dim": int, "init_stream": str},
    "federation": {"participation": str, "clients_per_round": int, "client_order": str,
                   "aggregation": str, "aggregation_dtype": str},
    "local_training": {"epochs": int, "batch_size": int, "drop_last": bool,
                       "batch_order": str, "optimizer": str, "lr": float,
                       "momentum": float, "dampening": float, "nesterov": bool,
                       "weight_decay": float, "lr_schedule": str, "optimizer_state": str,
                       "loss": str, "grad_clip": type(None), "precision": str,
                       "amp": bool},
    "rounds": {"pilot_rounds": int, "t_l": (int, type(None)), "t_l_candidates": list,
               "t_l_rule": dict, "pilots": dict},
    "evaluation": {"batch_size": int, "val_every": int, "test_every": int,
                   "decision_metric": str, "also_logged": list, "test_set_use": str},
    "checkpoints": {"save_round_0": bool, "every": int, "save_final": bool,
                    "contents": str},
}

# Values fixed by the plan and decision log. Key: (section, key).
FROZEN = {
    (None, "schema_version"): 1,
    ("data", "dataset"): "CIFAR-10",
    ("data", "num_clients"): 10,
    ("data", "val_fraction"): 0.1,                       # D8
    ("data", "augmentation"): False,                     # D7
    ("data", "normalization"): "cifar10_train_mean_std", # D7
    ("model", "arch"): "cnn3",
    ("model", "norm"): "groupnorm",                      # D5
    ("model", "feature_dim"): 256,                       # D8
    ("model", "init_stream"): "init",                    # D8
    ("federation", "participation"): "full",
    ("federation", "clients_per_round"): 10,
    ("federation", "client_order"): "ascending_id",
    ("federation", "aggregation"): "fedavg_num_train_weighted",
    ("federation", "aggregation_dtype"): "float64",
    ("local_training", "epochs"): 1,                     # plan C35
    ("local_training", "batch_size"): 64,                # plan C35
    ("local_training", "drop_last"): False,              # D8.1
    ("local_training", "batch_order"): "D8.1",
    ("local_training", "optimizer"): "sgd",              # plan C35
    ("local_training", "lr"): 0.01,                      # plan config, fl.lr
    ("local_training", "momentum"): 0.9,                 # plan config, fl.momentum
    ("local_training", "dampening"): 0.0,
    ("local_training", "nesterov"): False,
    ("local_training", "weight_decay"): 0.0,             # reconstruction choice
    ("local_training", "lr_schedule"): "constant",
    ("local_training", "optimizer_state"): "reset_each_round",
    ("local_training", "loss"): "cross_entropy_mean",
    ("local_training", "grad_clip"): None,
    ("local_training", "precision"): "float32",          # D6
    ("local_training", "amp"): False,                    # D6
    ("rounds", "pilot_rounds"): 200,
    ("rounds", "t_l_candidates"): [100, 150, 200],
    ("rounds", "t_l_rule"): {"metric": "weighted_val_acc_all_clients",
                             "moving_average": 5, "lookback": 20,
                             "threshold_pp": 1.0, "must_hold_in_every_pilot": True},
    ("rounds", "pilots"): {"seeds": [101, 102], "alphas": [0.5, 0.1]},
    ("evaluation", "decision_metric"): "weighted_val_acc_all_clients",
    ("evaluation", "test_set_use"): "report_only",
    ("checkpoints", "save_round_0"): True,
    ("checkpoints", "save_final"): True,
    ("checkpoints", "contents"): "state_dict_cpu_only",
}


def _type_ok(value, expected):
    expected = expected if isinstance(expected, tuple) else (expected,)
    if isinstance(value, bool):
        return bool in expected
    return isinstance(value, expected)


def _same(a, b):
    """Equality that also requires identical JSON types (0.0 != 0, True != 1)."""
    return canonical_json(a) == canonical_json(b)


def validate_config(cfg):
    """Raise ValueError on any schema, type, frozen-value or consistency violation."""
    errors = []
    for section, fields in SCHEMA.items():
        block = cfg if section is None else cfg.get(section)
        if not isinstance(block, dict):
            errors.append(f"section {section!r} missing or not an object")
            continue
        missing = sorted(set(fields) - set(block))
        unknown = sorted(set(block) - set(fields))
        if missing:
            errors.append(f"{section or 'top level'}: missing keys {missing}")
        if unknown:
            errors.append(f"{section or 'top level'}: unknown keys {unknown}")
        for key, expected in fields.items():
            if key in block and not _type_ok(block[key], expected):
                errors.append(f"{section or 'top'}.{key}: type {type(block[key]).__name__}")
    if errors:
        raise ValueError("invalid config:\n  " + "\n  ".join(errors))

    for (section, key), expected in FROZEN.items():
        got = cfg[key] if section is None else cfg[section][key]
        if not _same(got, expected):
            errors.append(f"{section or 'top'}.{key} = {got!r}; frozen value is {expected!r}")

    if cfg["purpose"] not in PURPOSES:
        errors.append(f"purpose {cfg['purpose']!r} not in {PURPOSES} "
                      "(evaluation configs are defined at Gate C, after D9)")
    sets = cfg["allowed_seed_sets"]
    if not sets or len(set(sets)) != len(sets) or not set(sets) <= set(SEED_SETS):
        errors.append(f"allowed_seed_sets {sets!r} invalid")
    if "evaluation" in sets:
        errors.append("evaluation seeds are not allowed before Gate C")
    if cfg["purpose"] == "development" and sets != ["development"]:
        errors.append("a development config may only use the development seed set")

    rounds = cfg["rounds"]
    if rounds["t_l"] is not None and rounds["t_l"] not in rounds["t_l_candidates"]:
        errors.append(f"t_l {rounds['t_l']} not in candidates {rounds['t_l_candidates']}")
    every = cfg["checkpoints"]["every"]
    if every < 1 or rounds["pilot_rounds"] % every:
        errors.append("checkpoints.every must divide pilot_rounds")
    if any(t % every for t in rounds["t_l_candidates"]):
        errors.append("every T_l candidate must be a checkpoint round")
    ev = cfg["evaluation"]
    if ev["batch_size"] < 1 or ev["val_every"] != 1 or ev["test_every"] < 1:
        errors.append("evaluation: batch_size >= 1, val_every == 1 (the T_l rule needs "
                      "every round), test_every >= 1")
    if errors:
        raise ValueError("invalid config:\n  " + "\n  ".join(errors))
    return True


def config_sha256(cfg):
    return hashlib.sha256(canonical_json(cfg).encode("ascii")).hexdigest()


def recipe_sha256(cfg):
    recipe = {name: cfg[name] for name in RECIPE_SECTIONS}
    return hashlib.sha256(canonical_json(recipe).encode("ascii")).hexdigest()


def load_config(path):
    """Load and validate; returns (cfg, info) with both hashes and the file hash."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    validate_config(cfg)
    info = {"config_path": Path(path).as_posix(),
            "config_sha256": config_sha256(cfg),
            "recipe_sha256": recipe_sha256(cfg),
            "file_sha256": hashlib.sha256(raw).hexdigest()}
    return cfg, info


def seed_set_of(seed, seeds_path=SEEDS_PATH):
    seeds = json.loads(Path(seeds_path).read_text(encoding="utf-8"))
    found = [name for name in SEED_SETS if int(seed) in seeds.get(name, [])]
    if len(found) != 1:
        raise ValueError(f"seed {seed} belongs to {found or 'no'} seed set(s)")
    return found[0]


def check_manifest_allowed(cfg, manifest, seeds_path=SEEDS_PATH):
    """Return the manifest's seed set; PermissionError if this config may not use it."""
    seed_set = seed_set_of(manifest["seed"], seeds_path)
    if seed_set not in cfg["allowed_seed_sets"]:
        raise PermissionError(f"config {cfg['config_name']!r} ({cfg['purpose']}) may not "
                              f"run on {seed_set} seed {manifest['seed']}")
    return seed_set


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", default="configs/fedavg.json")
    args = parser.parse_args()
    cfg, info = load_config(args.path)
    for key, value in info.items():
        print(f"{key:<15} {value}")
    print(f"{'purpose':<15} {cfg['purpose']}  seed sets {cfg['allowed_seed_sets']}")
    print("CONFIG CHECK PASSED")


if __name__ == "__main__":
    main()
