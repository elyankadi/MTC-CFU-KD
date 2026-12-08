"""CFU engine configuration: strict validation, hashing and the development-only gate (F10.0).

    python -m src.cfu_config configs/cfu_dev.json

Every parameter in the config file is an object {"value", "status", "source"}. The status
says where the value comes from:

  paper        stated in the CFU paper (Jiang et al., IEEE TMC, DOI 10.1109/TMC.2026.3725778)
  plan         decided in the accepted methodology plan (items C1-C40)
  decision     fixed by the frozen decision log (spec/decisions.md)
  approved     approved for F10 on 6 Nov 2026 (F10 proposal Revision 2)
  provisional  development-only placeholder (U1-U6, gamma); NOT an experimental setting

SPEC below fixes, for every key, its type and status, and for every non-provisional key
its exact value. A config cannot relabel a value, change a paper, plan, decision or
approved value, or add or drop a key. Provisional values are type- and range-checked only.

The gate (check_seed_allowed) refuses
  - evaluation seeds always (Gate C has not been reached);
  - every seed set other than "development" while any value is provisional;
  - every seed set the config does not list.
Only the purpose "development" exists. A calibration-selection purpose needs its own,
separately approved config and a code change here; it cannot be enabled by editing a
config file. Nothing in this module trains, evaluates or loads a model.
"""

import argparse
import hashlib
import json
from pathlib import Path

from src.config import SEEDS_PATH, seed_set_of
from src.partition import canonical_json

SCHEMA_VERSION = 1
STATUSES = ("paper", "plan", "decision", "approved", "provisional")
PURPOSES = ("development",)          # no calibration or evaluation purpose exists yet
DEVELOPMENT = "development"
EVALUATION = "evaluation"
ENGINE = "cfu_paper_reconstruction"

# recipe_sha256 of the frozen configs/fedavg.json (D11). Retained clients reuse that recipe.
FEDAVG_RECIPE_SHA256 = "45dbb4a00a3e00e1dafe866792978e21dcff102761e11223692cd3fb6896c661"
FEDAVG_CONFIG_PATH = "configs/fedavg.json"

# Sections that do not change trained weights; excluded from the CFU recipe hash.
NON_RECIPE_PREFIXES = ("metrics.", "checkpoints.", "fixture.")

TOP_LEVEL = {"schema_version": int, "config_name": str, "purpose": str, "engine": str,
             "allowed_seed_sets": list, "decisions": list, "fedavg_config": str,
             "fedavg_recipe_sha256": str, "params": dict, "provisional_keys": list,
             "note": str}
PARAM_FIELDS = ("value", "status", "source")


def _one_of(*options):
    return lambda v: v in options


def _positive(v):
    return v > 0


def _unit_interval(v):
    return 0.0 <= v < 1.0


def _non_negative(v):
    return v >= 0.0


def _betas(v):
    return (len(v) == 2 and all(isinstance(b, float) and not isinstance(b, bool) for b in v)
            and all(0.0 <= b < 1.0 for b in v))


def _fixed(typ, status, value):
    return {"type": typ, "status": status, "value": value}


def _prov(typ, check):
    return {"type": typ, "status": "provisional", "check": check}


# key -> rule. Non-provisional rules carry the only acceptable value.
SPEC = {
    # ---- paper ---------------------------------------------------------------------------
    "federation.num_clients": _fixed(int, "paper", 10),
    "unlearning.rounds": _fixed(int, "paper", 20),
    "contrastive.loss": _fixed(str, "paper", "eq7_model_contrastive"),
    "contrastive.tau": _fixed(float, "paper", 0.07),
    "leaver.start_model": _fixed(str, "paper", "previous_global"),
    "leaver.lr": _fixed(float, "paper", 0.001),
    "aggregation.rule": _fixed(str, "paper", "fedavg_num_train_weighted"),
    "generator.family": _fixed(str, "paper", "two_layer_mlp"),
    "generator.objective": _fixed(str, "paper", "eq5_ce_of_group_head_ensemble"),
    "generator.noise_distribution": _fixed(str, "paper", "standard_normal"),
    "generator.lr": _fixed(float, "paper", 0.001),
    "prior.initial": _fixed(str, "paper", "uniform"),
    "calibration.enabled": _fixed(bool, "paper", True),
    "calibration.loss": _fixed(str, "paper", "eq13"),
    "calibration.gamma_grid": _fixed(list, "paper", [0.2, 0.5, 0.8]),
    # ---- accepted methodology plan ----------------------------------------------------------
    "references.omega_pre": _fixed(str, "plan", "M0"),
    "references.omega_ran": _fixed(str, "plan", "drawn_once_per_run"),
    "contrastive.similarity": _fixed(str, "plan", "cosine"),
    "contrastive.mu": _fixed(float, "plan", 1.0),
    "leaver.loss": _fixed(str, "plan", "mu_times_lcon_lce_zero"),
    "leaver.uses_labels": _fixed(bool, "plan", False),
    "leaver.data_split": _fixed(str, "plan", "train"),
    "leaver.optimizer": _fixed(str, "plan", "sgd"),
    "leaver.batch_size": _fixed(int, "plan", 64),
    "leaver.local_steps": _fixed(str, "plan", "one_pass"),
    "retained.recipe": _fixed(str, "plan", "fedavg_local_training"),
    "aggregation.include_leaver": _fixed(bool, "plan", True),
    "generator.every_round": _fixed(bool, "plan", True),
    "generator.teachers": _fixed(str, "plan", "uploaded_heads_of_group"),
    "generator.label_prior": _fixed(str, "plan", "uniform"),
    "prior.mapping": _fixed(str, "plan", "softmax_over_features_mean_over_k_then_kl"),
    "prior.t_z": _fixed(float, "plan", 1.0),
    "prior.k": _fixed(int, "plan", 64),
    "prior.sign": _fixed(str, "plan", "plus"),
    "prior.sensitivity_sign": _fixed(str, "plan", "minus"),
    "calibration.params": _fixed(str, "plan", "head_only"),
    "calibration.fixed_steps_and_lr": _fixed(bool, "plan", True),
    "calibration.grad_clip": _fixed(bool, "plan", True),
    "calibration.log_head_norm": _fixed(bool, "plan", True),
    "calibration.next_round_from": _fixed(str, "plan", "post_calibration"),
    "metrics.acc_u": _fixed(str, "plan", "leaver_train_split"),
    "metrics.acc_r": _fixed(str, "plan", "retained_train_splits"),
    "metrics.test": _fixed(str, "plan", "report_only"),
    # ---- frozen decision log -----------------------------------------------------------------
    "model.arch": _fixed(str, "decision", "cnn3_groupnorm"),
    "model.representation": _fixed(str, "decision", "relu_projection_256"),
    "data.augmentation": _fixed(bool, "decision", False),
    "numerics.precision": _fixed(str, "decision", "float32_no_amp_deterministic"),
    "seeds.omega_ran_stream": _fixed(str, "decision", "omega_ran"),
    "seeds.generator_stream": _fixed(str, "decision", "generator"),
    # ---- approved for F10 (Revision 2, 6 Nov 2026) ----------------------------------------------
    "data.path": _fixed(str, "approved", "loader"),
    "leaver.batch_order": _fixed(str, "approved", "d8_1_permutation_at_round_t_l_plus_t"),
    "retained.round_index": _fixed(str, "approved", "t_l_plus_t"),
    "checkpoints.pre_calibration_every_round": _fixed(bool, "approved", True),
    "checkpoints.post_calibration_every_round": _fixed(bool, "approved", True),
    "checkpoints.disk_preflight_factor": _fixed(float, "approved", 1.5),
    "checkpoints.extractor_invariant": _fixed(str, "approved", "fail_closed"),
    "checkpoints.automatic_deletion": _fixed(bool, "approved", False),
    "fixture.m0": _fixed(str, "approved", "f7_smoke_checkpoint_seed42_unmarked"),
    "fixture.rounds": _fixed(int, "approved", 3),
    # ---- provisional, development only (U1-U6, gamma) -----------------------------------------
    "leaver.momentum": _prov(float, _unit_interval),                        # U6
    "leaver.dampening": _prov(float, _unit_interval),                       # U6
    "leaver.nesterov": _prov(bool, lambda v: True),                         # U6
    "leaver.weight_decay": _prov(float, _non_negative),                     # U6
    "generator.architecture": _prov(str, _one_of(
        "concat_noise_onehot__linear_relu__linear_relu")),                  # U3
    "generator.noise_dim": _prov(int, _positive),                           # U3
    "generator.hidden_dim": _prov(int, _positive),                          # U3
    "generator.output_activation": _prov(str, _one_of("relu", "none")),     # U3
    "generator.optimizer": _prov(str, _one_of("adam", "sgd")),              # U3
    "generator.adam_betas": _prov(list, _betas),                            # U3
    "generator.adam_eps": _prov(float, _positive),                          # U3
    "generator.weight_decay": _prov(float, _non_negative),                  # U3
    "generator.steps": _prov(int, _positive),                               # U3
    "generator.batch_size": _prov(int, _positive),                          # U3
    "generator.init": _prov(str, _one_of("fresh_each_round", "warm_start")),  # U4
    "generator.ensemble": _prov(str, _one_of("mean_logits_unweighted",
                                             "mean_probs_unweighted")),     # U5
    "calibration.optimizer": _prov(str, _one_of("sgd", "adam")),            # U2
    "calibration.momentum": _prov(float, _unit_interval),                   # U2
    "calibration.weight_decay": _prov(float, _non_negative),                # U2
    "calibration.lr": _prov(float, _positive),                              # U2
    "calibration.steps": _prov(int, _positive),                             # U2
    "calibration.batch_size": _prov(int, _positive),                        # U2
    "calibration.clip_type": _prov(str, _one_of("total_l2_norm", "value")),  # U1
    "calibration.clip_max_norm": _prov(float, _positive),                   # U1
    "calibration.gamma": _prov(float, lambda v: v in (0.2, 0.5, 0.8)),     # AP-G
}

PROVISIONAL_KEYS = tuple(sorted(k for k, r in SPEC.items() if r["status"] == "provisional"))


def _type_ok(value, expected):
    if isinstance(value, bool):
        return expected is bool
    if expected is bool:
        return False
    return isinstance(value, expected)


def _same(a, b):
    """Equality that also requires identical JSON types (0.0 != 0, True != 1)."""
    return canonical_json(a) == canonical_json(b)


def validate_cfu_config(cfg):
    """Raise ValueError listing every problem; return True if the config is valid."""
    if not isinstance(cfg, dict):
        raise ValueError("invalid CFU config: top level is not an object")
    errors = []
    missing = sorted(set(TOP_LEVEL) - set(cfg))
    unknown = sorted(set(cfg) - set(TOP_LEVEL))
    if missing:
        errors.append(f"top level: missing keys {missing}")
    if unknown:
        errors.append(f"top level: unknown keys {unknown}")
    for key, typ in TOP_LEVEL.items():
        if key in cfg and not _type_ok(cfg[key], typ):
            errors.append(f"{key}: type {type(cfg[key]).__name__}, expected {typ.__name__}")
    if errors:
        raise ValueError("invalid CFU config:\n  " + "\n  ".join(errors))

    if cfg["schema_version"] != SCHEMA_VERSION:
        errors.append(f"schema_version {cfg['schema_version']} != {SCHEMA_VERSION}")
    if cfg["engine"] != ENGINE:
        errors.append(f"engine {cfg['engine']!r} != {ENGINE!r}")
    if not cfg["config_name"]:
        errors.append("config_name is empty")
    if cfg["fedavg_config"] != FEDAVG_CONFIG_PATH:
        errors.append(f"fedavg_config {cfg['fedavg_config']!r} != {FEDAVG_CONFIG_PATH!r}")
    if cfg["fedavg_recipe_sha256"] != FEDAVG_RECIPE_SHA256:
        errors.append("fedavg_recipe_sha256 does not match the frozen FedAvg recipe (D11)")

    params = cfg["params"]
    p_missing = sorted(set(SPEC) - set(params))
    p_unknown = sorted(set(params) - set(SPEC))
    if p_missing:
        errors.append(f"params: missing keys {p_missing}")
    if p_unknown:
        errors.append(f"params: unknown keys {p_unknown}")
    for key in sorted(set(SPEC) & set(params)):
        rule, entry = SPEC[key], params[key]
        if not isinstance(entry, dict) or sorted(entry) != sorted(PARAM_FIELDS):
            errors.append(f"{key}: entry must be an object with exactly {list(PARAM_FIELDS)}")
            continue
        if entry["status"] != rule["status"]:
            errors.append(f"{key}: status {entry['status']!r}; required {rule['status']!r}")
        if not isinstance(entry["source"], str) or not entry["source"].strip():
            errors.append(f"{key}: source must be a non-empty string")
        value = entry["value"]
        if not _type_ok(value, rule["type"]):
            errors.append(f"{key}: type {type(value).__name__}, "
                          f"expected {rule['type'].__name__}")
            continue
        if rule["status"] == "provisional":
            if not rule["check"](value):
                errors.append(f"{key}: provisional value {value!r} out of range")
        elif not _same(value, rule["value"]):
            errors.append(f"{key} = {value!r}; {rule['status']} value is {rule['value']!r}")

    declared = cfg["provisional_keys"]
    if sorted(declared) != list(PROVISIONAL_KEYS) or len(set(declared)) != len(declared):
        errors.append("provisional_keys must list exactly the provisional parameters "
                      f"{list(PROVISIONAL_KEYS)}")

    if cfg["purpose"] not in PURPOSES:
        errors.append(f"purpose {cfg['purpose']!r} not in {PURPOSES}; a calibration or "
                      "evaluation purpose needs its own approved config and gate")
    sets = cfg["allowed_seed_sets"]
    if EVALUATION in sets:
        errors.append("evaluation seeds are not allowed before Gate C")
    if sets != [DEVELOPMENT]:
        errors.append(f"allowed_seed_sets {sets!r}: while any value is provisional only "
                      f"['{DEVELOPMENT}'] is allowed")

    if "calibration.gamma" in params and "calibration.gamma_grid" in params:
        g, grid = params["calibration.gamma"]["value"], params["calibration.gamma_grid"]["value"]
        if isinstance(grid, list) and g not in grid:
            errors.append(f"calibration.gamma {g!r} is not in the paper's grid {grid!r}")
    if errors:
        raise ValueError("invalid CFU config:\n  " + "\n  ".join(errors))
    return True


def provisional_keys(cfg):
    """Keys whose status is provisional (read from params, not from the declared list)."""
    return sorted(k for k, e in cfg["params"].items() if e.get("status") == "provisional")


def value(cfg, key):
    return cfg["params"][key]["value"]


def cfu_config_sha256(cfg):
    return hashlib.sha256(canonical_json(cfg).encode("ascii")).hexdigest()


def cfu_recipe_sha256(cfg):
    """Hash of everything that can change trained weights (values only)."""
    recipe = {"engine": cfg["engine"], "fedavg_recipe_sha256": cfg["fedavg_recipe_sha256"],
              "params": {k: e["value"] for k, e in cfg["params"].items()
                         if not k.startswith(NON_RECIPE_PREFIXES)}}
    return hashlib.sha256(canonical_json(recipe).encode("ascii")).hexdigest()


def load_cfu_config(path):
    """Load and validate; returns (cfg, info)."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    validate_cfu_config(cfg)
    info = {"config_path": Path(path).as_posix(),
            "cfu_config_sha256": cfu_config_sha256(cfg),
            "cfu_recipe_sha256": cfu_recipe_sha256(cfg),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "provisional_count": len(provisional_keys(cfg))}
    return cfg, info


def check_fedavg_link(cfg, fedavg_path=FEDAVG_CONFIG_PATH):
    """The retained clients' recipe must be the frozen FedAvg recipe (plan C17, D11)."""
    from src.config import load_config, recipe_sha256
    fed_cfg, _ = load_config(fedavg_path)
    got = recipe_sha256(fed_cfg)
    if got != cfg["fedavg_recipe_sha256"] or got != FEDAVG_RECIPE_SHA256:
        raise ValueError(f"{fedavg_path} recipe_sha256 {got} does not match the CFU config")
    return got


def check_seed_allowed(cfg, seed, seeds_path=SEEDS_PATH):
    """Return the seed set of `seed`, or raise PermissionError if this config may not use it."""
    validate_cfu_config(cfg)
    seed_set = seed_set_of(seed, seeds_path)
    if seed_set == EVALUATION:
        raise PermissionError(f"seed {seed} is an evaluation seed: refused by every CFU "
                              "config until Gate C")
    prov = provisional_keys(cfg)
    if prov and seed_set != DEVELOPMENT:
        raise PermissionError(
            f"config {cfg['config_name']!r} has {len(prov)} provisional values and may run "
            f"on development seeds only; seed {seed} is a {seed_set} seed. "
            f"Provisional: {', '.join(prov)}")
    if seed_set not in cfg["allowed_seed_sets"]:
        raise PermissionError(f"config {cfg['config_name']!r} may not run on {seed_set} "
                              f"seed {seed}")
    return seed_set


def check_manifest_allowed(cfg, manifest, seeds_path=SEEDS_PATH):
    """Gate a manifest by its seed (the manifest is not otherwise read)."""
    return check_seed_allowed(cfg, manifest["seed"], seeds_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", default="configs/cfu_dev.json")
    args = parser.parse_args()
    cfg, info = load_cfu_config(args.path)
    check_fedavg_link(cfg)
    for key, val in info.items():
        print(f"{key:<19} {val}")
    counts = {s: sum(1 for e in cfg["params"].values() if e["status"] == s) for s in STATUSES}
    print(f"{'statuses':<19} " + ", ".join(f"{s} {n}" for s, n in counts.items()))
    print(f"{'purpose':<19} {cfg['purpose']}  seed sets {cfg['allowed_seed_sets']}")
    print("CFU CONFIG CHECK PASSED (development only; no calibration or evaluation runs)")


if __name__ == "__main__":
    main()
