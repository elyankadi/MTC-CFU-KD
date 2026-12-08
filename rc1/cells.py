"""RC-1 calibration cells (DR-4'): 12 factorial cells plus the generator-steps sensitivity.

Every cell config is the accepted development config configs/cfu_dev.json with only
provisional values changed (the accepted validator still checks every other value):

    calibration.gamma in {0.2, 0.5, 0.8}  x  calibration.lr in {0.001, 0.01}
    x  calibration.steps in {50, 500};    generator.steps = 200

Sensitivity: the selected cell c* with generator.steps = 1000 (never changes c*).
CFU_W uses the accepted config unchanged (its calibration values are never read).

The base file is checked against the committed blob of the base commit before use.
"""

import copy
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

from src.cfu_config import cfu_config_sha256, cfu_recipe_sha256, validate_cfu_config, value

from rc1 import BASE_COMMIT

BASE_CONFIG_PATH = Path("configs/cfu_dev.json")
GAMMAS = (0.2, 0.5, 0.8)
LRS = (0.001, 0.01)
STEPS = (50, 500)
GENERATOR_STEPS = 200
SENSITIVITY_GENERATOR_STEPS = 1000
VARIED_KEYS = ("calibration.gamma", "calibration.lr", "calibration.steps", "generator.steps")
SOURCE = ("RC-1 search space (DR-4', approved 20 Nov 2026); development only; not from the "
          "CFU paper, which leaves this value unspecified")
NOTE = ("RC-1 cell configuration derived from cfu_dev_v1 by changing provisional values only "
        "(calibration.gamma, calibration.lr, calibration.steps, generator.steps). Development "
        "purpose; used only through the RC-1 runner and its seed gate.")


class CellError(ValueError):
    pass


def cell_grid():
    """[(cell_id, gamma, lr, steps)] in the fixed order c01..c12."""
    out = []
    for i, (g, lr, st) in enumerate(itertools.product(GAMMAS, LRS, STEPS), start=1):
        out.append((f"c{i:02d}", g, lr, st))
    return out


CELL_IDS = tuple(c[0] for c in cell_grid())
E0_CELLS = ("c01", "c12")          # c01 = (0.2, 0.001, 50); c12 = extreme (0.8, 0.01, 500)


def cell_params(cell_id):
    for cid, g, lr, st in cell_grid():
        if cid == cell_id:
            return {"calibration.gamma": g, "calibration.lr": lr, "calibration.steps": st,
                    "generator.steps": GENERATOR_STEPS}
    raise CellError(f"unknown cell {cell_id!r}")


def committed_blob_sha(path, root=".", commit=BASE_COMMIT):
    """git blob id of `path` at `commit` (None if git or the path is unavailable)."""
    try:
        out = subprocess.run(["git", "rev-parse", f"{commit}:{Path(path).as_posix()}"],
                             cwd=root, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_blob_sha_of_bytes(raw):
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def load_base_config(root=".", check_blob=True):
    """(cfg, info) of configs/cfu_dev.json, validated by the accepted validator."""
    path = Path(root) / BASE_CONFIG_PATH
    raw = path.read_bytes()
    if check_blob:
        want = committed_blob_sha(BASE_CONFIG_PATH, root)
        if want is None or git_blob_sha_of_bytes(raw) != want:
            raise CellError("configs/cfu_dev.json differs from the base commit's blob")
    cfg = json.loads(raw.decode("utf-8"))
    validate_cfu_config(cfg)
    if cfg["config_name"] != "cfu_dev_v1":
        raise CellError(f"base config is {cfg['config_name']!r}, expected cfu_dev_v1")
    info = {"path": BASE_CONFIG_PATH.as_posix(), "file_sha256": hashlib.sha256(raw).hexdigest(),
            "cfu_config_sha256": cfu_config_sha256(cfg), "cfu_recipe_sha256": cfu_recipe_sha256(cfg)}
    return cfg, info


def derive_config(base, cell_id, params):
    """A copy of `base` with only VARIED_KEYS changed; validated by the accepted validator."""
    if set(params) != set(VARIED_KEYS):
        raise CellError(f"cell params must be exactly {VARIED_KEYS}")
    cfg = copy.deepcopy(base)
    cfg["config_name"] = f"rc1_{cell_id}"
    cfg["note"] = NOTE
    for key, val in params.items():
        entry = cfg["params"][key]
        if entry["status"] != "provisional":
            raise CellError(f"{key} is not provisional; RC-1 may not change it")
        entry["value"] = val
        entry["source"] = SOURCE
    validate_cfu_config(cfg)
    for key, entry in base["params"].items():
        if key not in VARIED_KEYS and cfg["params"][key] != entry:
            raise CellError(f"{key} changed although it is not a varied key")
    return cfg


def cell_config(base, cell_id):
    return derive_config(base, cell_id, cell_params(cell_id))


def sensitivity_config(base, c_star):
    params = dict(cell_params(c_star))
    params["generator.steps"] = SENSITIVITY_GENERATOR_STEPS
    return derive_config(base, f"{c_star}_gen{SENSITIVITY_GENERATOR_STEPS}", params)


def cfu_w_config(base):
    """CFU_W runs the accepted config unchanged (only leaver settings are read)."""
    validate_cfu_config(base)
    return base


def describe(cfg):
    return {k: value(cfg, k) for k in VARIED_KEYS} | {
        "config_name": cfg["config_name"], "cfu_config_sha256": cfu_config_sha256(cfg),
        "cfu_recipe_sha256": cfu_recipe_sha256(cfg)}


def lr_times_steps(cell_id):
    p = cell_params(cell_id)
    return p["calibration.lr"] * p["calibration.steps"]
