"""Checkpoint saving and loading for FedAvg pretraining (F5).

File: one atomic `round_XXXX.pt` per saved round, written with torch.save and read only
with torch.load(weights_only=True) (no unsafe fallback). Payload:

    {"format": "vgfu-ckpt-v1",
     "state_dict": OrderedDict[str, float32 CPU tensor],   # CNN3 keys, order and shapes
     "meta": {...}}                                         # plain data only

Resume needs only the model state. The optimizer is reset every round (F3), batch order
is a pure function of (seed, round, client) (D8.1), and aggregation and evaluation use no
randomness (F2, F4). Resuming is therefore exact on the same device type and environment,
which the compatibility check enforces.

Metadata groups:
  identity  alpha, alpha_code, seed, seed_set, manifest_sha256 (recomputed canonically),
            config_name, config_sha256, recipe_sha256, clients, weights   -> compared
  device    type, and for CUDA the GPU name, capability and nvidia-smi line -> compared
  env       versions and determinism settings that affect results         -> compared
  code      snapshot_sha256 and git_commit                                -> compared
            git_dirty and snapshot_scope                                  -> recorded only
  phase                                                                   -> compared
  round, weights_sha256, info (created_utc, os), extra                    -> never compared
            with a resume expectation. The round is checked against the file name here
            and against the run log by F6. `extra` is report-only plain data.

Writer assumption: a single process writes a run folder. The no-clobber check (an
existing checkpoint is accepted only if identical) is not race-safe against concurrent
writers.
"""

import hashlib
import math
import os
import platform
import re
import struct
import subprocess
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import torch

from src.config import check_manifest_allowed, config_sha256, recipe_sha256, validate_config
from src.model import build_model
from src.partition import manifest_hash

FORMAT = "vgfu-ckpt-v1"
SCHEMA = 1
NAME_RE = re.compile(r"^round_(\d{4,})\.pt$")
PHASES = ("fedavg",)
_HASH_TAG = b"vgfu-weights-v1\x00"
SNAPSHOT_SCOPE = "src/**/*.py + configs/*.json"


class CheckpointError(Exception):
    """Unreadable, corrupt, malformed or unsafe checkpoint."""


class CheckpointMismatch(CheckpointError):
    """Readable checkpoint that is incompatible with the expected run."""

    def __init__(self, differences):
        self.differences = differences
        super().__init__("incompatible checkpoint:\n  " + "\n  ".join(
            f"{field}: checkpoint={got!r} expected={want!r}" for field, got, want in differences))


# --- canonical weights hash -------------------------------------------------------------
def _frame(h, data):
    h.update(struct.pack("<Q", len(data)))
    h.update(data)


def weights_sha256(state_dict):
    """SHA-256 of the state in key order, with explicit length framing.

    Layout: tag, number of tensors, then for each tensor: key (UTF-8), dtype string,
    number of dimensions, each dimension (uint64), and the raw little-endian bytes of the
    CPU-contiguous tensor. Every variable-length field is prefixed by its length, so no
    two different states share an encoding. Equal values give equal hashes on any device.
    """
    h = hashlib.sha256()
    h.update(_HASH_TAG)
    h.update(struct.pack("<Q", len(state_dict)))
    for key, tensor in state_dict.items():
        if not isinstance(key, str) or not torch.is_tensor(tensor):
            raise CheckpointError(f"state entry {key!r} is not a (str, tensor) pair")
        arr = tensor.detach().cpu().contiguous().numpy()
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        _frame(h, key.encode("utf-8"))
        _frame(h, str(tensor.dtype).encode("ascii"))
        h.update(struct.pack("<Q", arr.ndim))
        for dim in arr.shape:
            h.update(struct.pack("<Q", dim))
        _frame(h, arr.tobytes())
    return h.hexdigest()


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --- schema checks ---------------------------------------------------------------------
@lru_cache(maxsize=1)
def _model_schema():
    return tuple((k, tuple(v.shape)) for k, v in build_model(seed=0).state_dict().items())


def _check_state(state_dict):
    schema = _model_schema()
    if not isinstance(state_dict, dict):
        raise CheckpointError("state_dict is not a mapping")
    got = tuple((k, tuple(v.shape)) if torch.is_tensor(v) else (k, None)
                for k, v in state_dict.items())
    if got != schema:
        raise CheckpointError("state_dict keys, order or shapes differ from the CNN3 schema")
    for key, tensor in state_dict.items():
        if tensor.dtype != torch.float32:
            raise CheckpointError(f"{key} has dtype {tensor.dtype}, expected torch.float32")
        if not bool(torch.isfinite(tensor).all()):
            raise CheckpointError(f"{key} contains non-finite values")


def _check_plain(value, where="meta"):
    """Exact built-in types only (no subclasses such as torch's TorchVersion).

    torch.load(weights_only=True) refuses subclasses of built-in types, so anything that
    passes here can be loaded safely later.
    """
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return
    if kind is float:
        if not math.isfinite(value):
            raise CheckpointError(f"{where} contains a non-finite float")
        return
    if kind in (list, tuple):
        for i, item in enumerate(value):
            _check_plain(item, f"{where}[{i}]")
        return
    if kind is dict:
        for k, item in value.items():
            if type(k) is not str:
                raise CheckpointError(f"{where} has a key of type {type(k).__name__}; "
                                      "only str keys are allowed")
            _check_plain(item, f"{where}.{k}")
        return
    raise CheckpointError(f"{where} holds a {kind.__module__}.{kind.__qualname__}; only "
                          "exact built-in plain types are allowed")


_CODE_KEYS = ("git_commit", "git_dirty", "snapshot_sha256", "snapshot_scope")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SEED_SETS = ("development", "calibration", "evaluation")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _hex64(v):
    return isinstance(v, str) and _HEX64.match(v) is not None


def _opt(check):
    return lambda v: v is None or check(v)


def _str(v):
    return isinstance(v, str)


def _bool(v):
    return isinstance(v, bool)


def _client_list(v):
    return (isinstance(v, list) and len(v) > 0 and all(isinstance(c, str) and c.isdigit()
                                                      for c in v)
            and v == sorted(set(v), key=int))


_IDENTITY_SPEC = {
    "alpha": lambda v: isinstance(v, float) and math.isfinite(v) and v > 0,
    "alpha_code": lambda v: _is_int(v) and v > 0,
    "seed": _is_int,
    "seed_set": lambda v: v in _SEED_SETS,
    "manifest_sha256": _hex64, "config_name": _str,
    "config_sha256": _hex64, "recipe_sha256": _hex64,
    "clients": _client_list,
    "weights": lambda v: isinstance(v, dict) and all(_is_int(w) and w > 0 for w in v.values()),
}
_DEVICE_SPEC = {
    "cpu": {"type": lambda v: v == "cpu"},
    "cuda": {"type": lambda v: v == "cuda", "name": _str,
             "capability": lambda v: (isinstance(v, list) and len(v) == 2
                                      and all(_is_int(x) for x in v)),
             "nvidia_smi": _opt(_str)},
}
_ENV_SPEC = {
    "python": _str, "numpy": _str, "torch": _str,
    "cuda_runtime": _opt(_str), "cudnn": _opt(_is_int),
    "cublas_workspace_config": _opt(_str),
    "deterministic_algorithms": _bool, "cudnn_benchmark": _bool,
    "cudnn_deterministic": _bool, "tf32_matmul": _bool, "tf32_cudnn": _bool,
    "float32_matmul_precision": _str,
}
_CODE_SPEC = {"git_commit": _opt(_str), "git_dirty": _opt(_bool),
              "snapshot_sha256": _hex64, "snapshot_scope": _str}
_INFO_SPEC = {"created_utc": _str, "os": _str}
_META_SPEC = {
    "schema": lambda v: _is_int(v) and v == SCHEMA,
    "phase": lambda v: v in PHASES,
    "round": lambda v: _is_int(v) and v >= 0,
    "identity": dict, "device": dict, "env": dict, "code": dict, "info": dict,
    "extra": lambda v: isinstance(v, dict),
    "weights_sha256": _hex64,
}


def _check_group(obj, spec, where):
    if not isinstance(obj, dict):
        raise CheckpointError(f"{where} is not a mapping")
    if set(obj) != set(spec):
        raise CheckpointError(f"{where} fields {sorted(obj)} differ from {sorted(spec)}")
    for key, check in spec.items():
        if check is dict:
            continue
        if not check(obj[key]):
            raise CheckpointError(f"{where}.{key} is invalid: {obj[key]!r}")


def _check_meta(meta):
    """Full structural validation; runs on every load, with or without an expectation."""
    _check_group(meta, _META_SPEC, "meta")
    ident = meta["identity"]
    _check_group(ident, _IDENTITY_SPEC, "meta.identity")
    if set(ident["weights"]) != set(ident["clients"]):
        raise CheckpointError("meta.identity.weights keys differ from meta.identity.clients")
    device = meta["device"]
    dtype = device.get("type") if isinstance(device, dict) else None
    if dtype not in _DEVICE_SPEC:
        raise CheckpointError(f"meta.device.type {dtype!r} not in {sorted(_DEVICE_SPEC)}")
    _check_group(device, _DEVICE_SPEC[dtype], "meta.device")
    _check_group(meta["env"], _ENV_SPEC, "meta.env")
    _check_group(meta["code"], _CODE_SPEC, "meta.code")
    _check_group(meta["info"], _INFO_SPEC, "meta.info")
    _check_plain(meta)


def _round_from_name(path):
    match = NAME_RE.match(Path(path).name)
    return None if match is None else int(match.group(1))


def checkpoint_path(run_dir, round_idx):
    return Path(run_dir) / f"round_{int(round_idx):04d}.pt"


# --- environment, device and code identity -------------------------------------------------
def _nvidia_smi_line():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=30)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=4)
def _device_fingerprint_cached(device):
    dev = torch.device(device)
    if dev.type == "cpu":
        return (("type", "cpu"),)
    if dev.type == "cuda":
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        return (("type", "cuda"), ("name", str(torch.cuda.get_device_name(index))),
                ("capability", tuple(int(x) for x in torch.cuda.get_device_capability(index))),
                ("nvidia_smi", _nvidia_smi_line()))
    raise ValueError(f"unsupported device {device!r}")


def device_fingerprint(device):
    """Fresh plain dict each call (the cached value is immutable, so callers can't alter it)."""
    out = dict(_device_fingerprint_cached(device))
    if "capability" in out:
        out["capability"] = list(out["capability"])
    return out


def env_fingerprint():
    """Settings that change numerical results (read at call time, not cached)."""
    import numpy as np
    import sys

    def opt_str(v):
        return None if v is None else str(v)

    # Every value is converted to an exact built-in type: torch.__version__ is a
    # TorchVersion (a str subclass), which torch.load(weights_only=True) refuses.
    cudnn = torch.backends.cudnn.version()
    return {
        "python": str(sys.version.split()[0]),
        "numpy": str(np.__version__),
        "torch": str(torch.__version__),
        "cuda_runtime": opt_str(torch.version.cuda),
        "cudnn": None if cudnn is None else int(cudnn),
        "cublas_workspace_config": opt_str(os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }


def source_snapshot_sha256(root="."):
    """SHA-256 over src/**/*.py and configs/*.json (sorted relative paths + file hashes).

    Raw bytes are hashed, so line-ending conversion changes the value; it is meant to be
    compared on the same workstation checkout.
    """
    root = Path(root)
    files = sorted([p for p in (root / "src").rglob("*.py") if "__pycache__" not in p.parts]
                   + list((root / "configs").glob("*.json")),
                   key=lambda p: p.relative_to(root).as_posix())
    if not files:
        raise CheckpointError(f"no source files found under {root}")
    h = hashlib.sha256()
    h.update(b"vgfu-snapshot-v1\x00")
    for p in files:
        _frame(h, p.relative_to(root).as_posix().encode("utf-8"))
        _frame(h, bytes.fromhex(file_sha256(p)))
    return h.hexdigest()


def _git(args, root):
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                             timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def code_version(root="."):
    """Git commit and dirty flag (None if git is unavailable) and the source snapshot.

    git_dirty counts modified tracked files *and* untracked files that are not ignored
    by .gitignore, so a new, uncommitted source file makes the tree dirty.
    """
    commit = _git(["rev-parse", "HEAD"], root)
    status = _git(["status", "--porcelain", "--untracked-files=all"], root)
    return {"git_commit": commit,
            "git_dirty": None if status is None else bool(status),
            "snapshot_sha256": source_snapshot_sha256(root),
            "snapshot_scope": SNAPSHOT_SCOPE}


# --- metadata ----------------------------------------------------------------------------
def _identity(cfg, manifest, weights):
    validate_config(cfg)
    seed_set = check_manifest_allowed(cfg, manifest)     # evaluation seeds refused first
    recomputed = manifest_hash(manifest)
    if recomputed != manifest.get("manifest_sha256"):
        raise ValueError("manifest_sha256 does not match the canonical manifest hash")
    ids = sorted((str(c) for c in weights), key=int)
    for cid in ids:
        if cid not in manifest["clients"]:
            raise ValueError(f"unknown client {cid}")
        w = weights[cid] if cid in weights else weights[int(cid)]
        if isinstance(w, bool) or not isinstance(w, int) or w != manifest["clients"][cid]["num_train"]:
            raise ValueError(f"weight of client {cid} must equal its num_train")
    return {"alpha": float(manifest["alpha"]), "alpha_code": int(manifest["alpha_code"]),
            "seed": int(manifest["seed"]), "seed_set": seed_set,
            "manifest_sha256": recomputed, "config_name": cfg["config_name"],
            "config_sha256": config_sha256(cfg), "recipe_sha256": recipe_sha256(cfg),
            "clients": ids, "weights": {cid: int(manifest["clients"][cid]["num_train"])
                                        for cid in ids}}


def make_metadata(cfg, manifest, round_idx, weights, device, phase="fedavg", code=None,
                  extra=None):
    """Metadata for one checkpoint (weights_sha256 is filled in by save_checkpoint).

    `extra` is optional report-only plain data (e.g. F6's round summary); it is never
    compared on resume and must not drive any decision.
    """
    identity = _identity(cfg, manifest, weights)
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    if isinstance(round_idx, bool) or int(round_idx) != round_idx or round_idx < 0:
        raise ValueError(f"round_idx must be an integer >= 0, got {round_idx!r}")
    extra = {} if extra is None else dict(extra)
    _check_plain(extra, "extra")
    code = code_version() if code is None else dict(code)
    if tuple(sorted(code)) != tuple(sorted(_CODE_KEYS)):
        raise ValueError(f"code must have fields {_CODE_KEYS}")
    meta = {"schema": SCHEMA, "phase": phase, "round": int(round_idx), "identity": identity,
            "device": device_fingerprint(str(torch.device(device))), "env": env_fingerprint(),
            "code": code,
            "info": {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "os": str(platform.platform())},
            "extra": extra, "weights_sha256": ""}
    _check_plain(meta)          # fail here, not at load time, if any value is not plain
    return meta


def resume_expectation(cfg, manifest, weights, device, phase="fedavg", code=None):
    """Fields a checkpoint must match to be resumed by the current process."""
    code = code_version() if code is None else dict(code)
    return {"phase": phase, "identity": _identity(cfg, manifest, weights),
            "device": device_fingerprint(str(torch.device(device))), "env": env_fingerprint(),
            "code": {"git_commit": code["git_commit"],
                     "snapshot_sha256": code["snapshot_sha256"]}}


def compatibility_differences(meta, expect):
    """[(field, checkpoint_value, expected_value)] over the compared fields only."""
    diffs = []

    def compare(prefix, got, want):
        if isinstance(want, dict):
            got = got if isinstance(got, dict) else {}
            for key in sorted(set(want) | set(got)):
                compare(f"{prefix}.{key}", got.get(key, "<missing>"), want.get(key, "<missing>"))
        elif got != want:
            diffs.append((prefix, got, want))

    compare("phase", meta.get("phase"), expect["phase"])
    for group in ("identity", "device", "env"):
        compare(group, meta.get(group), expect[group])
    for key in ("snapshot_sha256", "git_commit"):
        compare(f"code.{key}", meta.get("code", {}).get(key), expect["code"][key])
    return diffs


# --- save / load ----------------------------------------------------------------------------
def _serialize(payload, fileobj):          # separate so tests can simulate a failed write
    torch.save(payload, fileobj)


def _same_checkpoint(meta_a, meta_b):
    keep = lambda m: {k: v for k, v in m.items() if k != "info"}
    return keep(meta_a) == keep(meta_b)


def save_checkpoint(path, state_dict, meta):
    """Atomically write a checkpoint; returns the file's SHA-256.

    An existing file at `path` is left untouched: accepted if it holds the same
    checkpoint (all metadata except `info`, and the same weights), refused otherwise.
    """
    path = Path(path)
    name_round = _round_from_name(path)
    if name_round is None:
        raise ValueError(f"checkpoint file name must look like round_0000.pt, got {path.name}")
    if name_round != meta.get("round"):
        raise ValueError(f"file name round {name_round} != meta round {meta.get('round')}")
    state = OrderedDict((k, v.detach().to("cpu", copy=True).contiguous())
                        for k, v in state_dict.items())
    _check_state(state)
    meta = dict(meta)
    meta["weights_sha256"] = weights_sha256(state)
    _check_meta(meta)
    payload = {"format": FORMAT, "state_dict": state, "meta": meta}

    if path.exists():
        _, existing = load_checkpoint(path)
        if _same_checkpoint(existing, meta):
            return file_sha256(path)
        raise FileExistsError(f"{path} exists with different content; refusing to overwrite")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        with tmp.open("wb") as f:
            _serialize(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return file_sha256(path)


def load_checkpoint(path, expect=None):
    """Safely load and verify a checkpoint; returns (state_dict on CPU, meta).

    expect=None: read-only inspection (integrity checks only, no compatibility check).
    expect=resume_expectation(...): additionally raises CheckpointMismatch on any
    difference in the compared fields.
    """
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"{path} is not a file")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:                # unsafe content, corruption, truncation
        raise CheckpointError(f"{path.name}: cannot be loaded safely "
                              f"({type(exc).__name__}: {exc})") from exc
    if not isinstance(payload, dict) or set(payload) != {"format", "state_dict", "meta"}:
        raise CheckpointError(f"{path.name}: unexpected payload structure")
    if payload["format"] != FORMAT:
        raise CheckpointError(f"{path.name}: format {payload['format']!r} != {FORMAT!r}")
    state, meta = payload["state_dict"], payload["meta"]
    _check_state(state)
    _check_meta(meta)
    if weights_sha256(state) != meta["weights_sha256"]:
        raise CheckpointError(f"{path.name}: weights hash mismatch (corrupt or altered)")
    name_round = _round_from_name(path)
    if name_round is not None and name_round != meta["round"]:
        raise CheckpointError(f"{path.name}: file name round {name_round} != meta round "
                              f"{meta['round']}")
    if expect is not None:
        diffs = compatibility_differences(meta, expect)
        if diffs:
            raise CheckpointMismatch(diffs)
    return OrderedDict(state), meta


def find_latest_valid(run_dir, expect):
    """Newest checkpoint in `run_dir` that loads and matches `expect`.

    Returns {"latest": {"round", "path", "meta"} or None,
             "skipped": [{"path", "reason"}]}; the skipped list covers temporary files,
    unrecognised names and every newer checkpoint that failed, with the reason. The
    caller (F6) must inspect `skipped` and must not fall back silently.
    """
    run_dir = Path(run_dir)
    skipped, candidates = [], []
    for p in sorted(run_dir.iterdir()) if run_dir.is_dir() else []:
        if not p.is_file():
            continue
        if ".tmp-" in p.name:
            skipped.append({"path": str(p), "reason": "temporary file from an incomplete write"})
            continue
        r = _round_from_name(p)
        if r is None:
            if p.suffix == ".pt":
                skipped.append({"path": str(p), "reason": "unrecognised checkpoint name"})
            continue
        candidates.append((r, p))
    for r, p in sorted(candidates, reverse=True):
        try:
            _, meta = load_checkpoint(p, expect)
        except CheckpointError as exc:
            skipped.append({"path": str(p), "reason": str(exc)})
            continue
        return {"latest": {"round": r, "path": str(p), "meta": meta}, "skipped": skipped}
    return {"latest": None, "skipped": skipped}
