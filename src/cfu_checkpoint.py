"""CFU checkpoint format and no-clobber file primitives (F10.6). Development only.

Approved F10.6 final specification, sections 3, 5 and 6.4.

Format "vgfu-cfu-ckpt-v1": {"format", "state_dict" (CPU float32 CNN3), "meta" (plain data)},
written with torch.save and read only with torch.load(weights_only=True). Phases are
"cfu_pre" and "cfu_post"; the accepted src.checkpoint.PHASES = ("fedavg",) is unchanged,
so F5 refuses these files and this loader refuses FedAvg files. File names
pre_round_0001.pt / post_round_0001.pt never match F5's ^round_\\d{4,}\\.pt$.

No-clobber primitives (spec 5.2, 6.4). os.replace is never used here:
  create_exclusive(dest, data)  temporary file <dest>.tmp-<pid>-<uuid> ("xb", fsync), then
                                os.link(tmp, dest) (FileExistsError if dest exists: nothing
                                changes, the temporary file stays as evidence), then
                                os.unlink(tmp), then re-read and re-hash dest (st_nlink 1).
  move_no_clobber(src, dest)    os.link(src, dest), the caller's event, os.unlink(src),
                                re-stat dest (st_nlink 1, same SHA-256).
  probe_links(folder)           hard links and a usable file identity (st_dev, st_ino,
                                samefile, st_nlink) must work in the run folder.
  same_file(a, b)               same st_dev and st_ino != 0, samefile true; stats taken
                                twice on both names and required to agree.

Only public F5 helpers are used (weights_sha256, file_sha256, env_fingerprint,
device_fingerprint). Nothing here trains, evaluates or interprets a model.
"""

import hashlib
import io
import math
import os
import re
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import platform

import torch

from src.calibrate import extractor_sha256, head_sha256
from src.checkpoint import weights_sha256
from src.model import CNN3

FORMAT = "vgfu-cfu-ckpt-v1"
SCHEMA = 1
PHASES = ("cfu_pre", "cfu_post")
PHASE_PREFIX = {"cfu_pre": "pre", "cfu_post": "post"}
NAME_RE = re.compile(r"^(pre|post)_round_(\d{4,})\.pt$")
TMP_RE = re.compile(r"^(?P<dest>(?:pre|post)_round_\d{4,}\.pt|m0\.pt|provenance\.json)"
                    r"\.tmp-(?P<pid>[1-9]\d*)-(?P<uuid>[0-9a-f]{32})$")
PROBE_PREFIX = ".probe-"
META_KEYS = ("schema", "phase", "t", "t_l", "global_round", "run_id", "identity", "device",
             "env", "code", "info", "weights_sha256", "extractor_sha256", "head_sha256",
             "prev_post_weights_sha256", "round_core_sha256")
IDENTITY_KEYS = ("seed", "seed_set", "manifest_sha256", "cfu_config_sha256",
                 "cfu_recipe_sha256", "fedavg_recipe_sha256", "leaver", "m0_weights_sha256",
                 "omega_pre_sha256", "omega_ran_sha256")
CODE_KEYS = ("git_commit", "git_dirty", "snapshot_sha256", "snapshot_scope")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class CfuCheckpointError(Exception):
    """Unreadable, malformed, unsafe or incompatible CFU checkpoint."""


class CheckpointWriteError(RuntimeError):
    """A completed write could not be confirmed on disk."""


class LinkUnsupported(RuntimeError):
    """The folder does not support hard links or a usable file identity."""


# --- indirections (tests inject interruptions here) -------------------------------------------
def _link(src, dest):
    os.link(src, dest)


def _unlink(path):
    os.unlink(path)


def _stat(path):
    return os.stat(path)


def _samefile(a, b):
    return os.path.samefile(a, b)


# --- names --------------------------------------------------------------------------------------
def checkpoint_name(phase, t):
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    return f"{PHASE_PREFIX[phase]}_round_{int(t):04d}.pt"


def parse_name(name):
    """(phase, t) of a CFU checkpoint file name, or None."""
    m = NAME_RE.match(name)
    if m is None:
        return None
    return ("cfu_pre" if m.group(1) == "pre" else "cfu_post"), int(m.group(2))


def parse_tmp_name(name):
    """(dest_name, pid, uuid) of a create_exclusive temporary name, or None."""
    m = TMP_RE.match(name)
    if m is None:
        return None
    return m.group("dest"), int(m.group("pid")), m.group("uuid")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --- file identity ---------------------------------------------------------------------------------
def same_file(a, b):
    """(True, nlink) if a and b are proven to be the same file; (False, None) otherwise.

    Never raises: an OSError or an unusable identity (st_ino == 0) means "not proven".
    """
    try:
        s1a, s1b = _stat(a), _stat(b)
        if not s1a.st_ino or s1a.st_ino != s1b.st_ino or s1a.st_dev != s1b.st_dev:
            return False, None
        if not _samefile(a, b):
            return False, None
        s2a, s2b = _stat(a), _stat(b)
        firsts = (s1a.st_ino, s1a.st_dev, s1a.st_nlink, s1b.st_nlink)
        seconds = (s2a.st_ino, s2a.st_dev, s2a.st_nlink, s2b.st_nlink)
        if firsts != seconds or s2a.st_nlink != s2b.st_nlink:
            return False, None
        return True, s2a.st_nlink
    except OSError:
        return False, None


def nlink(path):
    return _stat(path).st_nlink


def probe_links(folder):
    """Raise LinkUnsupported unless hard links and file identity work in `folder`."""
    folder = Path(folder)
    p1 = folder / f"{PROBE_PREFIX}{os.getpid()}-{uuid.uuid4().hex}"
    p2 = p1.with_name(p1.name + ".link")
    try:
        with open(p1, "xb") as f:
            f.write(b"f10.6 link probe\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            _link(p1, p2)
        except OSError as exc:
            raise LinkUnsupported(f"hard links are not supported in {folder}: {exc}") from exc
        same, n = same_file(p1, p2)
        if not same or n != 2:
            raise LinkUnsupported(f"no usable file identity in {folder} (st_ino/st_nlink)")
        _unlink(p2)
        if nlink(p1) != 1:
            raise LinkUnsupported(f"st_nlink is not maintained in {folder}")
    finally:
        for p in (p2, p1):
            try:
                if p.exists():
                    os.unlink(p)
            except OSError:
                pass


# --- no-clobber primitives -----------------------------------------------------------------------
def create_exclusive(dest, data):
    """Create `dest` with exactly `data`; never replaces an existing file. Returns SHA-256."""
    dest = Path(dest)
    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _link(tmp, dest)                     # FileExistsError if dest exists; tmp kept as evidence
    _unlink(tmp)
    digest = sha256_bytes(data)
    if file_sha256(dest) != digest or nlink(dest) != 1:
        raise CheckpointWriteError(f"{dest.name}: written bytes could not be confirmed")
    return digest


def move_no_clobber(src, dest, before_unlink=None):
    """Move src to dest by link + unlink; dest must not exist. Returns the SHA-256."""
    src, dest = Path(src), Path(dest)
    digest = file_sha256(src)
    _link(src, dest)                     # FileExistsError if dest exists: nothing changes
    if before_unlink is not None:
        before_unlink()
    _unlink(src)
    if nlink(dest) != 1 or file_sha256(dest) != digest:
        raise CheckpointWriteError(f"{dest.name}: move could not be confirmed")
    return digest


def complete_link_leftover(tmp, dest, before_unlink=None):
    """Complete step 3 of an interrupted create_exclusive (proven LINK_LEFTOVER, spec 5.4)."""
    return _complete_pair(tmp, dest, before_unlink)


def complete_move_leftover(src, archived, before_unlink=None):
    """Complete step 3 of an interrupted move_no_clobber (proven MOVE_LEFTOVER, spec 6.4 M1)."""
    return _complete_pair(src, archived, before_unlink)


def _complete_pair(extra_name, keep, before_unlink=None):
    """Remove the redundant name `extra_name` of a proven same-file pair (spec 5.4, 6.4 M1).

    The caller has proven the pair; it is re-proven here immediately before acting.
    """
    extra_name, keep = Path(extra_name), Path(keep)
    same, n = same_file(extra_name, keep)
    if not same or n != 2:
        raise CheckpointWriteError(f"{extra_name.name}: leftover no longer proven; not touched")
    digest = file_sha256(keep)
    if file_sha256(extra_name) != digest:
        raise CheckpointWriteError(f"{extra_name.name}: bytes differ; not touched")
    ino = _stat(keep).st_ino
    if before_unlink is not None:
        before_unlink()
    _unlink(extra_name)
    st = _stat(keep)
    if st.st_ino != ino or st.st_nlink != 1 or file_sha256(keep) != digest:
        raise CheckpointWriteError(f"{keep.name}: changed while completing a leftover")
    return digest


# --- state and metadata validation ----------------------------------------------------------------
def expected_schema():
    with torch.random.fork_rng(devices=[]):
        model = CNN3(num_classes=10, feature_dim=256)
    return [(k, tuple(v.shape)) for k, v in model.state_dict().items()]


def check_state(state):
    if not isinstance(state, dict):
        raise CfuCheckpointError("state_dict is not a mapping")
    got = [(k, tuple(v.shape)) if torch.is_tensor(v) else (k, None) for k, v in state.items()]
    if got != expected_schema():
        raise CfuCheckpointError("state_dict keys, order or shapes differ from CNN3")
    for k, v in state.items():
        if v.dtype != torch.float32:
            raise CfuCheckpointError(f"{k} is not float32")
        if not bool(torch.isfinite(v).all()):
            raise CfuCheckpointError(f"{k} is not finite")


def check_plain(value, where="meta"):
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return
    if kind is float:
        if not math.isfinite(value):
            raise CfuCheckpointError(f"{where} holds a non-finite float")
        return
    if kind in (list, tuple):
        for i, item in enumerate(value):
            check_plain(item, f"{where}[{i}]")
        return
    if kind is dict:
        for k, item in value.items():
            if type(k) is not str:
                raise CfuCheckpointError(f"{where} has a non-str key")
            check_plain(item, f"{where}.{k}")
        return
    raise CfuCheckpointError(f"{where} holds a {kind.__module__}.{kind.__qualname__}")


def _hex(v):
    return isinstance(v, str) and _HEX64.match(v) is not None


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def check_meta(meta):
    if not isinstance(meta, dict) or tuple(sorted(meta)) != tuple(sorted(META_KEYS)):
        raise CfuCheckpointError("meta fields differ from the CFU checkpoint schema")
    check_plain(meta)
    if meta["schema"] != SCHEMA or not _int(meta["schema"]):
        raise CfuCheckpointError("unknown meta schema")
    if meta["phase"] not in PHASES:
        raise CfuCheckpointError(f"phase {meta['phase']!r} is not a CFU phase")
    for key in ("t", "t_l", "global_round"):
        if not _int(meta[key]) or meta[key] < 1:
            raise CfuCheckpointError(f"meta.{key} invalid")
    if meta["global_round"] != meta["t_l"] + meta["t"]:
        raise CfuCheckpointError("meta.global_round != t_l + t")
    if not isinstance(meta["run_id"], str) or not meta["run_id"]:
        raise CfuCheckpointError("meta.run_id invalid")
    ident = meta["identity"]
    if not isinstance(ident, dict) or tuple(sorted(ident)) != tuple(sorted(IDENTITY_KEYS)):
        raise CfuCheckpointError("meta.identity fields differ from the schema")
    for key in ("manifest_sha256", "cfu_config_sha256", "cfu_recipe_sha256",
                "fedavg_recipe_sha256", "m0_weights_sha256", "omega_pre_sha256",
                "omega_ran_sha256"):
        if not _hex(ident[key]):
            raise CfuCheckpointError(f"meta.identity.{key} invalid")
    if not _int(ident["seed"]) or not isinstance(ident["seed_set"], str) \
            or not isinstance(ident["leaver"], str):
        raise CfuCheckpointError("meta.identity seed/seed_set/leaver invalid")
    dev = meta["device"]
    if not isinstance(dev, dict) or dev.get("type") not in ("cpu", "cuda"):
        raise CfuCheckpointError("meta.device invalid")
    if not isinstance(meta["env"], dict) or not meta["env"]:
        raise CfuCheckpointError("meta.env invalid")
    code = meta["code"]
    if not isinstance(code, dict) or tuple(sorted(code)) != tuple(sorted(CODE_KEYS)) \
            or not _hex(code["snapshot_sha256"]):
        raise CfuCheckpointError("meta.code invalid")
    info = meta["info"]
    if not isinstance(info, dict) or sorted(info) != ["created_utc", "os"]:
        raise CfuCheckpointError("meta.info invalid")
    for key in ("weights_sha256", "extractor_sha256", "head_sha256",
                "prev_post_weights_sha256", "round_core_sha256"):
        if not _hex(meta[key]):
            raise CfuCheckpointError(f"meta.{key} invalid")


def make_meta(phase, t, t_l, run_id, identity, device_fp, env_fp, code, state,
              prev_post_weights_sha256, round_core_sha256):
    cpu = OrderedDict((k, v.detach().to("cpu", copy=True).contiguous()) for k, v in state.items())
    meta = {"schema": SCHEMA, "phase": phase, "t": int(t), "t_l": int(t_l),
            "global_round": int(t_l) + int(t), "run_id": run_id, "identity": dict(identity),
            "device": dict(device_fp), "env": dict(env_fp), "code": dict(code),
            "info": {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "os": str(platform.platform())},
            "weights_sha256": weights_sha256(cpu), "extractor_sha256": extractor_sha256(cpu),
            "head_sha256": head_sha256(cpu),
            "prev_post_weights_sha256": prev_post_weights_sha256,
            "round_core_sha256": round_core_sha256}
    check_meta(meta)
    return meta


def serialize(state, meta):
    """Bytes of one CFU checkpoint (validated before serialization)."""
    cpu = OrderedDict((k, v.detach().to("cpu", copy=True).contiguous()) for k, v in state.items())
    check_state(cpu)
    check_meta(meta)
    if weights_sha256(cpu) != meta["weights_sha256"]:
        raise CfuCheckpointError("meta.weights_sha256 does not match the state")
    buf = io.BytesIO()
    torch.save({"format": FORMAT, "state_dict": cpu, "meta": meta}, buf)
    return buf.getvalue()


def save(path, state, meta):
    """Exclusive creation of a CFU checkpoint; returns the file SHA-256."""
    path = Path(path)
    parsed = parse_name(path.name)
    if parsed is None or parsed != (meta["phase"], meta["t"]):
        raise CfuCheckpointError(f"{path.name}: name does not match phase {meta['phase']} "
                                 f"and round {meta['t']}")
    return create_exclusive(path, serialize(state, meta))


def compatibility_differences(meta, expect):
    """[(field, got, want)] over identity, run_id, t_l, device, env and code."""
    diffs = []
    for key in ("run_id", "t_l", "identity", "device", "env"):
        if meta.get(key) != expect[key]:
            diffs.append((key, meta.get(key), expect[key]))
    for key in ("git_commit", "snapshot_sha256"):
        if meta["code"].get(key) != expect["code"][key]:
            diffs.append((f"code.{key}", meta["code"].get(key), expect["code"][key]))
    return diffs


def load(path, expect=None):
    """Safely load and verify a CFU checkpoint; returns (CPU state, meta)."""
    path = Path(path)
    if not path.is_file():
        raise CfuCheckpointError(f"{path.name} is not a file")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:                     # corruption, truncation, unsafe content
        raise CfuCheckpointError(f"{path.name}: cannot be loaded safely "
                                 f"({type(exc).__name__}: {exc})") from exc
    if not isinstance(payload, dict) or set(payload) != {"format", "state_dict", "meta"}:
        raise CfuCheckpointError(f"{path.name}: unexpected payload structure")
    if payload["format"] != FORMAT:
        raise CfuCheckpointError(f"{path.name}: format {payload['format']!r} != {FORMAT!r}")
    state, meta = payload["state_dict"], payload["meta"]
    check_state(state)
    try:
        check_meta(meta)
    except CfuCheckpointError as exc:
        raise CfuCheckpointError(f"{path.name}: {exc}") from exc
    if weights_sha256(state) != meta["weights_sha256"]:
        raise CfuCheckpointError(f"{path.name}: weights hash mismatch (corrupt or altered)")
    if extractor_sha256(state) != meta["extractor_sha256"] or \
            head_sha256(state) != meta["head_sha256"]:
        raise CfuCheckpointError(f"{path.name}: extractor or head hash mismatch")
    if parse_name(path.name) != (meta["phase"], meta["t"]):
        raise CfuCheckpointError(f"{path.name}: file name does not match phase and round")
    if expect is not None:
        diffs = compatibility_differences(meta, expect)
        if diffs:
            raise CfuCheckpointError(f"{path.name}: incompatible: " + "; ".join(
                f"{f}" for f, _, _ in diffs))
    return OrderedDict(state), meta
