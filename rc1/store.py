"""RC-1 files: saved states, JSON records, the ledger, the external log and authorizations.

States are saved once, atomically (temporary file + os.replace), never overwritten, as
{"format", "state_dict", "meta"} with a JSON sidecar holding weights_sha256 and file_sha256.
Loading verifies both hashes. Logs are append-only. Nothing here deletes a file.
"""

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path

import torch

from src.checkpoint import weights_sha256

FORMAT = "rc1-state-v1"
AUTH_DIR = Path("rc1/authorizations")
AUTH_KEYS = ("schema", "stage", "protocol_sha256", "registry_sha256", "authorized_by",
             "authorized_on", "attachments", "note")


class StoreError(RuntimeError):
    pass


def now_utc():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_bytes(path, data):
    path = Path(path)
    if path.exists():
        raise StoreError(f"{path} exists; RC-1 never overwrites a file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        raise StoreError(f"{tmp} exists (leftover of an interrupted write); inspect and report")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    data = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    _atomic_write_bytes(path, data)
    return sha256_bytes(data)


def save_state(path, state, meta):
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise StoreError(f"{path} exists; RC-1 never overwrites a state")
    cpu = {k: v.detach().cpu().clone() for k, v in state.items()}
    wsha = weights_sha256(cpu)
    import io
    buf = io.BytesIO()
    torch.save({"format": FORMAT, "state_dict": cpu, "meta": dict(meta, weights_sha256=wsha)},
               buf)
    data = buf.getvalue()
    _atomic_write_bytes(path, data)
    side = dict(meta, weights_sha256=wsha, file_sha256=sha256_bytes(data), file=path.name)
    write_json(path.with_suffix(".json"), side)
    return side


def load_state(path):
    path = Path(path)
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256_file(path) != side["file_sha256"]:
        raise StoreError(f"{path.name}: file hash differs from its sidecar")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise StoreError(f"{path.name}: unexpected format")
    from collections import OrderedDict
    state = OrderedDict(payload["state_dict"])
    if weights_sha256(state) != side["weights_sha256"]:
        raise StoreError(f"{path.name}: weights hash differs from its sidecar")
    return state, side


class Log:
    """Append-only text log (outside the repository) plus a JSONL ledger in the run dir."""

    def __init__(self, log_path, ledger_path):
        self.log_path = Path(log_path)
        self.ledger_path = Path(ledger_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def line(self, text):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"{now_utc()} {text}\n")
            f.flush()
            os.fsync(f.fileno())

    def ledger(self, obj):
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def load_authorization(stage, protocol_sha256, registry_sha256, root="."):
    """The validated authorization file of `stage`, or StoreError (not authorized)."""
    path = Path(root) / AUTH_DIR / f"{stage}.json"
    if not path.is_file():
        raise StoreError(f"stage {stage} is not authorized: {path.as_posix()} does not exist")
    auth = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(auth, dict) or sorted(auth) != sorted(AUTH_KEYS) or auth["schema"] != 1:
        raise StoreError(f"{path.as_posix()}: keys must be exactly {sorted(AUTH_KEYS)}")
    if auth["stage"] != stage:
        raise StoreError(f"{path.as_posix()} authorizes {auth['stage']!r}, not {stage!r}")
    if auth["protocol_sha256"] != protocol_sha256 or auth["registry_sha256"] != registry_sha256:
        raise StoreError(f"{path.as_posix()} was issued for a different protocol or registry")
    if not str(auth["authorized_by"]).strip() or not str(auth["authorized_on"]).strip():
        raise StoreError(f"{path.as_posix()}: authorized_by and authorized_on are required")
    for name, want in auth["attachments"].items():
        p = Path(root) / name
        if not p.is_file() or sha256_file(p) != want:
            raise StoreError(f"authorization attachment {name} is missing or its hash differs")
    return auth, sha256_file(path)
