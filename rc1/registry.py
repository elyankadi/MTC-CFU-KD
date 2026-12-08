"""RC-1 seed registry, seed gate, confirmation lock and the accepted-gate view (DR-2').

The RC-1 registry is rc1/seeds_rc1.json. configs/seeds.json is never edited or written.

Roles
    rc1_engineering    [42]        Stage E0 only; no result is interpreted
    rc1_selection      [401..405]  Stage S
    rc1_confirmation   [411..415]  Stage C; refused until the confirmation lock is valid
Every other seed is refused, and 101-105, 201-210 and 300-399 are refused explicitly.

Confirmation lock. A confirmation seed is admitted only if rc1/confirmation_authorized.json
exists, names the sealed selection record, and the SHA-256 of that file equals the hash the
lock carries. The lock is written by hand on separate authorization; no code here writes it.

Accepted-gate view. The accepted CFU and retraining gates (src.cfu_config.check_seed_allowed,
src.config.check_manifest_allowed, src.retrain.check_retrain_seed) look a seed up in
configs/seeds.json through `seed_set_of`. Seeds 401-415 are not in that file, so without
help the accepted gates refuse them. `accepted_gate_view(seed)` substitutes, for the
duration of a `with` block and for exactly one admitted RC-1 seed, the seed-set lookup
used by those gates: that seed is reported as "development" and every other seed is
refused. All other accepted gate rules (evaluation refusal, the provisional-value rule,
the config's allowed seed sets, every contract check) run unchanged. The view
  * refuses a seed the accepted registry places in any set other than development
    (so it can never relabel a calibration or evaluation seed);
  * refuses nesting and refuses to start if the lookup is not the accepted function;
  * restores the accepted function on exit, also on error, and verifies the restoration.
No source file is modified; the substitution exists only in the running process.
"""

import contextlib
import hashlib
import json
import threading
from pathlib import Path

from src import cfu_config as _cfu_config
from src import config as _config
from src import retrain as _retrain

REGISTRY_PATH = Path("rc1/seeds_rc1.json")
CONFIRMATION_LOCK_PATH = Path("rc1/confirmation_authorized.json")
ROLES = ("rc1_engineering", "rc1_selection", "rc1_confirmation")
EXPECTED = {
    "rc1_engineering": [42],
    "rc1_selection": [401, 402, 403, 404, 405],
    "rc1_confirmation": [411, 412, 413, 414, 415],
}
REFUSED_EXPLICIT = (set(range(101, 106)) | set(range(201, 211)) | set(range(300, 400)))
LOCK_KEYS = ("schema", "selection_record", "selection_record_sha256", "authorized_by",
             "authorized_on", "note")

# The accepted lookup, captured at import (before any substitution can exist).
ACCEPTED_SEED_SET_OF = _config.seed_set_of
_TARGETS = ((_config, "seed_set_of"), (_cfu_config, "seed_set_of"), (_retrain, "seed_set_of"))
_VIEW_LOCK = threading.Lock()
_VIEW_ACTIVE = [False]


class GateRefused(PermissionError):
    """An RC-1 seed gate refused the request; nothing was run."""


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


class Registry:
    """Validated RC-1 registry. `role(seed)` is the only admission path."""

    def __init__(self, path=REGISTRY_PATH, lock_path=CONFIRMATION_LOCK_PATH, root="."):
        self.root = Path(root)
        self.path = self.root / Path(path)
        self.lock_path = self.root / Path(lock_path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        self._validate(data)
        self.data = data
        self.alpha = data["alpha"]

    @staticmethod
    def _validate(data):
        if data.get("schema") != 1 or data.get("registry") != "rc1_seed_registry":
            raise GateRefused("seeds_rc1.json: wrong schema or registry name")
        if data.get("alpha") != 0.5:
            raise GateRefused("seeds_rc1.json: RC-1 is fixed to alpha 0.5")
        for role, want in EXPECTED.items():
            got = data.get(role)
            if got != want or not all(_is_int(s) for s in got):
                raise GateRefused(f"seeds_rc1.json: {role} = {got!r}; approved value {want!r}")
        seen = [s for role in ROLES for s in data[role]]
        if len(seen) != len(set(seen)):
            raise GateRefused("seeds_rc1.json: a seed appears in two roles")
        if set(seen) & REFUSED_EXPLICIT:
            raise GateRefused("seeds_rc1.json: a role contains a refused seed")
        if data.get("confirmation_lock") != CONFIRMATION_LOCK_PATH.as_posix():
            raise GateRefused("seeds_rc1.json: confirmation_lock path differs")

    def role_of(self, seed):
        """The role of `seed` without the confirmation lock check (planning only)."""
        if not _is_int(seed):
            raise GateRefused(f"seed must be an int, got {seed!r}")
        if seed in REFUSED_EXPLICIT:
            raise GateRefused(f"seed {seed} is refused by RC-1 (main-study calibration, "
                              "evaluation or reserved 300-399)")
        for role in ROLES:
            if seed in self.data[role]:
                return role
        raise GateRefused(f"seed {seed} is not an RC-1 seed")

    def confirmation_lock(self):
        """The validated lock dict, or raise GateRefused."""
        if not self.lock_path.is_file():
            raise GateRefused("confirmation seeds are locked: "
                              f"{CONFIRMATION_LOCK_PATH.as_posix()} does not exist")
        lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
        if not isinstance(lock, dict) or tuple(sorted(lock)) != tuple(sorted(LOCK_KEYS)):
            raise GateRefused(f"confirmation lock keys must be exactly {sorted(LOCK_KEYS)}")
        if lock["schema"] != 1:
            raise GateRefused("confirmation lock: wrong schema")
        rec = self.root / Path(lock["selection_record"])
        if not rec.is_file():
            raise GateRefused(f"confirmation lock: selection record {rec} does not exist")
        if sha256_file(rec) != lock["selection_record_sha256"]:
            raise GateRefused("confirmation lock: selection record hash does not match")
        sel = json.loads(rec.read_text(encoding="utf-8"))
        if sel.get("kind") != "rc1_selection_record" or not sel.get("c_star"):
            raise GateRefused("confirmation lock: the named file is not a sealed selection "
                              "record with a selected cell")
        return lock

    def role(self, seed):
        """Admit `seed` and return its role, or raise GateRefused."""
        role = self.role_of(seed)
        if role == "rc1_confirmation":
            self.confirmation_lock()
        return role

    def seeds(self, role):
        return list(self.data[role])


@contextlib.contextmanager
def accepted_gate_view(seed, registry):
    """Present one admitted RC-1 seed to the accepted gates as a development seed."""
    role = registry.role(seed)
    try:
        accepted = ACCEPTED_SEED_SET_OF(seed)
    except ValueError:
        accepted = None                      # not in configs/seeds.json at all
    if accepted not in (None, "development"):
        raise GateRefused(f"seed {seed} is a {accepted} seed in configs/seeds.json; RC-1 "
                          "never relabels it")
    if not _VIEW_LOCK.acquire(blocking=False) or _VIEW_ACTIVE[0]:
        raise GateRefused("accepted_gate_view is already active (nesting refused)")
    try:
        for mod, name in _TARGETS:
            if getattr(mod, name) is not ACCEPTED_SEED_SET_OF:
                raise GateRefused(f"{mod.__name__}.{name} is not the accepted lookup")

        def rc1_seed_set_of(s, seeds_path=None):
            if not _is_int(s) or int(s) != seed:
                raise PermissionError(f"RC-1 gate view admits seed {seed} only; got {s!r}")
            return "development"

        rc1_seed_set_of.rc1_view_seed = seed
        _VIEW_ACTIVE[0] = True
        try:
            for mod, name in _TARGETS:
                setattr(mod, name, rc1_seed_set_of)
            yield role
        finally:
            for mod, name in _TARGETS:
                setattr(mod, name, ACCEPTED_SEED_SET_OF)
            _VIEW_ACTIVE[0] = False
            if any(getattr(mod, name) is not ACCEPTED_SEED_SET_OF for mod, name in _TARGETS):
                raise RuntimeError("accepted seed lookup was not restored")
    finally:
        _VIEW_LOCK.release()


def view_is_inactive():
    return (not _VIEW_ACTIVE[0]
            and all(getattr(m, n) is ACCEPTED_SEED_SET_OF for m, n in _TARGETS))
