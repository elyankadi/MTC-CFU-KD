"""CFU development runner: durable multi-round CFU with checkpoints and recovery (F10.6).

    python -m src.unlearn_cfu --manifest PATH --m0 PATH [--rounds T] --device {cpu,cuda}
                              [--config configs/cfu_dev.json] [--out-root outputs/runs]
                              [--resume] [--allow-dirty] [--quarantine-invalid]
                              [--stop-after-round K] [--clear-stale-lock]
    python -m src.unlearn_cfu --verify RUN_DIR --from-round K [--report PATH]
    python -m src.unlearn_cfu --audit RUN_DIR [--report PATH]

Approved F10.6 final specification (8 Nov 2026) with the approved clarifications C-1, C-2
(L6, provenance.json) and the U6/U7 corrections of 9 Nov 2026. Development seed 42 only.

The accepted F10.4 `cfu_round` is called unchanged for t = 1..T, each round starting from
the previous post-calibration state (round 0 = M0, the accepted F7 round-12 fixture copied
into m0/). Per round: compare with archived evidence (if any), then create
checkpoints/pre_round_t.pt and post_round_t.pt exclusively, then append the hash-chained
log record. A round is committed only when its complete record exists; a complete record
whose checkpoint is missing or corrupt is CORRUPT_COMMITTED (refused, never repaired).

Evidence from interrupted work (orphan files without a record, archived log copies) is
admitted only after identity, phase, round, schema, hash, consistency and lineage checks,
and is compared per part (pre, post, record). `recompute_verified` names exactly the items
checked; a part without evidence is `computed_without_archive`. A torn log fragment is
kept as byte evidence only: it is not a record (record part: computed_without_archive,
partial_line true). Contradictory evidence always refuses.

No file is ever overwritten: checkpoints, m0/m0.pt and m0/provenance.json are created with
cfu_checkpoint.create_exclusive (temporary file + os.link + unlink); evidence and
quarantine moves use move_no_clobber. os.replace is used only for run.json and the log
truncation. --verify and --audit take no lock and write nothing; they refuse unless the
lock is NONE (checked before any run file is opened) and detect changes by tree hashes.

The F7 fixture is unmarked and is not trained to T_l (D9 pending); the configuration is
provisional (D12 proposed). Nothing here is evidence of unlearning or forgetting.
"""

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import src  # noqa: F401  (CUBLAS_WORKSPACE_CONFIG before torch is used)

import torch

from src import cfu_checkpoint as cx
from src import cfu_config as ccfg
from src import cfu_round as cr
from src import checkpoint as ck
from src import contrastive as cl
from src import frozen_baseline as fb
from src import run_lock
from src import train_fedavg as tf
from src.checkpoint import weights_sha256
from src.config import config_sha256, load_config, recipe_sha256, validate_config
from src.data import (CIFAR10Local, leaver_id, load_manifest, retained_client_ids,
                      verify_cifar_files, verify_manifest_dataset)
from src.env import configure_determinism
from src.partition import canonical_json, manifest_hash, validate_partition

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = PROJECT_ROOT / "spec" / "f10_frozen_baseline.json"
DEFAULT_CONFIG = "configs/cfu_dev.json"
SCHEMA = 1
KIND = "f10_cfu_round"
RUN_KIND = "f10_cfu_run"
LOG_NAME, RUN_JSON = "rounds.jsonl", "run.json"
CKPT_DIR, M0_DIR, M0_NAME, PROV_NAME = "checkpoints", "m0", "m0.pt", "provenance.json"
DISCARDED_DIR, QUARANTINE_DIR = "discarded", "quarantine"
SESSION_DIR_RE = re.compile(r"^session([1-9]\d*)$")
COPY_RE = re.compile(r"^session([1-9]\d*)_original_rounds\.jsonl$")
VOLATILE_TOP = ("session", "prev_record_sha256", "timing", "max_gpu_mem_mb")
VOLATILE_FILE = ("file_sha256",)
VOLATILE_CORE = ("global_rng_changed",)
PARTS = ("pre", "post")
PHASE_OF = {"pre": "cfu_pre", "post": "cfu_post"}
DECISION_STATUS = {"D9": "reserved", "D10": "reserved (addendum proposed)",
                   "D11": "proposed", "D12": "proposed"}
OUTCOME_EXIT = {"CLEAN": 0, "RECOVERED": 0, "INCOMPLETE": 5, "RECOVERABLE": 5,
                "NEEDS_QUARANTINE": 6, "PROBLEMS": 1}
INTERPRETATION = (
    "A development execution of the CFU reconstruction from the unmarked F7 fixture with "
    "provisional settings. Records and checkpoints describe the computation only; nothing "
    "here is evidence of unlearning or forgetting.")


class RunRefused(Exception):
    """Refused before any change (exit code 2)."""


class DeterminismError(RuntimeError):
    """A recomputed part differs from admitted archived evidence."""


class CodeChanged(RuntimeError):
    """The source snapshot changed while the run was executing."""


# --- small utilities ----------------------------------------------------------------------------
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_text(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _write_json_atomic(path, obj):
    """run.json only: replacing is the intended semantics (F6 pattern)."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _append_line(path, text):
    with Path(path).open("a", encoding="ascii", newline="\n") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())


def _rel(rd, p):
    return Path(p).relative_to(rd).as_posix()


def tree_sha256(run_dir):
    """(digest, unreadable) over sorted relative paths, sizes and SHA-256 of every file."""
    run_dir = Path(run_dir)
    h = hashlib.sha256()
    unreadable = []
    for p in sorted((q for q in run_dir.rglob("*") if q.is_file()),
                    key=lambda q: q.relative_to(run_dir).as_posix()):
        rel = p.relative_to(run_dir).as_posix()
        try:
            digest, size = cx.file_sha256(p), p.stat().st_size
        except OSError:
            unreadable.append(rel)
            digest, size = "unreadable", -1
        h.update(f"{rel}\0{size}\0{digest}\n".encode("utf-8"))
    return h.hexdigest(), unreadable


# --- views --------------------------------------------------------------------------------------------
def compared_view(record):
    """The record without exactly the enumerated volatile leaves (spec 4.3)."""
    view = {k: copy.deepcopy(v) for k, v in record.items() if k not in VOLATILE_TOP}
    files = view.get("files")
    if isinstance(files, dict):
        view["files"] = {part: ({k: x for k, x in f.items() if k not in VOLATILE_FILE}
                                if isinstance(f, dict) else f) for part, f in files.items()}
    core = view.get("core")
    if isinstance(core, dict):
        view["core"] = {k: x for k, x in core.items() if k not in VOLATILE_CORE}
    return view


def compared_json(record):
    return canonical_json(compared_view(record))


def core_sha256(core):
    """round_core_sha256: SHA-256 of the compared view of a round's core."""
    return _sha_text(canonical_json({k: v for k, v in core.items() if k not in VOLATILE_CORE}))


# --- log -----------------------------------------------------------------------------------------------
def parse_log_text(text, run_id=None):
    """(records, raw_lines, partial_fragment); F6 rules plus `kind`."""
    if text == "":
        parts, partial = [], None
    elif text.endswith("\n"):
        parts, partial = text[:-1].split("\n"), None
    else:
        parts = text.split("\n")
        partial = parts.pop()
    records, prev = [], None
    for i, line in enumerate(parts):
        try:
            rec = json.loads(line)
        except ValueError as exc:
            raise RunRefused(f"log line {i} is not valid JSON") from exc
        if not isinstance(rec, dict) or canonical_json(rec) != line:
            raise RunRefused(f"log line {i} is not in canonical form")
        if rec.get("schema") != SCHEMA or rec.get("round") != i or rec.get("kind") != KIND:
            raise RunRefused(f"log line {i}: unexpected schema, kind or round")
        if run_id is not None and rec.get("run_id") != run_id:
            raise RunRefused(f"log line {i}: record belongs to another run")
        if rec.get("prev_record_sha256") != prev:
            raise RunRefused(f"log line {i}: hash chain broken")
        prev = tf.record_sha256(rec)
        records.append(rec)
    return records, parts, partial


def read_log(path, run_id=None):
    try:
        text = Path(path).read_bytes().decode("ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise RunRefused(f"log unreadable: {exc}") from exc
    return parse_log_text(text, run_id)


# --- paths and M0 --------------------------------------------------------------------------------------
def check_out_root(out_root):
    p = Path(out_root)
    p = (p if p.is_absolute() else PROJECT_ROOT / p).resolve()
    outputs = (PROJECT_ROOT / "outputs").resolve()
    if p != outputs and outputs not in p.parents:
        raise RunRefused(f"out_root {p} is not under {outputs}")
    parts = (outputs / "partitions").resolve()
    if p == parts or parts in p.parents:
        raise RunRefused("out_root must not lie inside outputs/partitions")
    try:
        roots = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["artifact_roots"]
    except (OSError, ValueError, KeyError) as exc:
        raise RunRefused(f"frozen baseline unreadable: {exc}") from exc
    for r in roots:
        rr = (PROJECT_ROOT / r).resolve()
        if p == rr or rr in p.parents:
            raise RunRefused(f"out_root must not lie inside the frozen artifact root {r}")
    return p


def frozen_artifacts(baseline, root=PROJECT_ROOT):
    """{resolved path: file SHA-256} of every frozen-baseline artifact."""
    return {str((Path(root) / a["path"]).resolve()): a["sha256"] for a in baseline["artifacts"]}


def validate_m0(path, manifest, frozen, device):
    """Development M0 rule (Q6): a frozen-baseline FedAvg checkpoint of this manifest."""
    p = Path(path)
    p = (p if p.is_absolute() else PROJECT_ROOT / p).resolve()
    want = frozen.get(str(p))
    if want is None:
        raise RunRefused(f"M0 {p} is not a frozen-baseline artifact (development rule)")
    if not p.is_file() or ck.file_sha256(p) != want:
        raise RunRefused("M0 file SHA-256 differs from its frozen-baseline entry")
    try:
        state, meta = ck.load_checkpoint(p)
    except ck.CheckpointError as exc:
        raise RunRefused(f"M0 does not load safely: {exc}") from exc
    ident = meta["identity"]
    if meta["phase"] != "fedavg":
        raise RunRefused("M0 is not a FedAvg checkpoint")
    if (meta.get("extra") or {}).get("role") == "retrained_reference":
        raise RunRefused("M0 is a retrained-reference (M_RT) checkpoint")
    if ident["clients"] != sorted((str(c) for c in manifest["clients"]), key=int):
        raise RunRefused("M0 was not trained on all clients of this manifest")
    if ident["manifest_sha256"] != manifest["manifest_sha256"]:
        raise RunRefused("M0 belongs to another manifest")
    if ident["recipe_sha256"] != ccfg.FEDAVG_RECIPE_SHA256:
        raise RunRefused("M0 FedAvg recipe is not the frozen recipe (D11 as recorded)")
    if not isinstance(meta["round"], int) or meta["round"] < 1:
        raise RunRefused("M0 must be a trained FedAvg checkpoint (round >= 1)")
    if meta["env"] != ck.env_fingerprint():
        raise RunRefused("M0 numerical environment differs from the current one (D6)")
    if meta["device"] != ck.device_fingerprint(device):
        raise RunRefused("M0 device fingerprint differs from the current device (D6)")
    try:
        source = p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        source = p.as_posix()
    return {"path": p, "source": source, "file_sha256": want, "size": p.stat().st_size,
            "weights_sha256": meta["weights_sha256"], "round": meta["round"],
            "identity": ident, "state": state,
            "identity_str": f"{p.parent.parent.name}/{p.parent.name}/{p.name}"}


def provenance_bytes(ctx):
    m0 = ctx["m0"]
    body = {"schema": 1, "kind": "f10_cfu_m0_provenance", "source": m0["source"],
            "file_sha256": m0["file_sha256"], "weights_sha256": m0["weights_sha256"],
            "round": m0["round"], "identity": m0["identity"],
            "baseline_entry": {"path": m0["source"], "sha256": m0["file_sha256"]},
            "note": "development fixture: unmarked, not trained to T_l (D9 pending)"}
    return (canonical_json(body) + "\n").encode("ascii")


# --- context ------------------------------------------------------------------------------------------------
def build_context(manifest, manifest_path, cfg, fed_cfg, rounds, device, run_root, code, flags,
                  m0):
    """Validated context (gates first). Reads no file of a run folder."""
    try:
        seed_set = ccfg.check_seed_allowed(cfg, manifest["seed"])     # PermissionError passes
        ccfg.validate_cfu_config(cfg)
        validate_config(fed_cfg)
    except ValueError as exc:
        raise RunRefused(str(exc)) from exc
    fed_recipe = recipe_sha256(fed_cfg)
    if fed_recipe != ccfg.FEDAVG_RECIPE_SHA256 or fed_recipe != cfg["fedavg_recipe_sha256"]:
        raise RunRefused("FedAvg config is not the frozen recipe (D11, as recorded)")
    limit = ccfg.value(cfg, "unlearning.rounds")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= limit:
        raise RunRefused(f"rounds must be an integer in 1..{limit}")
    if device not in ("cpu", "cuda"):
        raise RunRefused("device must be 'cpu' or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise RunRefused("CUDA requested but not available")
    stop = flags.get("stop_after_round")
    if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int)
                             or not 0 <= stop <= rounds):
        raise RunRefused("stop_after_round must be an integer in 0..rounds")
    if code.get("git_dirty") is not False and not flags.get("allow_dirty"):
        raise RunRefused("working tree is dirty or Git is unavailable; development runs need "
                         "--allow-dirty (recorded in run.json)")
    try:
        validate_partition(manifest)
    except AssertionError as exc:
        raise RunRefused(f"manifest does not validate: {exc}") from exc
    if manifest_hash(manifest) != manifest.get("manifest_sha256"):
        raise RunRefused("manifest hash does not match its canonical hash")
    leaver = str(leaver_id(manifest))
    retained = [str(c) for c in retained_client_ids(manifest)]
    sizes = {c: int(manifest["clients"][c]["num_train"]) for c in manifest["clients"]}
    p_u = sizes[leaver] / sum(sizes.values())
    if manifest["leaver"].get("p_u") != p_u:
        raise RunRefused("manifest p_u differs from n_u/n")
    if m0["identity"]["manifest_sha256"] != manifest["manifest_sha256"]:
        raise RunRefused("M0 belongs to another manifest")
    seed = int(manifest["seed"])
    refs = cl.make_references(m0["state"], m0["identity_str"], seed, "cpu")
    cfg_sha, cfg_recipe = ccfg.cfu_config_sha256(cfg), ccfg.cfu_recipe_sha256(cfg)
    t_l = int(m0["round"])
    identity = {
        "mode": seed_set, "seed_set": seed_set, "seed": seed,
        "alpha": float(manifest["alpha"]), "alpha_code": int(manifest["alpha_code"]),
        "manifest_path": str(manifest_path), "manifest_sha256": manifest["manifest_sha256"],
        "cfu_config_name": cfg["config_name"], "cfu_config_sha256": cfg_sha,
        "cfu_recipe_sha256": cfg_recipe, "provisional_keys": ccfg.provisional_keys(cfg),
        "fedavg_config_name": fed_cfg["config_name"],
        "fedavg_config_sha256": config_sha256(fed_cfg), "fedavg_recipe_sha256": fed_recipe,
        "m0": {"source": m0["source"], "file_sha256": m0["file_sha256"],
               "weights_sha256": m0["weights_sha256"], "round": m0["round"]},
        "t_l": t_l, "t_l_source": "m0_checkpoint_round (development; D9 pending)",
        "rounds": rounds, "leaver": leaver, "retained": retained, "p_u": p_u,
        "omega_pre_identity": m0["identity_str"], "omega_pre_sha256": refs.omega_pre_sha256,
        "omega_ran_seed": seed, "omega_ran_sha256": refs.omega_ran_sha256,
        "device_type": device, "data_path": "loader",
        "decision_status": dict(DECISION_STATUS),
    }
    identity = json.loads(canonical_json(identity))
    run_id = (f"a{identity['alpha_code']}_s{seed}__{cfg['config_name']}__c{cfg_sha[:12]}"
              f"__m{m0['weights_sha256'][:12]}__Tl{t_l}__U{rounds}__{device}")
    ckpt_identity = {"seed": seed, "seed_set": seed_set,
                     "manifest_sha256": manifest["manifest_sha256"],
                     "cfu_config_sha256": cfg_sha, "cfu_recipe_sha256": cfg_recipe,
                     "fedavg_recipe_sha256": fed_recipe, "leaver": leaver,
                     "m0_weights_sha256": m0["weights_sha256"],
                     "omega_pre_sha256": refs.omega_pre_sha256,
                     "omega_ran_sha256": refs.omega_ran_sha256}
    device_fp, env_fp = ck.device_fingerprint(device), ck.env_fingerprint()
    return {"cfg": cfg, "fed_cfg": fed_cfg, "manifest": manifest, "seed": seed, "m0": m0,
            "t_l": t_l, "rounds": rounds, "device": device, "leaver": leaver,
            "identity": identity, "ckpt_identity": ckpt_identity, "code": dict(code),
            "run_id": run_id, "run_dir": Path(run_root) / "cfu" / seed_set / run_id,
            "device_fp": device_fp, "env_fp": env_fp,
            "expect": {"run_id": run_id, "t_l": t_l, "identity": ckpt_identity,
                       "device": device_fp, "env": env_fp, "code": dict(code)},
            "flags": {"allow_dirty": bool(flags.get("allow_dirty")),
                      "quarantine_invalid": bool(flags.get("quarantine_invalid")),
                      "stop_after_round": stop,
                      "clear_stale_lock": bool(flags.get("clear_stale_lock"))}}


def _prepare(manifest_path, m0_path, config_path, rounds, device, out_root, flags):
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RunRefused(f"run from the project root {PROJECT_ROOT}")
    try:
        cfg, _ = ccfg.load_cfu_config(config_path)
    except (OSError, ValueError) as exc:
        raise RunRefused(f"CFU config rejected: {exc}") from exc
    try:
        resolved, seed_set, seed, alpha = tf.classify_manifest_path(manifest_path)
    except tf.RunRefused as exc:
        raise RunRefused(str(exc)) from exc
    try:
        ccfg.check_seed_allowed(cfg, seed)                  # before the manifest is opened
        ccfg.check_fedavg_link(cfg)
    except ValueError as exc:
        raise RunRefused(str(exc)) from exc
    run_root = check_out_root(out_root)
    try:
        fed_cfg, _ = load_config(cfg["fedavg_config"])
        manifest = load_manifest(resolved)
        baseline = fb.load_baseline(fb.BASELINE_PATH)
    except (OSError, ValueError, AssertionError, KeyError, fb.BaselineError) as exc:
        raise RunRefused(f"FedAvg config, manifest or frozen baseline rejected: {exc}") from exc
    if manifest["seed"] != seed or float(manifest["alpha"]) != alpha:
        raise RunRefused("manifest seed/alpha differ from its file name")
    code = ck.code_version(PROJECT_ROOT)
    configure_determinism()
    if not torch.are_deterministic_algorithms_enabled():
        raise RunRefused("deterministic algorithms could not be enabled")
    m0 = validate_m0(m0_path, manifest, frozen_artifacts(baseline), device)
    if rounds is None:
        rounds = ccfg.value(cfg, "fixture.rounds")
    return build_context(manifest, resolved.relative_to(PROJECT_ROOT).as_posix(), cfg, fed_cfg,
                         rounds, device, run_root, code, flags, m0)


def _load_data(ctx):
    train = CIFAR10Local(train=True)
    try:
        verify_manifest_dataset(ctx["manifest"], train)
    except ValueError as exc:
        raise RunRefused(f"dataset does not match the manifest: {exc}") from exc
    return train


def _make_refs(ctx, m0_state):
    refs = cl.make_references(m0_state, ctx["m0"]["identity_str"], ctx["seed"], ctx["device"])
    ident = ctx["identity"]
    if refs.omega_pre_sha256 != ident["omega_pre_sha256"] or \
            refs.omega_ran_sha256 != ident["omega_ran_sha256"]:
        raise RunRefused("references rebuilt in this process differ from the run identity")
    return refs


# --- run.json and lock -----------------------------------------------------------------------------------------
class _Run:
    def __init__(self, ctx, data):
        self.ctx, self.path, self.data = ctx, ctx["run_dir"] / RUN_JSON, data

    @property
    def session(self):
        return self.data["sessions"][-1]

    def save(self):
        _write_json_atomic(self.path, self.data)

    def event(self, kind, **fields):
        self.session["events"].append({"type": kind, "utc": _now(), **fields})
        self.save()

    def start_session(self, kind, start_round, command, lock=None):
        self.data["sessions"].append({
            "session": len(self.data["sessions"]) + 1, "kind": kind, "started_utc": _now(),
            "ended_utc": None, "status": "running", "start_round": start_round,
            "last_committed_round": None, "flags": self.ctx["flags"], "code": self.ctx["code"],
            "command": command, "lock": lock, "events": []})
        self.save()

    def end_session(self, status, error=None):
        self.session.update(status=status, ended_utc=_now(), error=error)
        self.save()


def _guarded(run, fn):
    try:
        return fn()
    except KeyboardInterrupt:
        run.end_session("interrupted", error="KeyboardInterrupt")
        raise
    except BaseException as exc:
        run.end_session("failed", error=f"{type(exc).__name__}: {exc}")
        raise


def _acquire_lock(ctx, mode, command):
    lock = run_lock.RunLock(ctx["run_dir"], ctx["run_id"], mode, command,
                            ctx["code"]["git_commit"])
    try:
        return lock.acquire()
    except run_lock.LockError as exc:
        raise RunRefused(str(exc)) from None


def _release_lock(lock, run_obj):
    error = lock.mark_delete()
    try:
        if run_obj is not None and run_obj.data.get("sessions"):
            if error is None:
                run_obj.event("lock_released", nonce=lock.info["nonce"])
            else:
                run_obj.event("lock_release_failed", nonce=lock.info["nonce"], error=error)
    finally:
        lock.close()
    if error is not None:
        print(f"WARNING: run.lock was not removed ({error}); the next resume will need "
              "--clear-stale-lock after this process has exited", file=sys.stderr)


# --- records ---------------------------------------------------------------------------------------------------
def make_record0(ctx, session, m0_file_sha, prov_sha):
    m0 = ctx["m0"]
    rec = {"schema": SCHEMA, "kind": KIND, "run_id": ctx["run_id"], "round": 0,
           "session": session, "prev_record_sha256": None,
           "core": {"t": 0, "t_l": ctx["t_l"], "post_sha256": m0["weights_sha256"],
                    "m0_file_sha256": m0_file_sha, "provenance_sha256": prov_sha,
                    "omega_pre_sha256": ctx["identity"]["omega_pre_sha256"],
                    "omega_ran_sha256": ctx["identity"]["omega_ran_sha256"],
                    "interpretation": INTERPRETATION},
           "files": {"post": {"name": f"{M0_DIR}/{M0_NAME}", "file_sha256": m0_file_sha,
                              "weights_sha256": m0["weights_sha256"]},
                     "provenance": {"name": f"{M0_DIR}/{PROV_NAME}", "file_sha256": prov_sha}},
           "timing": {}, "max_gpu_mem_mb": None}
    return json.loads(canonical_json(rec))


def make_record(ctx, t, session, prev_hash, cfu_rec, files, timing, mem):
    core = {k: v for k, v in cfu_rec.items() if k != "timing"}
    rec = {"schema": SCHEMA, "kind": KIND, "run_id": ctx["run_id"], "round": t,
           "session": session, "prev_record_sha256": prev_hash, "core": core, "files": files,
           "timing": {"cfu_round": cfu_rec.get("timing"), **timing}, "max_gpu_mem_mb": mem}
    return json.loads(canonical_json(rec))


def _files(t, pre_sha, post_sha, pre_file=None, post_file=None):
    return {"pre": {"name": f"{CKPT_DIR}/{cx.checkpoint_name('cfu_pre', t)}",
                    "file_sha256": pre_file, "weights_sha256": pre_sha},
            "post": {"name": f"{CKPT_DIR}/{cx.checkpoint_name('cfu_post', t)}",
                     "file_sha256": post_file, "weights_sha256": post_sha}}


# --- classification (read-only; shared by resume, audit, verify) -------------------------------------------
class Classification:
    def __init__(self):
        self.state = "OK"
        self.records, self.lines, self.partial, self.c = [], [], None, -1
        self.problems, self.invalid, self.recoverable, self.history = [], [], [], []
        self.warnings = []
        self.link_leftovers, self.move_leftovers, self.orphans = [], [], []
        self.invalid_paths = []
        self.evidence, self.fragment_rounds = {}, set()
        self.completed, self.outcome, self.data = False, None, None

    def problem(self, msg):
        self.problems.append(msg)

    def ev(self, t):
        return self.evidence.setdefault(t, {"pre": [], "post": [], "record": [],
                                            "fragment": False})

    def finish(self, ctx):
        if self.state == "INIT" or self.problems:
            self.outcome = "PROBLEMS"
        elif self.invalid:
            self.outcome = "NEEDS_QUARANTINE"
        elif self.link_leftovers or self.move_leftovers or self.orphans or \
                self.partial is not None:
            self.outcome = "RECOVERABLE"
        elif self.completed and self.c == ctx["rounds"]:
            self.outcome = "RECOVERED" if self.history else "CLEAN"
        else:
            self.outcome = "INCOMPLETE"
        return self

    def report(self):
        return {"outcome": self.outcome, "state": self.state, "committed_through": self.c,
                "problems": self.problems, "invalid": self.invalid,
                "recoverable": self.recoverable, "history": self.history,
                "warnings": self.warnings,
                "evidence_rounds": {str(t): {p: [i["source"] for i in e[p]]
                                             for p in ("pre", "post", "record")}
                                    | {"fragment": e["fragment"]}
                                    for t, e in sorted(self.evidence.items())}}


def _admit_file(ctx, rd, path, C, min_round):
    """Admission of a CFU checkpoint file as evidence (spec 6.2); returns an item or None."""
    parsed = cx.parse_name(path.name)
    if parsed is None:
        return None, "not a CFU checkpoint name"
    phase, t = parsed
    if t <= min_round or t > ctx["rounds"]:
        return None, f"round {t} outside {min_round + 1}..{ctx['rounds']}"
    try:
        _, meta = cx.load(path, ctx["expect"])
    except cx.CfuCheckpointError as exc:
        return None, str(exc)
    part = "pre" if phase == "cfu_pre" else "post"
    return {"source": _rel(rd, path), "path": path, "t": t, "part": part,
            "weights_sha256": meta["weights_sha256"],
            "round_core_sha256": meta["round_core_sha256"],
            "prev_post_weights_sha256": meta["prev_post_weights_sha256"],
            "extractor_sha256": meta["extractor_sha256"]}, None


def _check_record0(ctx, rd, rec, C):
    m0 = ctx["m0"]
    core, files = rec.get("core"), rec.get("files")
    if not isinstance(core, dict) or not isinstance(files, dict):
        C.problem("record 0 malformed")
        return
    expected = make_record0(ctx, rec.get("session"), core.get("m0_file_sha256"),
                            core.get("provenance_sha256"))
    if compared_json(rec) != compared_json(expected):
        C.problem("record 0 differs from the run identity")
        return
    for name, key, want in ((M0_NAME, "m0_file_sha256", m0["file_sha256"]),
                            (PROV_NAME, "provenance_sha256", None)):
        p = rd / M0_DIR / name
        if not p.is_file():
            C.problem(f"committed {M0_DIR}/{name} is missing")
            continue
        got = cx.file_sha256(p)
        if got != core[key] or (want is not None and got != want):
            C.problem(f"committed {M0_DIR}/{name} differs from record 0 or the frozen source")
        if cx.nlink(p) != 1:
            C.problem(f"committed {M0_DIR}/{name} has st_nlink != 1")
    prov = rd / M0_DIR / PROV_NAME
    if prov.is_file() and prov.read_bytes() != provenance_bytes(ctx):
        C.problem("m0/provenance.json differs from the expected provenance")


def _check_committed_round(ctx, rd, rec, t, prev_post, C):
    """A complete record t in the current log: its checkpoints must be exactly right.

    Any failure is CORRUPT_COMMITTED (U7 correction): refused, never quarantined.
    """
    core, files = rec.get("core"), rec.get("files")
    if not isinstance(core, dict) or not isinstance(files, dict) or sorted(files) != sorted(PARTS):
        C.problem(f"record {t} malformed")
        return None
    if core.get("t") != t or core.get("t_l") != ctx["t_l"] or core.get("prev_sha256") != prev_post:
        C.problem(f"record {t}: round, T_l or chain of states inconsistent")
        return None
    csha = core_sha256(core)
    for part in PARTS:
        f = files[part]
        want_name = f"{CKPT_DIR}/{cx.checkpoint_name(PHASE_OF[part], t)}"
        if not isinstance(f, dict) or f.get("name") != want_name:
            C.problem(f"record {t}: {part} file entry malformed")
            continue
        p = rd / want_name
        if not p.is_file():
            C.problem(f"CORRUPT_COMMITTED: {want_name} of committed round {t} is missing")
            continue
        if cx.file_sha256(p) != f.get("file_sha256"):
            C.problem(f"CORRUPT_COMMITTED: {want_name} differs from its committed hash")
            continue
        try:
            _, meta = cx.load(p, ctx["expect"])
        except cx.CfuCheckpointError as exc:
            C.problem(f"CORRUPT_COMMITTED: {want_name}: {exc}")
            continue
        checks = (meta["weights_sha256"] == f.get("weights_sha256") == core.get(f"{part}_sha256"),
                  meta["round_core_sha256"] == csha,
                  meta["prev_post_weights_sha256"] == prev_post,
                  meta["extractor_sha256"] == core.get("extractor_sha256"),
                  meta["head_sha256"] == core.get(f"head_sha256_{part}"))
        if not all(checks):
            C.problem(f"CORRUPT_COMMITTED: {want_name} is inconsistent with record {t} "
                      "(weights, round core, lineage, extractor or head)")
        if cx.nlink(p) != 1:
            C.problem(f"CORRUPT_COMMITTED: {want_name} has st_nlink != 1")
    return core.get("post_sha256")


def _prove_link_leftover(ctx, rd, X, C, pids, orphan_paths, committed_paths, m0_check):
    """L1-L8 (spec 5.4, C-1). Returns 'LINK_LEFTOVER', 'INVALID:<why>' or 'CONTRADICTORY:<why>'."""
    parsed = cx.parse_tmp_name(X.name)                                        # L1
    if parsed is None:
        return "INVALID:name does not match the temporary-file pattern"
    dest, pid, _ = parsed
    folder = X.parent.name
    is_round = cx.parse_name(dest) is not None
    if (is_round and folder != CKPT_DIR) or (not is_round and folder != M0_DIR) \
            or X.parent.parent != rd:                                            # L3
        return "INVALID:temporary file in a folder where its destination cannot appear"
    D = X.parent / dest
    if not D.is_file():                                                          # L2
        return "INVALID:destination does not exist"
    same, n = cx.same_file(X, D)                                                 # L4
    if not same:
        return "INVALID:not proven to be the same file as its destination"
    if n != 2:                                                                   # L5
        return f"INVALID:st_nlink {n} != 2"
    if pid not in pids:                                                          # L6 (C-1)
        return f"INVALID:pid {pid} is not the lock pid of any recorded session"
    if str(D) in committed_paths:                                                # order
        return "CONTRADICTORY:leftover of a committed destination is impossible by the write order"
    if is_round:                                                                 # L7
        if str(D) not in orphan_paths:
            return "INVALID:destination is not an admitted orphan"
    elif not m0_check(D):
        return "INVALID:m0/ destination fails its content check"
    if cx.file_sha256(X) != cx.file_sha256(D):                                   # L8
        return "INVALID:bytes differ from the destination"
    return "LINK_LEFTOVER"


def classify(ctx, run_dir):
    """Read-only classification of a run folder (spec 7.1). Never writes."""
    rd = Path(run_dir)
    C = Classification()
    R = ctx["rounds"]
    try:
        data = json.loads((rd / RUN_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        C.state = "INIT" if not (rd / RUN_JSON).exists() else "OK"
        C.problem(f"{RUN_JSON} unreadable: {exc}")
        return C.finish(ctx)
    C.data = data
    if not isinstance(data, dict) or data.get("run_id") != ctx["run_id"] \
            or data.get("identity") != ctx["identity"] or data.get("kind") != RUN_KIND:
        C.problem("run identity differs from the reconstructed context")
        return C.finish(ctx)
    sessions = data.get("sessions") or []
    pids = {s["lock"]["pid"] for s in sessions
            if isinstance(s.get("lock"), dict) and isinstance(s["lock"].get("pid"), int)}
    session_numbers = {s.get("session") for s in sessions}
    C.completed = bool(sessions) and sessions[-1].get("status") == "completed"

    # log and committed prefix
    log = rd / LOG_NAME
    records = []
    if log.is_file():
        try:
            records, lines, partial = read_log(log, ctx["run_id"])
        except RunRefused as exc:
            C.problem(f"CORRUPT_COMMITTED: {exc}")
            return C.finish(ctx)
        C.records, C.lines, C.partial = records, lines, partial
    if not records:
        C.state = "INIT"
        C.problem("setup interrupted: no committed round 0 (no silent restart)")
        _classify_m0_dir(ctx, rd, C, pids, committed=False)
        return C.finish(ctx)
    if len(records) - 1 > R:
        C.problem("log holds rounds beyond R")
        return C.finish(ctx)
    _check_record0(ctx, rd, records[0], C)
    prev_post = ctx["m0"]["weights_sha256"]
    committed_core = {0: None}
    for t in range(1, len(records)):
        prev_post = _check_committed_round(ctx, rd, records[t], t, prev_post, C)
        committed_core[t] = records[t].get("core")
        if prev_post is None:
            break
    C.c = c = len(records) - 1
    if C.partial is not None:
        C.recoverable.append(f"torn last log line (round {c + 1} fragment, byte evidence only)")
        C.ev(c + 1)["fragment"] = True
        C.fragment_rounds.add(c + 1)
    committed_paths = {str(rd / M0_DIR / M0_NAME), str(rd / M0_DIR / PROV_NAME)}
    for t in range(1, c + 1):
        for part in PARTS:
            committed_paths.add(str(rd / CKPT_DIR / cx.checkpoint_name(PHASE_OF[part], t)))

    # checkpoints/: orphans, temporary files, unknown files
    ckdir = rd / CKPT_DIR
    orphans, tmps, others = [], [], []
    for p in sorted(ckdir.iterdir()) if ckdir.is_dir() else []:
        if str(p) in committed_paths:
            continue
        if p.is_dir():
            C.invalid.append(f"unexpected folder {CKPT_DIR}/{p.name}")
            C.invalid_paths.append(p)
            continue
        if cx.parse_name(p.name) is not None:
            item, why = _admit_file(ctx, rd, p, C, c)
            if item is None:
                others.append((p, f"orphan not admitted: {why}"))
            else:
                orphans.append(item)
        elif cx.parse_tmp_name(p.name) is not None:
            tmps.append(p)
        else:
            others.append((p, "unknown file"))

    # archived evidence and quarantine (session folders must be recorded)
    archived_files, quarantined = {}, {}
    for top, store in ((DISCARDED_DIR, archived_files), (QUARANTINE_DIR, quarantined)):
        base = rd / top
        for e in sorted(base.iterdir()) if base.is_dir() else []:
            m = SESSION_DIR_RE.match(e.name)
            if e.is_dir() and m:
                if int(m.group(1)) not in session_numbers:
                    C.problem(f"CONTRADICTORY: {top}/{e.name} belongs to no recorded session")
                    continue
                for f in sorted(e.iterdir()):
                    if f.is_file():
                        store.setdefault(f.name, []).append(f)
                    else:
                        C.problem(f"CONTRADICTORY: unexpected folder {_rel(rd, f)}")
                C.history.append(f"{top}/{e.name}")
            elif top == DISCARDED_DIR and e.is_file() and COPY_RE.match(e.name):
                if int(COPY_RE.match(e.name).group(1)) not in session_numbers:
                    C.problem(f"CONTRADICTORY: {top}/{e.name} belongs to no recorded session")
                    continue
                _admit_log_copy(ctx, rd, e, C, records)
                C.history.append(f"{top}/{e.name}")
            else:
                C.warnings.append(f"unrecognised entry {top}/{e.name}")
    if (rd / run_lock.EVIDENCE_DIR).is_dir():
        C.history.append(f"{run_lock.EVIDENCE_DIR}/ (stale-lock evidence)")

    # interrupted moves (M1) and distinct copies (M2/M3), for every source in checkpoints/
    partnered = set()
    move_sources = set()
    for p in [i["path"] for i in orphans] + tmps + [q for q, _ in others]:
        for A in archived_files.get(p.name, []) + quarantined.get(p.name, []):
            same, n = cx.same_file(p, A)
            if same and n == 2:
                C.move_leftovers.append((p, A))
                C.recoverable.append(f"interrupted move {_rel(rd, p)} -> {_rel(rd, A)}")
                partnered.update({str(p), str(A)})
                move_sources.add(str(p))
            elif same:
                C.problem(f"CONTRADICTORY: {_rel(rd, p)} shares an inode with {_rel(rd, A)} "
                          f"and {n} links")
    orphans = [i for i in orphans if str(i["path"]) not in move_sources]
    tmps = [p for p in tmps if str(p) not in move_sources]
    others = [(p, w) for p, w in others if str(p) not in move_sources]

    # archived file evidence
    archived_items = []
    for name, paths in archived_files.items():
        for A in paths:
            item, why = _admit_file(ctx, rd, A, C, 0)
            if item is None:
                C.problem(f"CONTRADICTORY: archived evidence {_rel(rd, A)} fails admission: {why}")
            else:
                archived_items.append(item)

    # link-window leftovers (L1-L8)
    orphan_paths = {str(i["path"]) for i in orphans}
    for X in tmps:
        verdict = _prove_link_leftover(ctx, rd, X, C, pids, orphan_paths, committed_paths,
                                       lambda D: False)
        if verdict == "LINK_LEFTOVER":
            D = X.parent / cx.parse_tmp_name(X.name)[0]
            C.link_leftovers.append((X, D))
            C.recoverable.append(f"link-window leftover {_rel(rd, X)} of {_rel(rd, D)}")
            partnered.update({str(X), str(D)})
        elif verdict.startswith("CONTRADICTORY"):
            C.problem(f"{verdict}: {_rel(rd, X)}")
        else:
            others.append((X, verdict.split(":", 1)[1]))

    # unexplained links: every non-committed file must have one link unless partnered
    for p, why in others:
        try:
            n = cx.nlink(p)
        except OSError:
            n = 1
        if n != 1 and str(p) not in partnered:
            C.invalid.append(f"{_rel(rd, p)}: {why}")
            C.problem(f"CONTRADICTORY: {_rel(rd, p)} shares an inode ({n} links); quarantine "
                      "refused")
        else:
            C.invalid.append(f"{_rel(rd, p)}: {why}")
            C.invalid_paths.append(p)
    for item in orphans + archived_items:
        if cx.nlink(item["path"]) != 1 and str(item["path"]) not in partnered:
            C.problem(f"CONTRADICTORY: {item['source']} has unexplained links")
    for paths in quarantined.values():
        for q in paths:
            if cx.nlink(q) != 1 and str(q) not in partnered:
                C.problem(f"CONTRADICTORY: {_rel(rd, q)} has unexplained links")

    _classify_m0_dir(ctx, rd, C, pids, committed=True)
    _classify_top(rd, C)

    # evidence assembly and consistency (spec 6.2)
    for item in orphans:
        C.orphans.append(item["path"])
        C.recoverable.append(f"orphan {item['source']} (uncommitted; evidence only)")
    for item in orphans + archived_items:
        t = item["t"]
        if t <= c:
            want = records[t]["files"][item["part"]]["weights_sha256"]
            if item["weights_sha256"] != want or \
                    item["round_core_sha256"] != core_sha256(committed_core[t]):
                C.problem(f"CONTRADICTORY: {item['source']} contradicts committed round {t}")
            continue
        C.ev(t)[item["part"]].append(item)
    _check_evidence(C, records, c)
    return C.finish(ctx)


def _admit_log_copy(ctx, rd, path, C, records):
    try:
        copy_records, _, partial = read_log(path, ctx["run_id"])
    except RunRefused as exc:
        C.problem(f"CONTRADICTORY: archived log copy {_rel(rd, path)} fails integrity: {exc}")
        return
    if len(copy_records) - 1 > ctx["rounds"]:
        C.problem(f"CONTRADICTORY: {_rel(rd, path)} holds rounds beyond R")
        return
    for t in range(min(len(records), len(copy_records))):
        if compared_json(records[t]) != compared_json(copy_records[t]):
            C.problem(f"CONTRADICTORY: {_rel(rd, path)} disagrees with the log at round {t}")
            return
    for t in range(len(records), len(copy_records)):
        rec = copy_records[t]
        files = rec.get("files") or {}
        C.ev(t)["record"].append({
            "source": _rel(rd, path), "view": compared_json(rec),
            "core_sha256": core_sha256(rec.get("core") or {}),
            "prev": (rec.get("core") or {}).get("prev_sha256"),
            "files_weights": {p: (files.get(p) or {}).get("weights_sha256") for p in PARTS}})
    if partial is not None:
        C.ev(len(copy_records))["fragment"] = True
        C.fragment_rounds.add(len(copy_records))


def _check_evidence(C, records, c):
    """Within-part, cross-part, record and lineage consistency (spec 6.2); CONTRADICTORY."""
    committed_post = records[c]["core"]["post_sha256"] if c >= 0 and records else None
    for t, e in sorted(C.evidence.items()):
        for part in PARTS:
            keys = {(i["weights_sha256"], i["round_core_sha256"]) for i in e[part]}
            if len(keys) > 1:
                C.problem(f"CONTRADICTORY: {part} evidence for round {t} disagrees "
                          f"({[i['source'] for i in e[part]]})")
        files = e["pre"] + e["post"]
        if len({(i["round_core_sha256"], i["prev_post_weights_sha256"], i["extractor_sha256"])
                for i in files}) > 1:
            C.problem(f"CONTRADICTORY: pre and post evidence for round {t} disagree")
        views = {r["view"] for r in e["record"]}
        if len(views) > 1:
            C.problem(f"CONTRADICTORY: archived records for round {t} disagree")
        for r in e["record"]:
            for part in PARTS:
                for i in e[part]:
                    if r["files_weights"][part] != i["weights_sha256"] or \
                            r["core_sha256"] != i["round_core_sha256"]:
                        C.problem(f"CONTRADICTORY: {i['source']} contradicts {r['source']}")
        prevs = {i["prev_post_weights_sha256"] for i in files} | {r["prev"] for r in e["record"]}
        if t == c + 1:
            if prevs - {committed_post}:
                C.problem(f"CONTRADICTORY: evidence for round {t} does not continue the "
                          "committed state")
        elif t > c + 1 and C.evidence.get(t - 1, {}).get("post"):
            want = {i["weights_sha256"] for i in C.evidence[t - 1]["post"]}
            if prevs - want:
                C.problem(f"CONTRADICTORY: lineage break between evidence {t - 1} and {t}")


def _classify_m0_dir(ctx, rd, C, pids, committed):
    d = rd / M0_DIR
    for p in sorted(d.iterdir()) if d.is_dir() else []:
        if p.name in (M0_NAME, PROV_NAME):
            continue
        if cx.parse_tmp_name(p.name) is None:
            C.invalid.append(f"{M0_DIR}/{p.name}: unknown file")
            C.invalid_paths.append(p)
            continue
        if committed:
            dest = p.parent / cx.parse_tmp_name(p.name)[0]
            same, _ = cx.same_file(p, dest)
            if same:
                C.problem(f"CONTRADICTORY: {M0_DIR}/{p.name} is a leftover of a committed "
                          "destination (impossible by the write order)")
            else:
                C.invalid.append(f"{M0_DIR}/{p.name}: unproven temporary file")
                C.invalid_paths.append(p)
            continue

        def m0_check(D):
            if D.name == M0_NAME:
                return cx.file_sha256(D) == ctx["m0"]["file_sha256"]
            return D.read_bytes() == provenance_bytes(ctx)
        verdict = _prove_link_leftover(ctx, rd, p, C, pids, set(), set(), m0_check)
        label = "proven link-window leftover" if verdict == "LINK_LEFTOVER" else verdict
        C.warnings.append(f"setup leftover {M0_DIR}/{p.name}: {label} (S1 INIT; not completed)")


def _classify_top(rd, C):
    allowed = {RUN_JSON, LOG_NAME, CKPT_DIR, M0_DIR, DISCARDED_DIR, QUARANTINE_DIR,
               run_lock.EVIDENCE_DIR, run_lock.LOCK_NAME}
    for p in sorted(rd.iterdir()):
        if p.name in allowed:
            continue
        if p.name.startswith(f"{RUN_JSON}.tmp-") or p.name.startswith(f"{LOG_NAME}.tmp-") \
                or p.name.startswith(cx.PROBE_PREFIX):
            C.warnings.append(f"leftover kept as evidence: {p.name}")
        else:
            C.warnings.append(f"unrecognised entry: {p.name}")


# --- evidence comparison and the round loop ---------------------------------------------------------
def _compare_evidence(run, t, candidate, core_sha, evidence, verified):
    e = evidence.get(t) or {"pre": [], "post": [], "record": [], "fragment": False}
    core = candidate["core"]
    status = {}
    for part in PARTS:
        items = e[part]
        if items:
            for it in items:
                if it["weights_sha256"] != core[f"{part}_sha256"] or \
                        it["round_core_sha256"] != core_sha:
                    raise DeterminismError(f"round {t} {part}: recomputed state differs from "
                                           f"{it['source']}")
            run.event("recompute_verified", round=t, part=part,
                      sources=[it["source"] for it in items])
            status[part] = "verified"
        else:
            run.event("computed_without_archive", round=t, part=part)
            status[part] = "without_archive"
    view = compared_json(candidate)
    if e["record"]:
        for it in e["record"]:
            if it["view"] != view:
                raise DeterminismError(f"round {t} record: recomputed record differs from "
                                       f"{it['source']}")
        run.event("recompute_verified", round=t, part="record",
                  sources=[it["source"] for it in e["record"]])
        status["record"] = "verified"
    else:
        run.event("computed_without_archive", round=t, part="record",
                  partial_line=bool(e["fragment"]))
        status["record"] = "without_archive"
    verified[str(t)] = status


def _train(ctx, run, dataset, refs, state, start, prev_hash, evidence, resumed):
    R, dev = ctx["rounds"], torch.device(ctx["device"])
    stop = ctx["flags"]["stop_after_round"]
    cuda = dev.type == "cuda"
    rd = ctx["run_dir"]
    verified = {}

    def summary():
        if resumed:
            pending = sorted(t for t in evidence if t >= start and str(t) not in verified)
            run.event("verification_summary", rounds=verified,
                      archived_rounds_not_reached=pending)

    if stop is not None and start > stop:
        summary()
        run.end_session("stopped")
        return "stopped"
    for t in range(start, R + 1):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = cr.cfu_round(state, t, ctx["t_l"], refs, dataset, ctx["manifest"], ctx["cfg"],
                           ctx["fed_cfg"], device=dev,
                           expected_prev_sha256=weights_sha256(state))
        round_s = time.perf_counter() - t0
        mem = (torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else None
        core = {k: v for k, v in res.record.items() if k != "timing"}
        core_sha = core_sha256(json.loads(canonical_json(core)))
        candidate = make_record(ctx, t, None, None, res.record,
                                _files(t, core["pre_sha256"], core["post_sha256"]), {}, None)
        if resumed:
            _compare_evidence(run, t, candidate, core_sha, evidence, verified)
        if ck.source_snapshot_sha256(PROJECT_ROOT) != ctx["code"]["snapshot_sha256"]:
            raise CodeChanged("source files changed during the run")
        w0 = time.perf_counter()
        shas = {}
        for part, st in (("pre", res.state_pre), ("post", res.state_post)):
            meta = cx.make_meta(PHASE_OF[part], t, ctx["t_l"], ctx["run_id"],
                                ctx["ckpt_identity"], ctx["device_fp"], ctx["env_fp"],
                                ctx["code"], st, core["prev_sha256"], core_sha)
            shas[part] = cx.save(rd / CKPT_DIR / cx.checkpoint_name(PHASE_OF[part], t), st,
                                 meta)
        files = _files(t, core["pre_sha256"], core["post_sha256"], shas["pre"], shas["post"])
        record = make_record(ctx, t, run.session["session"], prev_hash, res.record, files,
                             {"round_s": round_s, "write_s": time.perf_counter() - w0}, mem)
        if compared_json(record) != compared_json(candidate):
            raise RuntimeError("internal: record differs from its compared candidate")
        _append_line(rd / LOG_NAME, canonical_json(record))
        prev_hash = tf.record_sha256(record)
        run.session["last_committed_round"] = t
        run.event("round_committed", round=t, pre_file_sha256=shas["pre"],
                  post_file_sha256=shas["post"])
        if ck.source_snapshot_sha256(PROJECT_ROOT) != ctx["code"]["snapshot_sha256"]:
            raise CodeChanged("source files changed during the run")
        state = res.next_state()
        if stop is not None and t >= stop and t < R:
            summary()
            run.end_session("stopped")
            return "stopped"
    summary()
    run.end_session("completed")
    return "completed"


# --- fresh run -------------------------------------------------------------------------------------------------
def _preflight(ctx):
    need = 1.5 * (2 * ctx["rounds"] + 1) * ctx["m0"]["size"]
    p = ctx["run_dir"]
    while not p.exists():
        p = p.parent
    free = shutil.disk_usage(p).free
    if free < need:
        raise RunRefused(f"insufficient disk space: {free} bytes free, {int(need)} needed "
                         "(preflight factor 1.5)")


def run_with(ctx, dataset, command="api"):
    """Fresh run from a validated context and dataset (the layer the unit tests drive)."""
    rd = ctx["run_dir"]
    if rd.exists():
        raise RunRefused(f"{rd} exists; use --resume (runs are never overwritten)")
    _preflight(ctx)
    rd.parent.mkdir(parents=True, exist_ok=True)
    try:
        rd.mkdir()
    except FileExistsError:
        raise RunRefused(f"{rd} was created by another process; use --resume") from None
    lock = _acquire_lock(ctx, "fresh", command)
    r = None
    try:
        try:
            cx.probe_links(rd)
        except cx.LinkUnsupported as exc:
            raise RunRefused(str(exc)) from None
        r = _Run(ctx, {"schema": SCHEMA, "kind": RUN_KIND, "run_id": ctx["run_id"],
                       "identity": ctx["identity"], "code_at_creation": ctx["code"],
                       "env": ctx["env_fp"], "device": ctx["device_fp"], "sessions": []})
        r.start_session("fresh", 0, command, lock.info)       # run.json before any file (C-1)
        status = _guarded(r, lambda: _fresh_body(ctx, r, dataset))
        return {"status": status, "run_dir": str(rd), "run_id": ctx["run_id"]}
    finally:
        _release_lock(lock, r)


def _fresh_body(ctx, run, dataset):
    rd = ctx["run_dir"]
    (rd / M0_DIR).mkdir()
    (rd / CKPT_DIR).mkdir()
    m0_sha = cx.create_exclusive(rd / M0_DIR / M0_NAME, ctx["m0"]["path"].read_bytes())
    if m0_sha != ctx["m0"]["file_sha256"]:
        raise RuntimeError("m0/m0.pt differs from the frozen source")
    prov_sha = cx.create_exclusive(rd / M0_DIR / PROV_NAME, provenance_bytes(ctx))
    with open(rd / LOG_NAME, "xb"):
        pass
    m0_state, _ = ck.load_checkpoint(rd / M0_DIR / M0_NAME)
    refs = _make_refs(ctx, m0_state)
    rec0 = make_record0(ctx, run.session["session"], m0_sha, prov_sha)
    _append_line(rd / LOG_NAME, canonical_json(rec0))
    run.session["last_committed_round"] = 0
    run.event("setup_committed", m0_file_sha256=m0_sha, provenance_sha256=prov_sha)
    state = OrderedDict((k, v.to(ctx["device"])) for k, v in m0_state.items())
    return _train(ctx, run, dataset, refs, state, 1, tf.record_sha256(rec0), {}, False)


def run(manifest, m0, rounds=None, device="cuda", config=DEFAULT_CONFIG, out_root="outputs/runs",
        allow_dirty=False, stop_after_round=None, command="api"):
    ctx = _prepare(manifest, m0, config, rounds, device, out_root,
                   {"allow_dirty": allow_dirty, "stop_after_round": stop_after_round})
    if ctx["run_dir"].exists():
        raise RunRefused(f"{ctx['run_dir']} exists; use --resume (runs are never overwritten)")
    return run_with(ctx, _load_data(ctx), command)


# --- resume ------------------------------------------------------------------------------------------------------
def resume_with(ctx, dataset_provider, command="api"):
    rd = ctx["run_dir"]
    if not (rd / RUN_JSON).is_file():
        raise RunRefused(f"{rd} has no {RUN_JSON}; nothing to resume")
    cleared = None
    if ctx["flags"]["clear_stale_lock"]:
        try:
            cleared = run_lock.clear_stale_lock(rd, ctx["run_id"], command)
        except run_lock.LockError as exc:
            raise RunRefused(str(exc)) from None
    lock = _acquire_lock(ctx, "resume", command)
    try:
        return _resume_under_lock(ctx, lock, cleared, command, dataset_provider)
    finally:
        _release_lock(lock, getattr(lock, "run_obj", None))


def _resume_under_lock(ctx, lock, cleared, command, dataset_provider):
    rd = ctx["run_dir"]
    try:
        data = json.loads((rd / RUN_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RunRefused(f"{RUN_JSON} unreadable: {exc}") from exc
    if not isinstance(data, dict) or data.get("identity") != ctx["identity"] \
            or data.get("run_id") != ctx["run_id"] or data.get("kind") != RUN_KIND:
        raise RunRefused("run identity differs from this invocation")
    created = data.get("code_at_creation") or {}
    for key in ("snapshot_sha256", "git_commit"):
        if created.get(key) != ctx["code"][key]:
            raise RunRefused(f"code {key} differs from the run's creation; resume refused")
    C = classify(ctx, rd)
    if C.outcome == "PROBLEMS":
        raise RunRefused("resume refused (PROBLEMS; no flag repairs this):\n  "
                         + "\n  ".join(C.problems))
    quarantine = ctx["flags"]["quarantine_invalid"] and ctx["identity"]["mode"] == "development"
    if C.outcome == "NEEDS_QUARANTINE" and not quarantine:
        raise RunRefused("invalid or incomplete files found; resume refused (evidence "
                         "preserved; development --quarantine-invalid may move them):\n  "
                         + "\n  ".join(C.invalid))
    run_obj = _Run(ctx, data)
    lock.run_obj = run_obj
    run_obj.start_session("resume", C.c + 1, command, lock.info)   # before any change
    k = run_obj.session["session"]
    if cleared is not None:
        run_obj.event("stale_lock_cleared", **cleared)

    def _archive():
        for X, D in C.link_leftovers:
            st = os.stat(D)
            cx.complete_link_leftover(X, D, before_unlink=lambda X=X, D=D, st=st: run_obj.event(
                "link_leftover_completed", tmp=_rel(rd, X), dest=_rel(rd, D),
                st_dev=st.st_dev, st_ino=st.st_ino, sha256=cx.file_sha256(D)))
        for S, A in C.move_leftovers:
            cx.complete_move_leftover(S, A, before_unlink=lambda S=S, A=A: run_obj.event(
                "archive_move_completed", src=_rel(rd, S), dest=_rel(rd, A),
                sha256=cx.file_sha256(A)))
        if C.invalid_paths and quarantine:
            qdir = rd / QUARANTINE_DIR / f"session{k}"
            qdir.parent.mkdir(exist_ok=True)
            os.mkdir(qdir)
            for p in C.invalid_paths:
                cx.move_no_clobber(p, qdir / p.name, before_unlink=lambda p=p: run_obj.event(
                    "quarantined", path=_rel(rd, p), to=_rel(rd, qdir / p.name)))
        if C.orphans:
            ddir = rd / DISCARDED_DIR / f"session{k}"
            ddir.parent.mkdir(exist_ok=True)
            os.mkdir(ddir)
            for p in C.orphans:
                cx.move_no_clobber(p, ddir / p.name, before_unlink=lambda p=p: run_obj.event(
                    "orphan_archived", path=_rel(rd, p), to=_rel(rd, ddir / p.name)))
        if C.partial is not None:
            (rd / DISCARDED_DIR).mkdir(exist_ok=True)
            original = rd / DISCARDED_DIR / f"session{k}_original_rounds.jsonl"
            raw = (rd / LOG_NAME).read_bytes()
            with open(original, "xb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            kept = "".join(line + "\n" for line in C.lines)
            tmp = rd / f"{LOG_NAME}.tmp-{os.getpid()}"
            tmp.write_text(kept, encoding="ascii", newline="\n")
            os.replace(tmp, rd / LOG_NAME)
            run_obj.event("log_archived", kept_through_round=C.c, partial_line=True,
                          original_copy=_rel(rd, original))
        after = classify(ctx, rd)
        if after.outcome not in ("INCOMPLETE", "CLEAN", "RECOVERED"):
            raise RuntimeError(f"folder not consistent after reconciliation: {after.outcome}: "
                               + "; ".join(after.problems + after.invalid))
        run_obj.event("archive_sources", committed_through=after.c,
                      evidence=after.report()["evidence_rounds"], history=after.history)
        return after

    after = _guarded(run_obj, _archive)
    if after.c == ctx["rounds"]:
        run_obj.end_session("completed")
        return {"status": "completed", "run_dir": str(rd), "run_id": ctx["run_id"]}

    def _load_and_train():
        m0_state, _ = ck.load_checkpoint(rd / M0_DIR / M0_NAME)
        if weights_sha256(m0_state) != ctx["m0"]["weights_sha256"]:
            raise RuntimeError("m0/m0.pt weights differ from the identity")
        if after.c == 0:
            state = m0_state
        else:
            state, _ = cx.load(rd / CKPT_DIR / cx.checkpoint_name("cfu_post", after.c),
                               ctx["expect"])
        state = OrderedDict((k, v.to(ctx["device"])) for k, v in state.items())
        refs = _make_refs(ctx, m0_state)
        return _train(ctx, run_obj, dataset_provider(), refs, state, after.c + 1,
                      tf.record_sha256(after.records[after.c]), after.evidence, True)

    status = _guarded(run_obj, _load_and_train)
    return {"status": status, "run_dir": str(rd), "run_id": ctx["run_id"]}


def resume(manifest, m0, rounds=None, device="cuda", config=DEFAULT_CONFIG,
           out_root="outputs/runs", allow_dirty=False, quarantine_invalid=False,
           stop_after_round=None, clear_stale_lock=False, command="api"):
    ctx = _prepare(manifest, m0, config, rounds, device, out_root,
                   {"allow_dirty": allow_dirty, "quarantine_invalid": quarantine_invalid,
                    "stop_after_round": stop_after_round, "clear_stale_lock": clear_stale_lock})
    return resume_with(ctx, lambda: _load_data(ctx), command)


# --- read-only verify and audit ---------------------------------------------------------------------------
def _require_unlocked(ctx, run_dir):
    info = run_lock.inspect(run_dir, ctx["run_id"])
    if info["verdict"] != run_lock.NONE:
        raise RunRefused(f"run in use or awaiting recovery: lock {info['verdict']} "
                         f"({'; '.join(info.get('reasons', []))})")
    return info["verdict"]


def verify_with(ctx, run_dir, from_round, dataset, check_data_files=True, _hook=None):
    """Recompute rounds K+1..T from committed state K and compare. Writes nothing."""
    rd = Path(run_dir)
    report = {"run_dir": str(rd), "run_id": ctx["run_id"], "from_round": from_round,
              "lock_before": _require_unlocked(ctx, rd), "interpretation": INTERPRETATION}
    before, unread0 = tree_sha256(rd)
    C = classify(ctx, rd)
    created = (C.data or {}).get("code_at_creation") or {}
    if any(created.get(k) != ctx["code"][k] for k in ("snapshot_sha256", "git_commit")):
        raise RunRefused("T1: the verifying code differs from the code that created the run")
    if C.outcome not in ("CLEAN", "RECOVERED"):
        raise RunRefused(f"verify needs a CLEAN or RECOVERED run; this run is {C.outcome}")
    R, K = ctx["rounds"], from_round
    if isinstance(K, bool) or not isinstance(K, int) or not 0 <= K < R:
        raise RunRefused(f"from_round must be an integer in 0..{R - 1}")
    m0_copy = rd / M0_DIR / M0_NAME
    source = PROJECT_ROOT / ctx["m0"]["source"] if not Path(ctx["m0"]["source"]).is_absolute() \
        else Path(ctx["m0"]["source"])
    trust = {"T1_code": "equal to the run's creation",
             "T2_environment": "checked for every checkpoint",
             "T4_manifest_sha256": ctx["manifest"]["manifest_sha256"],
             "T5_configs": [ctx["identity"]["cfu_config_sha256"],
                            ctx["identity"]["fedavg_config_sha256"]],
             "T6_verifier": "not checkable",
             "T7_m0_copy_equals_frozen_source":
                 cx.file_sha256(m0_copy) == ck.file_sha256(source) == ctx["m0"]["file_sha256"]}
    if not trust["T7_m0_copy_equals_frozen_source"]:
        raise RunRefused("T7: the M0 copy differs from the frozen source")
    if check_data_files:
        try:
            trust["T3_cifar_md5"] = verify_cifar_files()
        except (OSError, ValueError) as exc:
            raise RunRefused(f"T3: CIFAR-10 files failed the MD5 check: {exc}") from exc
    else:
        trust["T3_cifar_md5"] = "not checked (test dataset)"
    report["trust"] = trust
    m0_state, _ = ck.load_checkpoint(m0_copy)
    state = m0_state if K == 0 else cx.load(
        rd / CKPT_DIR / cx.checkpoint_name("cfu_post", K), ctx["expect"])[0]
    state = OrderedDict((k, v.to(ctx["device"])) for k, v in state.items())
    refs = _make_refs(ctx, m0_state)
    mismatch, parts = None, {}
    for t in range(K + 1, R + 1):
        res = cr.cfu_round(state, t, ctx["t_l"], refs, dataset, ctx["manifest"], ctx["cfg"],
                           ctx["fed_cfg"], device=torch.device(ctx["device"]),
                           expected_prev_sha256=weights_sha256(state))
        if _hook is not None:
            _hook(t)
        core = res.record
        cand = make_record(ctx, t, None, None, core, _files(t, core["pre_sha256"],
                                                            core["post_sha256"]), {}, None)
        logged = C.records[t]
        parts[str(t)] = {
            "pre": core["pre_sha256"] == logged["files"]["pre"]["weights_sha256"],
            "post": core["post_sha256"] == logged["files"]["post"]["weights_sha256"],
            "record": compared_json(cand) == compared_json(logged)}
        if not all(parts[str(t)].values()):
            mismatch = {"round": t, "parts": parts[str(t)]}
            break
        state = res.next_state()
    after, unread1 = tree_sha256(rd)
    lock_after = run_lock.inspect(rd, ctx["run_id"])["verdict"]
    unchanged = before == after and not unread0 and not unread1 and lock_after == run_lock.NONE
    report.update({"parts": parts, "mismatch": mismatch, "tree_unchanged": before == after,
                   "lock_after": lock_after, "rounds_not_recomputed": list(range(0, K + 1)),
                   "scope": ("full recomputation under T1-T7" if K == 0
                             else f"consistency from committed round {K}")})
    if not unchanged:
        report["result"] = "INVALID: run folder changed during verification"
    elif mismatch is not None:
        report["result"] = f"MISMATCH at round {mismatch['round']}"
    else:
        report["result"] = "PASS"
    report["valid"] = report["result"] == "PASS"
    return report


def audit_with(ctx, run_dir):
    """Read-only classification report (spec 7.2)."""
    rd = Path(run_dir)
    report = {"run_dir": str(rd), "run_id": ctx["run_id"],
              "lock_before": _require_unlocked(ctx, rd), "interpretation": INTERPRETATION}
    before, unread0 = tree_sha256(rd)
    C = classify(ctx, rd)
    created = (C.data or {}).get("code_at_creation") or {}
    if any(created.get(k) != ctx["code"][k] for k in ("snapshot_sha256", "git_commit")):
        C.warnings.append("current code differs from the code that created the run")
    after, unread1 = tree_sha256(rd)
    lock_after = run_lock.inspect(rd, ctx["run_id"])["verdict"]
    report.update(C.report())
    report.update({"tree_unchanged": before == after, "lock_after": lock_after})
    if before != after or unread0 or unread1 or lock_after != run_lock.NONE:
        report["result"] = "INVALID"
        report["exit_code"] = 4
    else:
        report["result"] = C.outcome
        report["exit_code"] = OUTCOME_EXIT[C.outcome]
    return report


def _context_from_run(run_dir, config_path=DEFAULT_CONFIG):
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RunRefused(f"run from the project root {PROJECT_ROOT}")
    rd = Path(run_dir)
    rd = (rd if rd.is_absolute() else PROJECT_ROOT / rd).resolve()
    if rd.parent.parent.name != "cfu":
        raise RunRefused("not a CFU run folder (<out_root>/cfu/<seed_set>/<run_id>)")
    run_root = check_out_root(rd.parents[2])
    pre = run_lock.inspect(rd, rd.name)            # before any file of the run is opened
    if pre["verdict"] != run_lock.NONE:
        raise RunRefused(f"run in use or awaiting recovery: lock {pre['verdict']} "
                         f"({'; '.join(pre.get('reasons', []))})")
    try:
        identity = json.loads((rd / RUN_JSON).read_text(encoding="utf-8"))["identity"]
        cfg, _ = ccfg.load_cfu_config(config_path)
        resolved, _, seed, _ = tf.classify_manifest_path(PROJECT_ROOT / identity["manifest_path"])
        ccfg.check_seed_allowed(cfg, seed)
        fed_cfg, _ = load_config(cfg["fedavg_config"])
        manifest = load_manifest(resolved)
        baseline = fb.load_baseline(fb.BASELINE_PATH)
    except (OSError, ValueError, KeyError, TypeError, AssertionError, tf.RunRefused,
            fb.BaselineError) as exc:
        raise RunRefused(f"cannot reconstruct the run context: {exc}") from exc
    code = ck.code_version(PROJECT_ROOT)
    configure_determinism()
    m0 = validate_m0(identity["m0"]["source"], manifest, frozen_artifacts(baseline),
                     identity["device_type"])
    flags = {"allow_dirty": True}                  # read-only: a dirty tree is allowed
    ctx = build_context(manifest, identity["manifest_path"], cfg, fed_cfg, identity["rounds"],
                        identity["device_type"], run_root, code, flags, m0)
    if ctx["run_dir"].resolve() != rd or ctx["identity"] != identity:
        raise RunRefused("the run folder does not match the identity reconstructed from it")
    return ctx, rd


def verify(run_dir, from_round, config=DEFAULT_CONFIG):
    ctx, rd = _context_from_run(run_dir, config)
    return verify_with(ctx, rd, from_round, _load_data(ctx), check_data_files=True)


def audit(run_dir, config=DEFAULT_CONFIG):
    ctx, rd = _context_from_run(run_dir, config)
    return audit_with(ctx, rd)


# --- CLI -----------------------------------------------------------------------------------------------------------
def _write_report(path, report, run_dir):
    p = Path(path).resolve()
    rd = Path(run_dir).resolve()
    if p == rd or rd in p.parents:
        raise RunRefused("--report must lie outside the run folder")
    with open(p, "x", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True, allow_nan=False, default=str)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="CFU development runner (F10.6)")
    parser.add_argument("--manifest")
    parser.add_argument("--m0")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--out-root", default="outputs/runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--quarantine-invalid", action="store_true")
    parser.add_argument("--stop-after-round", type=int, default=None)
    parser.add_argument("--clear-stale-lock", action="store_true")
    parser.add_argument("--verify", metavar="RUN_DIR")
    parser.add_argument("--from-round", type=int)
    parser.add_argument("--audit", metavar="RUN_DIR")
    parser.add_argument("--report", metavar="PATH")
    args = parser.parse_args(argv)
    command = " ".join([Path(sys.executable).name, "-m", "src.unlearn_cfu"]
                       + (argv if argv is not None else sys.argv[1:]))
    try:
        if args.verify or args.audit:
            if args.verify and args.audit:
                raise RunRefused("--verify and --audit are exclusive")
            target = args.verify or args.audit
            if args.verify:
                if args.from_round is None:
                    raise RunRefused("--verify needs --from-round")
                report = verify(args.verify, args.from_round, args.config)
                code = 4 if report["result"].startswith("INVALID") else \
                    (0 if report["valid"] else 1)
            else:
                report = audit(args.audit, args.config)
                code = report["exit_code"]
            if args.report:
                rd = Path(target)
                _write_report(args.report, report, rd if rd.is_absolute() else PROJECT_ROOT / rd)
            print(json.dumps(report, indent=1, sort_keys=True, default=str))
            return code
        if args.manifest is None or args.m0 is None or args.device is None:
            raise RunRefused("--manifest, --m0 and --device are required")
        if args.resume:
            out = resume(args.manifest, args.m0, args.rounds, args.device, args.config,
                         args.out_root, args.allow_dirty, args.quarantine_invalid,
                         args.stop_after_round, args.clear_stale_lock, command)
        else:
            if args.quarantine_invalid:
                raise RunRefused("--quarantine-invalid applies to --resume only")
            if args.clear_stale_lock:
                raise RunRefused("--clear-stale-lock applies to --resume only")
            out = run(args.manifest, args.m0, args.rounds, args.device, args.config,
                      args.out_root, args.allow_dirty, args.stop_after_round, command)
    except (RunRefused, PermissionError, FileExistsError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("INTERRUPTED", file=sys.stderr)
        return 130
    except Exception as exc:  # recorded in run.json by _guarded when a session had started
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    print(f"{out['status'].upper()}: {out['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
