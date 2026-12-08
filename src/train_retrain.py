"""Retrained-reference (M_RT) runner: checkpoints, round log, recovery (F11.2). Development only.

    python -m src.train_retrain --manifest PATH --rounds R --device {cpu,cuda}
                                [--config configs/retrain_dev.json] [--out-root outputs/runs]
                                [--resume] [--allow-dirty] [--quarantine-invalid]
                                [--stop-after-round K] [--clear-stale-lock]
    python -m src.train_retrain --verify RUN_DIR --from-round K [--report PATH]
    python -m src.train_retrain --audit RUN_DIR [--report PATH]

Approved F11.2 proposal, Revisions 1 and 2. Composes the accepted F11.1 PUBLIC functions
(src.retrain: config gate, retained participants and weights, theta_init, retrain_round,
retained_val_counts) with the accepted F5 checkpoint, F8.1 run-lock and F6 manifest-path
functions. No accepted file is modified; no F6 private function is used.

Run folder: <out_root>/retrain/<seed_set>/<run_id>/ with run.json, rounds.jsonl (one
canonical JSON record per round, hash-chained), checkpoints/round_XXXX.pt (round 0, every
fed_cfg.checkpoints.every rounds, round R), discarded/, quarantine/, stale_locks/, and
run.lock while a process holds the run. out_root must lie under PROJECT_ROOT/outputs, never
inside outputs/partitions or a frozen-baseline artifact root.

Record schema 1 (kind f11_retrain_round): schema, kind, run_id, round, session,
prev_record_sha256, core {t, weights_sha256, clients, retained_val} (exactly the entry
retrain_in_memory produces), update_norm, checkpoint_scheduled, timing, max_gpu_mem_mb.
deterministic_view drops exactly VOLATILE_TOP = session, prev_record_sha256 (the chain is
validated separately), timing, max_gpu_mem_mb.

Checkpoints: accepted save_checkpoint (atomic) with make_metadata(fed_cfg, manifest, t,
weights of the 9 retained clients, phase "fedavg") and extra = the eight M_RT identity
fields (EXTRA_KEYS). Every load and resume validates: F5 structure and compatibility, the M_RT
identity I1-I10 (role, exact extra keys, participants, excluded client, weights,
theta_init hash recomputed, retrain config hash, log record hash and weights hash), the log
chain, and run.json identity and code. On resume EVERY checkpoint is validated.

Recovery follows F6/F8/F8.1 (lock before any change; no silent fallback; later records and
a torn line archived byte-for-byte; recomputed rounds compared with the archive) plus B16
archive reconciliation: every discarded/session*_original_rounds.jsonl copy (a complete
byte copy of the log, as F6 writes it) is integrity-checked like the log, must agree with
the current log on every shared round (lineage), and all versions of a round must agree;
any failure refuses (development --quarantine-invalid may move a corrupt copy). Events
distinguish rounds verified against archived evidence (recompute_verified, with sources)
from rounds computed without any archived record (computed_without_archive).

--verify and --audit take no lock and write nothing into the run folder. They refuse
unless run_lock.inspect reports NONE, and bracket the work with a whole-tree hash and a
second inspection: a change makes the result INVALID. This is change detection, not an
atomic snapshot, and gives no absolute protection against concurrent modification.

Calibration and evaluation are refused (the retrain_dev_v1 gate; evaluation from the path).
D9 and D10 reserved and D11 proposed are recorded, never changed. Nothing here is evidence
of forgetting.
"""

import argparse
import hashlib
import json
import math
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

from src import checkpoint as ck
from src import retrain as rt
from src import run_lock
from src import train_fedavg as tf
from src.checkpoint import weights_sha256
from src.config import config_sha256, load_config, recipe_sha256, validate_config
from src.data import (CIFAR10Local, leaver_id, load_manifest, verify_cifar_files,
                      verify_manifest_dataset)
from src.env import configure_determinism
from src.partition import canonical_json, manifest_hash, validate_partition

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = PROJECT_ROOT / "spec" / "f10_frozen_baseline.json"
SCHEMA = 1
KIND = "f11_retrain_round"
RUN_KIND = "f11_retrain_run"
LOG_NAME, RUN_JSON, CKPT_DIR = "rounds.jsonl", "run.json", "checkpoints"
DISCARDED_DIR, QUARANTINE_DIR = "discarded", "quarantine"
ARCHIVE_RE = re.compile(r"^session(\d+)_original_rounds\.jsonl$")
VOLATILE_TOP = ("session", "prev_record_sha256", "timing", "max_gpu_mem_mb")
ROLE = "retrained_reference"
F11_SCHEMA = 1
EXTRA_KEYS = ("f11_schema", "role", "participants", "excluded_client", "excluded_num_train",
              "theta_init_sha256", "log_record_sha256", "retrain_config_sha256")
DEFAULT_CONFIG = "configs/retrain_dev.json"


class RunRefused(Exception):
    """Refused before any change to scientific artifacts (exit code 2)."""


class DeterminismError(RuntimeError):
    """A recomputed round differs from its archived record."""


class CodeChanged(RuntimeError):
    """The source snapshot changed while the run was executing."""


# --- small utilities ------------------------------------------------------------------------
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path, obj):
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


def deterministic_view(record):
    return {k: v for k, v in record.items() if k not in VOLATILE_TOP}


def deterministic_json(record):
    return canonical_json(deterministic_view(record))


def tree_sha256(run_dir):
    """(digest, unreadable) over sorted relative paths, sizes and SHA-256 of every file."""
    run_dir = Path(run_dir)
    h = hashlib.sha256()
    unreadable = []
    for p in sorted((q for q in run_dir.rglob("*") if q.is_file()),
                    key=lambda q: q.relative_to(run_dir).as_posix()):
        rel = p.relative_to(run_dir).as_posix()
        try:
            digest = ck.file_sha256(p)
            size = p.stat().st_size
        except OSError:
            unreadable.append(rel)
            digest, size = "unreadable", -1
        h.update(f"{rel}\0{size}\0{digest}\n".encode("utf-8"))
    return h.hexdigest(), unreadable


def _scheduled(t, rounds, every):
    return t == 0 or t % every == 0 or t == rounds


# --- log reading (mirrors F6 behaviour, plus `kind`) -----------------------------------------
def parse_log_text(text, run_id=None):
    """(records, raw_lines, partial_fragment) after canonical-form and chain checks."""
    if text == "":
        parts, partial = [], None
    elif text.endswith("\n"):
        parts, partial = text[:-1].split("\n"), None
    else:                                    # last line cut off mid-write: kept as evidence
        parts = text.split("\n")
        partial = parts.pop()
    records, prev = [], None
    for i, line in enumerate(parts):
        try:
            rec = json.loads(line)
        except ValueError as exc:
            raise RunRefused(f"log line {i} is not valid JSON") from exc
        if not isinstance(rec, dict) or canonical_json(rec) != line:
            raise RunRefused(f"log line {i} is not in canonical form (modified?)")
        if rec.get("schema") != SCHEMA or rec.get("round") != i:
            raise RunRefused(f"log line {i}: unexpected schema or round (missing/reordered)")
        if rec.get("kind") != KIND:
            raise RunRefused(f"log line {i}: kind {rec.get('kind')!r} is not {KIND!r}")
        if run_id is not None and rec.get("run_id") != run_id:
            raise RunRefused(f"log line {i}: record belongs to another run "
                             f"({rec.get('run_id')!r})")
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


def check_schedule(ckpt_dir, rounds, every):
    """Every round_XXXX.pt must be <= R and on the schedule {0, every, R} (as F6)."""
    bad = []
    for p in sorted(Path(ckpt_dir).iterdir()) if Path(ckpt_dir).is_dir() else []:
        match = ck.NAME_RE.match(p.name)
        if match is None:
            continue
        t = int(match.group(1))
        if t > rounds:
            bad.append(f"{p.name}: round {t} exceeds R={rounds}")
        elif not _scheduled(t, rounds, every):
            bad.append(f"{p.name}: round {t} is not on the checkpoint schedule "
                       f"(0, every {every}, {rounds})")
    if bad:
        raise RunRefused("checkpoints outside the approved schedule (evidence preserved):\n  "
                         + "\n  ".join(bad))


# --- context: gate, identity, paths ------------------------------------------------------------
def check_out_root(out_root):
    """Resolved out_root under PROJECT_ROOT/outputs; never partitions or a frozen root."""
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


def _check_manifest(manifest):
    try:
        validate_partition(manifest)
    except AssertionError as exc:
        raise RunRefused(f"manifest does not validate: {exc}") from exc
    if manifest_hash(manifest) != manifest.get("manifest_sha256"):
        raise RunRefused("manifest hash does not match its canonical hash")


def build_context(manifest, manifest_path, rt_cfg, fed_cfg, rounds, device, run_root, code,
                  flags):
    """Validated context of one run (no file is read or written here except via git)."""
    try:
        seed_set = rt.check_retrain_seed(rt_cfg, manifest["seed"])   # development only
        validate_config(fed_cfg)
    except (rt.RetrainError, ValueError) as exc:                    # PermissionError passes
        raise RunRefused(str(exc)) from exc
    fed_recipe = recipe_sha256(fed_cfg)
    if fed_recipe != rt.FEDAVG_RECIPE_SHA256 or fed_recipe != rt_cfg["fedavg_recipe_sha256"]:
        raise RunRefused("FedAvg config is not the frozen recipe (D11, as recorded)")
    limit = min(rt_cfg["max_rounds"], fed_cfg["rounds"]["pilot_rounds"])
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
    _check_manifest(manifest)
    try:
        participants = rt.retained_participants(manifest)
        weights = OrderedDict(rt.retrain_weights(manifest))
    except rt.RetrainError as exc:
        raise RunRefused(str(exc)) from exc
    leaver = str(leaver_id(manifest))
    seed = int(manifest["seed"])
    theta_sha = weights_sha256(rt.theta_init(seed))
    rt_sha = rt.retrain_config_sha256(rt_cfg)
    fed_sha = config_sha256(fed_cfg)
    every = fed_cfg["checkpoints"]["every"]
    identity = {
        "mode": seed_set, "seed_set": seed_set, "seed": seed,
        "alpha": float(manifest["alpha"]), "alpha_code": int(manifest["alpha_code"]),
        "manifest_path": str(manifest_path), "manifest_sha256": manifest["manifest_sha256"],
        "retrain_config_name": rt_cfg["config_name"], "retrain_config_sha256": rt_sha,
        "fedavg_config_name": fed_cfg["config_name"], "fedavg_config_sha256": fed_sha,
        "fedavg_recipe_sha256": fed_recipe,
        "participants": list(participants), "weights": dict(weights),
        "excluded_client": leaver,
        "excluded_num_train": int(manifest["clients"][leaver]["num_train"]),
        "theta_init_sha256": theta_sha, "rounds": rounds, "checkpoint_every": every,
        "device_type": device, "data_path": "loader",
        "decision_status": dict(rt_cfg["decision_status"]),
    }
    identity = json.loads(canonical_json(identity))
    run_id = (f"a{identity['alpha_code']}_s{seed}__{rt_cfg['config_name']}__c{rt_sha[:12]}"
              f"__f{fed_sha[:12]}__RT-x{leaver}__R{rounds}__{device}")
    run_dir = Path(run_root) / "retrain" / seed_set / run_id
    return {"rt_cfg": rt_cfg, "fed_cfg": fed_cfg, "manifest": manifest, "seed": seed,
            "participants": list(participants), "weights": weights, "leaver": leaver,
            "theta_sha": theta_sha, "rt_sha": rt_sha, "identity": identity, "code": dict(code),
            "run_id": run_id, "run_dir": run_dir, "rounds": rounds, "device": device,
            "every": every,
            "flags": {"allow_dirty": bool(flags.get("allow_dirty")),
                      "quarantine_invalid": bool(flags.get("quarantine_invalid")),
                      "stop_after_round": stop,
                      "clear_stale_lock": bool(flags.get("clear_stale_lock"))}}


def _prepare(manifest_path, config_path, rounds, device, out_root, allow_dirty,
             quarantine_invalid, stop_after_round, clear_stale_lock):
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RunRefused(f"run from the project root {PROJECT_ROOT}")
    try:
        rt_cfg, _ = rt.load_retrain_config(config_path)
    except (rt.RetrainError, OSError, ValueError) as exc:
        raise RunRefused(f"retrain config rejected: {exc}") from exc
    try:
        resolved, seed_set, seed, alpha = tf.classify_manifest_path(manifest_path)
    except tf.RunRefused as exc:
        raise RunRefused(str(exc)) from exc
    try:
        rt.check_retrain_seed(rt_cfg, seed)            # before the manifest is opened
    except (rt.RetrainError, ValueError) as exc:       # PermissionError passes (exit 2)
        raise RunRefused(str(exc)) from exc
    run_root = check_out_root(out_root)
    try:
        fed_cfg, _ = load_config(rt_cfg["fedavg_config"])
        manifest = load_manifest(resolved)
    except (OSError, ValueError, AssertionError, KeyError) as exc:
        raise RunRefused(f"FedAvg config or manifest rejected: {exc}") from exc
    if manifest["seed"] != seed or float(manifest["alpha"]) != alpha:
        raise RunRefused("manifest seed/alpha differ from its file name")
    code = ck.code_version(PROJECT_ROOT)
    configure_determinism()
    if not torch.are_deterministic_algorithms_enabled():
        raise RunRefused("deterministic algorithms could not be enabled")
    flags = {"allow_dirty": allow_dirty, "quarantine_invalid": quarantine_invalid,
             "stop_after_round": stop_after_round, "clear_stale_lock": clear_stale_lock}
    return build_context(manifest, resolved.relative_to(PROJECT_ROOT).as_posix(), rt_cfg,
                         fed_cfg, rounds, device, run_root, code, flags)


def _load_data(ctx):
    train = CIFAR10Local(train=True)
    try:
        verify_manifest_dataset(ctx["manifest"], train)
    except ValueError as exc:
        raise RunRefused(f"dataset does not match the manifest: {exc}") from exc
    return train


# --- run.json bookkeeping ---------------------------------------------------------------------------
class _Run:
    def __init__(self, ctx, run_json):
        self.ctx, self.path, self.data = ctx, ctx["run_dir"] / RUN_JSON, run_json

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
            "last_logged_round": None, "last_checkpoint_round": None,
            "flags": self.ctx["flags"], "code": self.ctx["code"], "command": command,
            "lock": lock, "events": []})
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


# --- one round, its record and checkpoint ---------------------------------------------------------
def _compute_round(ctx, state, t, dataset):
    """(new state, core, update_norm, timing) for round t (t = 0 gives theta_init)."""
    dev, m, fed = ctx["device"], ctx["manifest"], ctx["fed_cfg"]
    parts = ctx["participants"]
    if t == 0:
        new = OrderedDict((k, v.to(dev)) for k, v in rt.theta_init(ctx["seed"]).items())
        e0 = time.perf_counter()
        val = rt.retained_val_counts(new, parts, dataset, m, fed, dev)
        timing = {"local_s": 0.0, "aggregate_s": 0.0, "eval_s": time.perf_counter() - e0,
                  "clients": {}}
        core = {"t": 0, "weights_sha256": weights_sha256(new), "clients": {}, "retained_val": val}
        return new, json.loads(canonical_json(core)), None, timing
    new, stats, timing = rt.retrain_round(state, t, parts, ctx["weights"], dataset, m, fed, dev)
    e0 = time.perf_counter()
    val = rt.retained_val_counts(new, parts, dataset, m, fed, dev)
    timing["eval_s"] = time.perf_counter() - e0
    norm = math.sqrt(sum(float(((new[k].double() - state[k].double()) ** 2).sum()) for k in new))
    core = {"t": t, "weights_sha256": weights_sha256(new), "clients": stats, "retained_val": val}
    return new, json.loads(canonical_json(core)), norm, timing


def make_record(ctx, t, session, prev_hash, core, update_norm, timing, mem):
    rec = {"schema": SCHEMA, "kind": KIND, "run_id": ctx["run_id"], "round": t,
           "session": session, "prev_record_sha256": prev_hash, "core": core,
           "update_norm": update_norm,
           "checkpoint_scheduled": _scheduled(t, ctx["rounds"], ctx["every"]),
           "timing": timing, "max_gpu_mem_mb": mem}
    return json.loads(canonical_json(rec))


def checkpoint_extra(ctx, log_hash):
    return {"f11_schema": F11_SCHEMA, "role": ROLE, "participants": list(ctx["participants"]),
            "excluded_client": ctx["leaver"],
            "excluded_num_train": ctx["identity"]["excluded_num_train"],
            "theta_init_sha256": ctx["theta_sha"], "log_record_sha256": log_hash,
            "retrain_config_sha256": ctx["rt_sha"]}


def check_mrt_identity(meta, ctx, records, t):
    """R-8 I1-I10 for the checkpoint of round t; raises RunRefused."""
    name = f"round_{t:04d}.pt"
    if meta.get("phase") != "fedavg":
        raise RunRefused(f"{name}: phase {meta.get('phase')!r} is not 'fedavg'")
    extra = meta.get("extra")
    if not isinstance(extra, dict) or sorted(extra) != sorted(EXTRA_KEYS):
        raise RunRefused(f"{name}: extra fields {sorted(extra) if isinstance(extra, dict) else extra!r}"
                         f" are not exactly {sorted(EXTRA_KEYS)} (not an M_RT checkpoint)")
    fs = extra["f11_schema"]
    if isinstance(fs, bool) or fs != F11_SCHEMA or extra["role"] != ROLE:
        raise RunRefused(f"{name}: f11_schema/role is not an M_RT checkpoint")
    clients = meta.get("identity", {}).get("clients")
    if extra["excluded_client"] != ctx["leaver"] or ctx["leaver"] in (clients or []):
        raise RunRefused(f"{name}: excluded client differs from the manifest leaver")
    if extra["participants"] != ctx["participants"] or clients != ctx["participants"]:
        raise RunRefused(f"{name}: participants differ from the retained clients")
    if meta["identity"].get("weights") != dict(ctx["weights"]):
        raise RunRefused(f"{name}: weights differ from the retained clients' num_train")
    if extra["excluded_num_train"] != ctx["identity"]["excluded_num_train"]:
        raise RunRefused(f"{name}: excluded_num_train differs from the manifest")
    if extra["theta_init_sha256"] != ctx["theta_sha"]:
        raise RunRefused(f"{name}: theta_init hash differs from the recomputed initial state")
    if extra["retrain_config_sha256"] != ctx["rt_sha"]:
        raise RunRefused(f"{name}: retrain config hash differs from this configuration")
    if len(records) <= t:
        raise RunRefused(f"log has no record for checkpoint round {t}")
    if tf.record_sha256(records[t]) != extra["log_record_sha256"]:
        raise RunRefused(f"round {t}: log record hash != checkpoint's log_record_sha256")
    core = records[t].get("core")
    if not isinstance(core, dict) or core.get("weights_sha256") != meta["weights_sha256"]:
        raise RunRefused(f"round {t}: log weights hash != checkpoint weights hash")
    if t == 0 and meta["weights_sha256"] != ctx["theta_sha"]:
        raise RunRefused("round-0 checkpoint is not theta_init")


def validate_all_checkpoints(ckpt_dir, expect, ctx, records):
    """Layers 1-3 on every checkpoint file; returns {round: meta}."""
    metas = {}
    for p in sorted(Path(ckpt_dir).iterdir()) if Path(ckpt_dir).is_dir() else []:
        match = ck.NAME_RE.match(p.name)
        if not p.is_file() or match is None:
            continue
        t = int(match.group(1))
        try:
            _, meta = ck.load_checkpoint(p, expect)
        except ck.CheckpointError as exc:
            raise RunRefused(f"{p.name}: {exc} (evidence preserved)") from exc
        check_mrt_identity(meta, ctx, records, t)
        metas[t] = meta
    if 0 not in metas:
        raise RunRefused("round-0 checkpoint missing; resume refused")
    return metas


def resolve_latest(ckpt_dir, expect, mode, quarantine_invalid, run_dir):
    """Latest valid checkpoint; refuses on any skipped file unless dev quarantine (as F6)."""
    res = ck.find_latest_valid(ckpt_dir, expect)
    moved = []
    if res["skipped"]:
        if not (quarantine_invalid and mode == "development"):
            raise RunRefused("invalid or incomplete checkpoint files found; resume refused "
                             "(evidence preserved):\n  " + "\n  ".join(
                                 f"{Path(s['path']).name}: {s['reason']}" for s in res["skipped"]))
        qdir = Path(run_dir) / QUARANTINE_DIR
        qdir.mkdir(exist_ok=True)
        for s in res["skipped"]:
            src_path = Path(s["path"])
            dest = qdir / src_path.name
            if dest.exists():
                raise RunRefused(f"quarantine already holds {dest.name}; refused")
            shutil.move(str(src_path), str(dest))
            moved.append({"path": src_path.name, "to": dest.relative_to(run_dir).as_posix(),
                          "reason": s["reason"]})
        res = ck.find_latest_valid(ckpt_dir, expect)
        if res["skipped"]:
            raise RunRefused("checkpoint folder still invalid after quarantine")
    if res["latest"] is None:
        raise RunRefused("no valid checkpoint; resume refused (no silent restart)")
    return res["latest"], moved


def _commit_round(ctx, run, t, state, record, archive, resumed):
    """Compare with archived evidence, append the log line, then checkpoint (as F6)."""
    if t in archive:
        if deterministic_json(record) != archive[t]["view"]:
            raise DeterminismError(f"round {t}: recomputed record differs from the archived "
                                   f"record(s) in {archive[t]['sources']}")
        run.event("recompute_verified", round=t, sources=list(archive[t]["sources"]))
    elif resumed:
        run.event("computed_without_archive", round=t)
    _append_line(ctx["run_dir"] / LOG_NAME, canonical_json(record))
    run.session["last_logged_round"] = t
    h = tf.record_sha256(record)
    if record["checkpoint_scheduled"]:
        if ck.source_snapshot_sha256(PROJECT_ROOT) != ctx["code"]["snapshot_sha256"]:
            raise CodeChanged("source files changed during the run")
        meta = ck.make_metadata(ctx["fed_cfg"], ctx["manifest"], t, dict(ctx["weights"]),
                                ctx["device"], phase="fedavg", code=ctx["code"],
                                extra=checkpoint_extra(ctx, h))
        start = time.perf_counter()
        file_hash = ck.save_checkpoint(ck.checkpoint_path(ctx["run_dir"] / CKPT_DIR, t),
                                       state, meta)
        run.session["last_checkpoint_round"] = t
        run.event("checkpoint_written", round=t, seconds=time.perf_counter() - start,
                  file_sha256=file_hash)
    else:
        run.save()
    return h


def _train(ctx, run, dataset, state, start_round, prev_hash, archive, resumed):
    stop = ctx["flags"]["stop_after_round"]
    cuda = torch.device(ctx["device"]).type == "cuda"
    verified, without = [], []

    def summary():
        if resumed:
            pending = sorted(t for t in archive if t not in verified)
            run.event("verification_summary", verified_rounds=verified,
                      computed_without_archive=without, archived_rounds_not_reached=pending)

    if stop is not None and start_round > stop:
        summary()
        run.end_session("stopped")
        return "stopped"
    for t in range(start_round, ctx["rounds"] + 1):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        new, core, norm, timing = _compute_round(ctx, state, t, dataset)
        mem = (torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else None
        timing["round_s"] = time.perf_counter() - t0
        record = make_record(ctx, t, run.session["session"], prev_hash, core, norm, timing, mem)
        prev_hash = _commit_round(ctx, run, t, new, record, archive, resumed)
        if resumed:
            (verified if t in archive else without).append(t)
        state = new
        if ck.source_snapshot_sha256(PROJECT_ROOT) != ctx["code"]["snapshot_sha256"]:
            raise CodeChanged("source files changed during the run")
        if stop is not None and t >= stop and t < ctx["rounds"]:
            summary()
            run.end_session("stopped")
            return "stopped"
    summary()
    run.end_session("completed")
    return "completed"


# --- B16 archive reconciliation ----------------------------------------------------------------------
def _archive_files(run_dir):
    disc = Path(run_dir) / DISCARDED_DIR
    files = []
    if disc.is_dir():
        for p in disc.iterdir():
            m = ARCHIVE_RE.match(p.name)
            if p.is_file() and m:
                files.append((int(m.group(1)), p))
    return [p for _, p in sorted(files)]


def reconcile_archives(ctx, run_dir, records, r, quarantine_invalid):
    quarantine_invalid = quarantine_invalid and ctx["identity"]["mode"] == "development"
    return _reconcile(ctx, run_dir, records, r, quarantine_invalid)


def _reconcile(ctx, run_dir, records, r, quarantine_invalid):
    """Comparison set {t: {view, sources}} for t > r from the log tail and every valid copy.

    A copy is a complete byte copy of the log (F6 format: starts at round 0, hash-chained,
    possibly a torn final fragment). It must pass the same integrity checks as the log and
    agree with the current log on every shared round (lineage); all versions of a round must
    agree. Any failure refuses; in development, --quarantine-invalid moves a copy that fails
    integrity (never one that conflicts).
    """
    versions, report, moved = {}, [], []
    for t in range(r + 1, len(records)):
        versions.setdefault(t, []).append((deterministic_json(records[t]), "log"))
    for p in _archive_files(run_dir):
        rel = p.relative_to(run_dir).as_posix()
        try:
            copy_records, _, partial = read_log(p, ctx["run_id"])
            if len(copy_records) - 1 > ctx["rounds"]:
                raise RunRefused("archived copy holds rounds beyond R")
        except RunRefused as exc:
            if not quarantine_invalid:
                raise RunRefused(f"archived copy {rel} failed integrity checks ({exc}); "
                                 "resume refused (evidence preserved)") from exc
            qdir = Path(run_dir) / QUARANTINE_DIR
            qdir.mkdir(exist_ok=True)
            dest = qdir / p.name
            if dest.exists():
                raise RunRefused(f"quarantine already holds {dest.name}; refused") from exc
            shutil.move(str(p), str(dest))
            moved.append({"path": rel, "to": dest.relative_to(run_dir).as_posix(),
                          "reason": str(exc)})
            report.append({"file": rel, "status": "quarantined", "reason": str(exc)})
            continue
        for t in range(min(len(records), len(copy_records))):
            if deterministic_json(records[t]) != deterministic_json(copy_records[t]):
                raise RunRefused(f"archive conflict: {rel} disagrees with the current log at "
                                 f"round {t}; resume refused (evidence preserved)")
        for t in range(r + 1, len(copy_records)):
            versions.setdefault(t, []).append((deterministic_json(copy_records[t]), rel))
        report.append({"file": rel, "status": "admitted", "records": len(copy_records),
                       "partial_line": partial is not None})
    archive = {}
    for t in sorted(versions):
        views = {v for v, _ in versions[t]}
        if len(views) != 1:
            raise RunRefused(f"archive conflict at round {t}: sources "
                             f"{[s for _, s in versions[t]]} disagree; resume refused")
        archive[t] = {"view": versions[t][0][0], "sources": [s for _, s in versions[t]]}
    return archive, report, moved


# --- fresh run -------------------------------------------------------------------------------------------
def run_with(ctx, dataset, command="api"):
    """Fresh run from a validated context and a dataset (the layer the unit tests drive)."""
    run_dir = ctx["run_dir"]
    if run_dir.exists():
        raise RunRefused(f"{run_dir} exists; use --resume (runs are never overwritten)")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise RunRefused(f"{run_dir} was created by another process; use --resume") from None
    lock = _acquire_lock(ctx, "fresh", command)
    r = None
    try:
        (run_dir / CKPT_DIR).mkdir()
        (run_dir / LOG_NAME).touch()
        r = _Run(ctx, {"schema": SCHEMA, "kind": RUN_KIND, "run_id": ctx["run_id"],
                       "identity": ctx["identity"], "code_at_creation": ctx["code"],
                       "env": ck.env_fingerprint(), "device": ck.device_fingerprint(ctx["device"]),
                       "sessions": []})
        r.start_session("fresh", 0, command, lock.info)
        status = _guarded(r, lambda: _train(ctx, r, dataset, None, 0, None, {}, False))
        return {"status": status, "run_dir": str(run_dir), "run_id": ctx["run_id"]}
    finally:
        _release_lock(lock, r)


def run(manifest, rounds, device, config=DEFAULT_CONFIG, out_root="outputs/runs",
        allow_dirty=False, stop_after_round=None, command="api"):
    ctx = _prepare(manifest, config, rounds, device, out_root, allow_dirty, False,
                   stop_after_round, False)
    if ctx["run_dir"].exists():
        raise RunRefused(f"{ctx['run_dir']} exists; use --resume (runs are never overwritten)")
    return run_with(ctx, _load_data(ctx), command)


# --- resume -------------------------------------------------------------------------------------------------
def resume_with(ctx, dataset_provider, command="api"):
    """Resume from a validated context; `dataset_provider()` is called inside the guard."""
    run_dir = ctx["run_dir"]
    if not (run_dir / RUN_JSON).is_file():
        raise RunRefused(f"{run_dir} has no {RUN_JSON}; nothing to resume")
    cleared = None
    if ctx["flags"]["clear_stale_lock"]:
        try:
            cleared = run_lock.clear_stale_lock(run_dir, ctx["run_id"], command)
        except run_lock.LockError as exc:
            raise RunRefused(str(exc)) from None
    lock = _acquire_lock(ctx, "resume", command)
    try:
        return _resume_under_lock(ctx, lock, cleared, command, dataset_provider)
    finally:
        _release_lock(lock, getattr(lock, "run_obj", None))


def _resume_under_lock(ctx, lock, cleared, command, dataset_provider):
    run_dir, device = ctx["run_dir"], ctx["device"]
    quarantine_invalid = ctx["flags"]["quarantine_invalid"]
    try:
        data = json.loads((run_dir / RUN_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RunRefused(f"{RUN_JSON} unreadable: {exc}") from exc
    if not isinstance(data, dict) or data.get("run_id") != ctx["run_id"] \
            or data.get("identity") != ctx["identity"] or data.get("kind") != RUN_KIND:
        raise RunRefused("run identity differs from this invocation")
    created = data.get("code_at_creation") or {}
    for key in ("snapshot_sha256", "git_commit"):
        if created.get(key) != ctx["code"][key]:
            raise RunRefused(f"code {key} differs from the run's creation; resume refused")

    ckpt_dir = run_dir / CKPT_DIR
    check_schedule(ckpt_dir, ctx["rounds"], ctx["every"])
    expect = ck.resume_expectation(ctx["fed_cfg"], ctx["manifest"], dict(ctx["weights"]),
                                   device, code=ctx["code"])
    records, lines, partial = read_log(run_dir / LOG_NAME, ctx["run_id"])
    mode = ctx["identity"]["mode"]
    latest, moved = resolve_latest(ckpt_dir, expect, mode, quarantine_invalid, run_dir)
    r = latest["round"]
    if r > ctx["rounds"] or not _scheduled(r, ctx["rounds"], ctx["every"]):
        raise RunRefused(f"latest checkpoint round {r} is outside the approved schedule")
    validate_all_checkpoints(ckpt_dir, expect, ctx, records)            # Q4: every checkpoint
    archive, arch_report, arch_moved = reconcile_archives(ctx, run_dir, records, r,
                                                          quarantine_invalid)

    needs_archive = len(records) > r + 1 or partial is not None
    k = len(data.get("sessions") or []) + 1
    original = run_dir / DISCARDED_DIR / f"session{k}_original_rounds.jsonl"
    if needs_archive and original.exists():
        raise RunRefused(f"{original.name} exists; evidence is never overwritten")

    run_obj = _Run(ctx, data)
    lock.run_obj = run_obj
    run_obj.start_session("resume", r + 1, command, lock.info)
    if run_obj.session["session"] != k:
        raise RuntimeError("session numbering inconsistent")
    if cleared is not None:
        run_obj.event("stale_lock_cleared", **cleared)
    for m in moved + arch_moved:
        run_obj.event("quarantined", **m)
    run_obj.event("archive_sources", latest_checkpoint_round=r, copies=arch_report,
                  archived_rounds=sorted(archive))
    if needs_archive:
        (run_dir / DISCARDED_DIR).mkdir(exist_ok=True)
        shutil.copyfile(run_dir / LOG_NAME, original)                  # byte-for-byte evidence
        kept = "".join(line + "\n" for line in lines[: r + 1])
        tmp = run_dir / f"{LOG_NAME}.tmp-{os.getpid()}"
        tmp.write_text(kept, encoding="ascii", newline="\n")
        os.replace(tmp, run_dir / LOG_NAME)
        run_obj.event("log_archived", kept_through_round=r,
                      archived_rounds=list(range(r + 1, len(records))),
                      partial_line=partial is not None,
                      original_copy=original.relative_to(run_dir).as_posix())

    if r == ctx["rounds"]:
        run_obj.end_session("completed")
        return {"status": "completed", "run_dir": str(run_dir), "run_id": ctx["run_id"]}
    prev_hash = tf.record_sha256(records[r])

    def _load_and_train():
        state, _ = ck.load_checkpoint(latest["path"], expect)
        state = OrderedDict((k, v.to(device)) for k, v in state.items())
        return _train(ctx, run_obj, dataset_provider(), state, r + 1, prev_hash, archive, True)

    status = _guarded(run_obj, _load_and_train)
    return {"status": status, "run_dir": str(run_dir), "run_id": ctx["run_id"]}


def resume(manifest, rounds, device, config=DEFAULT_CONFIG, out_root="outputs/runs",
           allow_dirty=False, quarantine_invalid=False, stop_after_round=None,
           clear_stale_lock=False, command="api"):
    ctx = _prepare(manifest, config, rounds, device, out_root, allow_dirty, quarantine_invalid,
                   stop_after_round, clear_stale_lock)
    return resume_with(ctx, lambda: _load_data(ctx), command)


# --- read-only verification and audit ------------------------------------------------------------------
def _require_unlocked(ctx, run_dir):
    info = run_lock.inspect(run_dir, ctx["run_id"])
    if info["verdict"] != run_lock.NONE:
        raise RunRefused(f"run in use or awaiting recovery: lock {info['verdict']} "
                         f"({'; '.join(info.get('reasons', []))})")
    return info["verdict"]


def _read_run_json(ctx, run_dir):
    try:
        data = json.loads((Path(run_dir) / RUN_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RunRefused(f"{RUN_JSON} unreadable: {exc}") from exc
    if not isinstance(data, dict) or data.get("run_id") != ctx["run_id"] \
            or data.get("identity") != ctx["identity"] or data.get("kind") != RUN_KIND:
        raise RunRefused("run identity differs from the reconstructed context")
    return data


def verify_with(ctx, run_dir, from_round, dataset, check_data_files=True, _hook=None):
    """Recompute rounds K+1..R from checkpoint K and compare. Writes nothing; takes no lock."""
    run_dir = Path(run_dir)
    report = {"run_dir": str(run_dir), "run_id": ctx["run_id"], "from_round": from_round,
              "lock_before": _require_unlocked(ctx, run_dir)}
    before, unread0 = tree_sha256(run_dir)
    data = _read_run_json(ctx, run_dir)
    created = data.get("code_at_creation") or {}
    if any(created.get(k) != ctx["code"][k] for k in ("snapshot_sha256", "git_commit")):
        raise RunRefused("T1: the verifying code differs from the code that created the run")
    if not data.get("sessions") or data["sessions"][-1].get("status") != "completed":
        raise RunRefused("the run is not completed; use --audit or resume first")
    R, every = ctx["rounds"], ctx["every"]
    K = from_round
    if isinstance(K, bool) or not isinstance(K, int) or not 0 <= K < R \
            or not _scheduled(K, R, every):
        raise RunRefused(f"from_round must be a scheduled checkpoint round < {R}")
    ckpt_dir = run_dir / CKPT_DIR
    check_schedule(ckpt_dir, R, every)
    expect = ck.resume_expectation(ctx["fed_cfg"], ctx["manifest"], dict(ctx["weights"]),
                                   ctx["device"], code=ctx["code"])
    records, _, partial = read_log(run_dir / LOG_NAME, ctx["run_id"])
    if partial is not None or len(records) != R + 1:
        raise RunRefused("the log does not hold exactly rounds 0..R")
    metas = validate_all_checkpoints(ckpt_dir, expect, ctx, records)
    if R not in metas or K not in metas:
        raise RunRefused(f"checkpoint {K} or {R} is missing")
    trust = {"T1_code": "equal to the run's creation", "T2_environment": "checked per checkpoint",
             "T4_manifest_sha256": ctx["manifest"]["manifest_sha256"],
             "T5_configs": [ctx["rt_sha"], ctx["identity"]["fedavg_config_sha256"]],
             "T6_verifier": "not checkable"}
    if check_data_files:
        try:
            trust["T3_cifar_md5"] = verify_cifar_files()
        except (OSError, ValueError) as exc:
            raise RunRefused(f"T3: CIFAR-10 files failed the MD5 check: {exc}") from exc
    else:
        trust["T3_cifar_md5"] = "not checked (test dataset)"
    report["trust"] = trust
    state, _ = ck.load_checkpoint(ckpt_dir / f"round_{K:04d}.pt", expect)
    state = OrderedDict((k, v.to(ctx["device"])) for k, v in state.items())
    mismatch = None
    for t in range(K + 1, R + 1):
        state, core, norm, _ = _compute_round(ctx, state, t, dataset)
        if _hook is not None:
            _hook(t)
        rec = make_record(ctx, t, None, None, core, norm, {}, None)
        if deterministic_json(rec) != deterministic_json(records[t]):
            mismatch = {"round": t, "reason": "recomputed record differs from the log"}
            break
        if t in metas and metas[t]["weights_sha256"] != core["weights_sha256"]:
            mismatch = {"round": t, "reason": "recomputed state differs from the checkpoint"}
            break
    after, unread1 = tree_sha256(run_dir)
    lock_after = run_lock.inspect(run_dir, ctx["run_id"])["verdict"]
    unchanged = before == after and not unread0 and not unread1 and lock_after == run_lock.NONE
    report.update({"rounds_recomputed": list(range(K + 1, R + 1)) if mismatch is None
                   else list(range(K + 1, mismatch["round"] + 1)),
                   "rounds_not_recomputed": list(range(0, K + 1)),
                   "mismatch": mismatch, "tree_unchanged": before == after,
                   "unreadable": sorted(set(unread0) | set(unread1)), "lock_after": lock_after,
                   "scope": ("full recomputation under T1-T6" if K == 0
                             else f"consistency from checkpoint {K}")})
    if not unchanged:
        report["result"] = "INVALID: run folder changed during verification"
    elif mismatch is not None:
        report["result"] = f"MISMATCH at round {mismatch['round']}"
    else:
        report["result"] = "PASS"
    report["valid"] = report["result"] == "PASS"
    return report


def audit_with(ctx, run_dir):
    """Read-only layers 1-5 over the whole folder; collects problems and warnings."""
    run_dir = Path(run_dir)
    report = {"run_dir": str(run_dir), "run_id": ctx["run_id"],
              "lock_before": _require_unlocked(ctx, run_dir)}
    before, unread0 = tree_sha256(run_dir)
    problems, warnings = [], []

    def attempt(fn, *a):
        try:
            return fn(*a)
        except (RunRefused, ck.CheckpointError, KeyError, TypeError, ValueError) as exc:
            problems.append(f"{type(exc).__name__}: {exc}")
            return None
    data = attempt(_read_run_json, ctx, run_dir)
    if data is not None:
        created = data.get("code_at_creation") or {}
        if any(created.get(k) != ctx["code"][k] for k in ("snapshot_sha256", "git_commit")):
            warnings.append("current code differs from the code that created the run")
    ckpt_dir = run_dir / CKPT_DIR
    attempt(check_schedule, ckpt_dir, ctx["rounds"], ctx["every"])
    parsed = attempt(read_log, run_dir / LOG_NAME, ctx["run_id"])
    records = parsed[0] if parsed else []
    if parsed and parsed[2] is not None:
        warnings.append("torn final log line present")
    expect = ck.resume_expectation(ctx["fed_cfg"], ctx["manifest"], dict(ctx["weights"]),
                                   ctx["device"], code=ctx["code"])
    for p in sorted(ckpt_dir.iterdir()) if ckpt_dir.is_dir() else []:
        match = ck.NAME_RE.match(p.name)
        if match is None:
            if p.is_file():
                warnings.append(f"non-checkpoint file in checkpoints/: {p.name}")
            continue
        t = int(match.group(1))
        loaded = attempt(ck.load_checkpoint, p, expect)
        if loaded is not None:
            attempt(check_mrt_identity, loaded[1], ctx, records, t)
    for p in _archive_files(run_dir):
        got = attempt(read_log, p, ctx["run_id"])
        if got is not None:
            for t in range(min(len(records), len(got[0]))):
                if deterministic_json(records[t]) != deterministic_json(got[0][t]):
                    problems.append(f"archive conflict: {p.name} at round {t}")
                    break
    for p in sorted(run_dir.iterdir()) if run_dir.is_dir() else []:
        if p.is_file() and ".tmp-" in p.name:
            warnings.append(f"leftover temporary file kept as evidence: {p.name}")
    disc = run_dir / DISCARDED_DIR
    for p in sorted(disc.iterdir()) if disc.is_dir() else []:
        if not ARCHIVE_RE.match(p.name):
            warnings.append(f"unrecognised file in discarded/: {p.name}")
    for sub in (QUARANTINE_DIR, "stale_locks"):
        if (run_dir / sub).is_dir():
            warnings.append(f"{sub}/ present")
    after, unread1 = tree_sha256(run_dir)
    lock_after = run_lock.inspect(run_dir, ctx["run_id"])["verdict"]
    unchanged = before == after and not unread0 and not unread1 and lock_after == run_lock.NONE
    report.update({"problems": problems, "warnings": warnings, "tree_unchanged": before == after,
                   "lock_after": lock_after})
    report["result"] = ("INVALID: run folder changed during audit" if not unchanged
                        else "PROBLEMS" if problems else "CLEAN")
    report["valid"] = report["result"] == "CLEAN"
    return report


def _context_from_run(run_dir, config_path=DEFAULT_CONFIG):
    """Rebuild the context of an existing run folder (read-only)."""
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RunRefused(f"run from the project root {PROJECT_ROOT}")
    rd = Path(run_dir)
    rd = (rd if rd.is_absolute() else PROJECT_ROOT / rd).resolve()
    if rd.parent.parent.name != "retrain":
        raise RunRefused("not an M_RT run folder (<out_root>/retrain/<seed_set>/<run_id>)")
    run_root = check_out_root(rd.parents[2])
    pre = run_lock.inspect(rd, rd.name)            # before any file of the run is opened
    if pre["verdict"] != run_lock.NONE:
        raise RunRefused(f"run in use or awaiting recovery: lock {pre['verdict']} "
                         f"({'; '.join(pre.get('reasons', []))})")
    try:
        data = json.loads((rd / RUN_JSON).read_text(encoding="utf-8"))
        identity = data["identity"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunRefused(f"{RUN_JSON} unreadable: {exc}") from exc
    try:
        rt_cfg, _ = rt.load_retrain_config(config_path)
        resolved, _, seed, _ = tf.classify_manifest_path(PROJECT_ROOT / identity["manifest_path"])
        rt.check_retrain_seed(rt_cfg, seed)
    except (rt.RetrainError, tf.RunRefused, ValueError, KeyError, TypeError) as exc:
        raise RunRefused(str(exc)) from exc
    try:
        fed_cfg, _ = load_config(rt_cfg["fedavg_config"])
        manifest = load_manifest(resolved)
    except (OSError, ValueError, AssertionError, KeyError) as exc:
        raise RunRefused(f"FedAvg config or manifest rejected: {exc}") from exc
    code = ck.code_version(PROJECT_ROOT)
    configure_determinism()
    flags = {"allow_dirty": True, "quarantine_invalid": False, "stop_after_round": None,
             "clear_stale_lock": False}                 # read-only: a dirty tree is allowed
    try:
        ctx = build_context(manifest, identity["manifest_path"], rt_cfg, fed_cfg,
                            identity["rounds"], identity["device_type"], run_root, code, flags)
    except (KeyError, TypeError) as exc:
        raise RunRefused(f"run.json identity incomplete: {exc}") from exc
    if ctx["run_dir"].resolve() != rd or ctx["identity"] != identity:
        raise RunRefused("the run folder does not match the identity reconstructed from it")
    return ctx, rd


def verify(run_dir, from_round, config=DEFAULT_CONFIG):
    ctx, rd = _context_from_run(run_dir, config)
    return verify_with(ctx, rd, from_round, _load_data(ctx), check_data_files=True)


def audit(run_dir, config=DEFAULT_CONFIG):
    ctx, rd = _context_from_run(run_dir, config)
    return audit_with(ctx, rd)


# --- CLI ----------------------------------------------------------------------------------------------------
def _write_report(path, report, run_dir):
    p = Path(path).resolve()
    if run_dir is not None and (p == Path(run_dir).resolve() or Path(run_dir).resolve() in p.parents):
        raise RunRefused("--report must lie outside the run folder")
    with open(p, "x", encoding="utf-8") as f:              # never overwrites
        json.dump(report, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="M_RT retraining runner (F11.2)")
    parser.add_argument("--manifest")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--rounds", type=int)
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
    command = " ".join([Path(sys.executable).name, "-m", "src.train_retrain"]
                       + (argv if argv is not None else sys.argv[1:]))
    try:
        if args.verify or args.audit:
            if args.verify and args.audit:
                raise RunRefused("--verify and --audit are exclusive")
            if args.verify:
                if args.from_round is None:
                    raise RunRefused("--verify needs --from-round")
                report = verify(args.verify, args.from_round, args.config)
                target = args.verify
            else:
                report = audit(args.audit, args.config)
                target = args.audit
            if args.report:
                _write_report(args.report, report, (PROJECT_ROOT / target).resolve()
                              if not Path(target).is_absolute() else target)
            print(json.dumps(report, indent=1, sort_keys=True))
            if report["result"].startswith("INVALID"):
                return 4
            return 0 if report["valid"] else 1
        if args.manifest is None or args.rounds is None or args.device is None:
            raise RunRefused("--manifest, --rounds and --device are required")
        if args.resume:
            out = resume(args.manifest, args.rounds, args.device, args.config, args.out_root,
                         args.allow_dirty, args.quarantine_invalid, args.stop_after_round,
                         args.clear_stale_lock, command)
        else:
            if args.quarantine_invalid:
                raise RunRefused("--quarantine-invalid applies to --resume only")
            if args.clear_stale_lock:
                raise RunRefused("--clear-stale-lock applies to --resume only")
            out = run(args.manifest, args.rounds, args.device, args.config, args.out_root,
                      args.allow_dirty, args.stop_after_round, command)
    except (RunRefused, PermissionError, FileExistsError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("INTERRUPTED", file=sys.stderr)
        return 130
    except Exception as exc:  # recorded in run.json by _guarded when training had started
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    print(f"{out['status'].upper()}: {out['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
