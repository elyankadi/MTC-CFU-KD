"""FedAvg pretraining runner (F6): composes the accepted F0-F5 components.

    python -m src.train_fedavg --manifest PATH --config configs/fedavg.json --rounds R
                               --device {cpu,cuda} [--out-root outputs/runs] [--resume]
                               [--allow-dirty] [--quarantine-invalid] [--stop-after-round K]
                               [--data-path {loader,gpu}]
    --allow-dirty, --quarantine-invalid and --stop-after-round are development-only.
    --data-path (F9.1) selects where the preprocessed data live: "loader" (CPU Dataset +
    DataLoader, the default and reference) or "gpu" (src.gpu_data.DeviceSplit, CUDA only).
    It changes no batch, order or computation, so it is not part of the run identity: it
    is recorded per session in run.json (flags.data_path), and a run may be resumed with
    either path; resume's recompute verification still applies.
    --clear-stale-lock (F8.1; with --resume only, development and calibration) explicitly
    recovers a STALE run.lock left by a crashed process (src.run_lock). Never automatic.

Run lock (F8.1): every fresh run and resume holds run_dir/run.lock (src.run_lock) from
before its first change to the run folder until it ends; a second process is refused
(exit 2). The lock is outside the scientific record: rounds.jsonl records, checkpoints,
identity and run_id are unchanged; run.json sessions carry a "lock" field (nonce, pid,
host) and "lock_released" / "lock_release_failed" / "stale_lock_cleared" events.

Modes (from the manifest's seed set):
  development  seed 42; 1 <= R <= pilot_rounds; cpu or cuda; dev-only flags allowed and
               recorded.
  calibration  only (seed, alpha) pairs in cfg.rounds.pilots, R == pilot_rounds, cuda,
               Git present with a clean tree, no flags.
  evaluation   refused from the resolved path before the manifest is opened.

Round t: all clients run F3 local_train in ascending id order from the global model;
F2 aggregates with weights = num_train; F4 evaluates. The canonical log record is
appended to rounds.jsonl (flushed and fsynced) BEFORE the checkpoint, if one is due, is
written. Checkpoints: round 0, every cfg.checkpoints.every rounds, and round R.

Log integrity: every record carries prev_record_sha256 (the SHA-256 of the previous
record's canonical JSON; null for round 0). A checkpoint's `extra` stores the SHA-256 of
its own log record. Resume verifies the whole chain, the record of the checkpoint round
and its weights hash, and the round-0 checkpoint.

Timing: record.timing = {local_s, aggregate_s, evaluate_s, round_s}, where round_s is the
wall time from the start of the round to just before the log write: computation, update
norm, weights hash and record assembly, excluding log and checkpoint I/O. Checkpoint
write time is recorded separately as a `checkpoint_written` event in run.json.

Volatile fields, the only ones excluded when recomputed rounds are compared with archived
ones: session, timing, max_gpu_mem_mb, prev_record_sha256 (it hashes the previous record,
which contains timing), and clients.*.seconds.

Recovery:
  deliberate stop (dev)       session "stopped"; resume continues from the latest
                              checkpoint and recomputes and verifies the later rounds.
  crash after a log write     the same: the later log records are archived (the original
                              log is kept byte for byte), recomputed and verified.
  crash during a checkpoint   F5 writes atomically; a leftover temporary or invalid file
  write                       makes resume refuse. Development may pass
                              --quarantine-invalid; calibration stops for manual review.
Scientific separation: the runner selects nothing. Test metrics and per-class
diagnostics are logged as report-only. T_l (D9) is chosen later from the calibration
validation metric only.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import src  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch is used)

import torch

from src import checkpoint as ck
from src import run_lock
from src.client import local_train
from src.config import check_manifest_allowed, load_config, seed_set_of
from src.data import CIFAR10Local, load_manifest, verify_manifest_dataset
from src.env import configure_determinism
from src.evaluate import evaluate_round
from src.gpu_data import DeviceSplit
from src.fedavg import client_weights, fedavg_aggregate
from src.model import build_model
from src.partition import canonical_json, manifest_hash

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARTITIONS_ROOT = PROJECT_ROOT / "outputs" / "partitions"
MANIFEST_NAME = re.compile(r"^cifar10_alpha(\d+(?:\.\d+)?)_seed(\d+)\.json$")
SCHEMA = 1
LOG_NAME, RUN_JSON, CKPT_DIR = "rounds.jsonl", "run.json", "checkpoints"
DISCARDED_DIR, QUARANTINE_DIR = "discarded", "quarantine"
DATA_PATHS = ("loader", "gpu")
VOLATILE_TOP = ("session", "timing", "max_gpu_mem_mb", "prev_record_sha256")
VOLATILE_CLIENT = ("seconds",)
# Formal calibration pilots must use exactly the frozen configuration (D11, F1 acceptance).
FROZEN_CALIBRATION = {
    "config_sha256": "9c2dbd39c29d41bebe790fb1187a38bdd1c0cadd7833bc00e7f050ff7750a489",
    "recipe_sha256": "45dbb4a00a3e00e1dafe866792978e21dcff102761e11223692cd3fb6896c661",
}


class RunRefused(Exception):
    """The run or resume is refused before any training (exit code 2)."""


class DeterminismError(RuntimeError):
    """A recomputed round differs from its archived record."""


class CodeChanged(RuntimeError):
    """The source snapshot changed while the run was executing."""


# --- small utilities ---------------------------------------------------------------------
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_sha256(record):
    return hashlib.sha256(canonical_json(record).encode("ascii")).hexdigest()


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
    """Record without its documented volatile fields (for recompute comparison)."""
    view = {k: v for k, v in record.items() if k not in VOLATILE_TOP}
    view["clients"] = {cid: {k: v for k, v in c.items() if k not in VOLATILE_CLIENT}
                       for cid, c in record.get("clients", {}).items()}
    return view


# --- path and permission gate (before any manifest is opened) -------------------------------
def classify_manifest_path(path):
    """(resolved path, seed_set, seed, alpha) from the path alone; evaluation is refused."""
    raw = Path(path)
    resolved = (raw if raw.is_absolute() else PROJECT_ROOT / raw).resolve()
    root = PARTITIONS_ROOT.resolve()
    match = MANIFEST_NAME.match(resolved.name)
    if match is None:
        raise RunRefused(f"not a manifest file name: {resolved.name}")
    alpha, seed = float(match.group(1)), int(match.group(2))
    if resolved.parent == root:
        folder_set = "development"
    elif resolved.parent.parent == root and resolved.parent.name in ("calibration",
                                                                     "evaluation"):
        folder_set = resolved.parent.name
    else:
        raise RunRefused(f"manifest must lie in {root} or its calibration/evaluation folders")
    if folder_set == "evaluation":
        raise PermissionError("evaluation manifests are not accessible before Gate C")
    try:
        seed_set = seed_set_of(seed)
    except ValueError as exc:
        raise RunRefused(str(exc)) from exc
    if seed_set == "evaluation":
        raise PermissionError(f"seed {seed} is an evaluation seed")
    if seed_set != folder_set:
        raise RunRefused(f"seed {seed} belongs to {seed_set}, but the file is in {folder_set}")
    return resolved, seed_set, seed, alpha


# --- preparation shared by run() and resume() ------------------------------------------------
def _prepare(manifest_path, config_path, rounds, device, out_root, allow_dirty,
             quarantine_invalid, stop_after_round, data_path="loader", clear_stale_lock=False):
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RunRefused(f"run from the project root {PROJECT_ROOT} (relative data and "
                         "seed paths are resolved from it)")
    cfg, cinfo = load_config(Path(config_path))
    resolved, seed_set, seed, alpha = classify_manifest_path(manifest_path)
    if seed_set not in cfg["allowed_seed_sets"]:
        raise PermissionError(f"config {cfg['config_name']} may not use {seed_set} seeds")

    manifest = load_manifest(resolved)                       # hash and structure checked
    if manifest_hash(manifest) != manifest["manifest_sha256"]:
        raise RunRefused("manifest hash does not match its canonical hash")
    if manifest["seed"] != seed or float(manifest["alpha"]) != alpha:
        raise RunRefused("manifest seed/alpha differ from its file name")
    if check_manifest_allowed(cfg, manifest) != seed_set:
        raise RunRefused("manifest seed set differs from its folder")

    pilot_rounds = cfg["rounds"]["pilot_rounds"]
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= pilot_rounds:
        raise RunRefused(f"rounds must be an integer in 1..{pilot_rounds}")
    if device not in ("cpu", "cuda"):
        raise RunRefused("device must be 'cpu' or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise RunRefused("CUDA requested but not available")
    if data_path not in DATA_PATHS:
        raise RunRefused(f"data_path must be one of {DATA_PATHS}")
    if data_path == "gpu" and device != "cuda":
        raise RunRefused("data_path 'gpu' requires --device cuda")
    if stop_after_round is not None and not (isinstance(stop_after_round, int)
                                             and 0 <= stop_after_round <= rounds):
        raise RunRefused("stop_after_round must be an integer in 0..rounds")

    code = ck.code_version(PROJECT_ROOT)                      # frozen for this session
    if seed_set == "calibration":
        for key, frozen in FROZEN_CALIBRATION.items():
            if cinfo[key] != frozen:
                raise RunRefused(f"calibration pilots require the frozen configuration: "
                                 f"{key} {cinfo[key][:16]}... != {frozen[:16]}...")
        pilots = cfg["rounds"]["pilots"]
        if seed not in pilots["seeds"] or alpha not in pilots["alphas"]:
            raise RunRefused(f"(seed {seed}, alpha {alpha}) is not a predeclared pilot")
        if rounds != pilot_rounds:
            raise RunRefused(f"calibration pilots run exactly {pilot_rounds} rounds")
        if device != "cuda":
            raise RunRefused("calibration pilots require --device cuda")
        if allow_dirty or quarantine_invalid or stop_after_round is not None:  # not the lock flag
            raise RunRefused("development-only flags are not allowed in calibration runs")
        if code["git_commit"] is None or code["git_dirty"] is not False:
            raise RunRefused("calibration runs require Git and a clean working tree")
    elif code["git_dirty"] is not False and not allow_dirty:
        raise RunRefused("working tree is dirty or Git is unavailable; development runs "
                         "need --allow-dirty (recorded in run.json)")

    configure_determinism()
    if not torch.are_deterministic_algorithms_enabled():
        raise RunRefused("deterministic algorithms could not be enabled")

    weights = client_weights(manifest)
    if len(weights) != cfg["federation"]["clients_per_round"] or len(weights) != 10:
        raise RunRefused("full participation of 10 clients is required")

    every = cfg["checkpoints"]["every"]
    identity = {
        "mode": seed_set, "seed_set": seed_set, "seed": seed, "alpha": alpha,
        "alpha_code": manifest["alpha_code"],
        "manifest_path": resolved.relative_to(PROJECT_ROOT).as_posix(),
        "manifest_sha256": manifest["manifest_sha256"],
        "config_name": cfg["config_name"], "config_sha256": cinfo["config_sha256"],
        "recipe_sha256": cinfo["recipe_sha256"], "rounds": rounds,
        "checkpoint_every": every, "device_type": device,
        "clients": list(weights), "weights": dict(weights),
    }
    run_id = (f"a{manifest['alpha_code']}_s{seed}__{cfg['config_name']}__"
              f"c{cinfo['config_sha256'][:12]}__R{rounds}__{device}")
    out_root = Path(out_root)
    out_root = out_root if out_root.is_absolute() else PROJECT_ROOT / out_root
    run_dir = out_root / "fedavg" / seed_set / run_id
    return {"cfg": cfg, "cinfo": cinfo, "manifest": manifest, "weights": weights,
            "identity": identity, "code": code, "run_id": run_id, "run_dir": run_dir,
            "rounds": rounds, "device": device, "every": every,
            "flags": {"allow_dirty": bool(allow_dirty),
                      "quarantine_invalid": bool(quarantine_invalid),
                      "stop_after_round": stop_after_round,
                      "data_path": data_path,
                      "clear_stale_lock": bool(clear_stale_lock)}}


def _scheduled(t, ctx):
    return t == 0 or t % ctx["every"] == 0 or t == ctx["rounds"]


def _load_data(manifest, data_path="loader", device="cpu"):
    train = CIFAR10Local(train=True)
    test = CIFAR10Local(train=False)
    verify_manifest_dataset(manifest, train)
    if data_path == "gpu":                    # F9.1: same tensors, held on the GPU
        return DeviceSplit(train, device), DeviceSplit(test, device)
    return train, test


# --- run.json bookkeeping -------------------------------------------------------------------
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


# --- the round loop ---------------------------------------------------------------------------
def _round_record(ctx, run, t, state, ev, prev_hash, stats, timing, update_norm, mem_mb):
    key = ctx["cfg"]["evaluation"]["decision_metric"]
    return {
        "schema": SCHEMA, "run_id": ctx["run_id"], "round": t,
        "session": run.session["session"], "prev_record_sha256": prev_hash,
        "weights_sha256": ck.weights_sha256(state), "update_norm": update_norm,
        "train_loss_running": ev["train_loss_running"],
        key: ev[key], "weighted_val_loss": ev["weighted_val_loss"],
        "retained_val_acc": ev["retained_val_acc"], "val_n": ev["val_n"],
        "per_client_val": ev["per_client_val"],
        "test": ev["test"], "diagnostics": ev["diagnostics"],
        "clients": {s["client_id"]: {"num_examples": s["num_examples"],
                                     "num_batches": s["num_batches"],
                                     "sum_loss": s["sum_loss"], "mean_loss": s["mean_loss"],
                                     "seconds": s["seconds"]} for s in stats},
        "timing": timing, "max_gpu_mem_mb": mem_mb,
        "checkpoint_scheduled": _scheduled(t, ctx),
    }


def _commit_round(ctx, run, t, state, record, archived):
    """Verify against the archive if any, append the log line, then checkpoint."""
    if t in archived and deterministic_view(record) != deterministic_view(archived[t]):
        raise DeterminismError(f"round {t}: recomputed record differs from archived record")
    if t in archived:
        run.event("recompute_verified", round=t)
    line = canonical_json(record)
    _append_line(ctx["run_dir"] / LOG_NAME, line)
    run.session["last_logged_round"] = t
    h = record_sha256(record)
    if record["checkpoint_scheduled"]:
        if ck.source_snapshot_sha256(PROJECT_ROOT) != ctx["code"]["snapshot_sha256"]:
            raise CodeChanged("source files changed during the run")
        key = ctx["cfg"]["evaluation"]["decision_metric"]
        meta = ck.make_metadata(ctx["cfg"], ctx["manifest"], t, ctx["weights"], ctx["device"],
                                code=ctx["code"],
                                extra={"log_record_sha256": h,
                                       "decision_metric": {"name": key, "value": record[key]}})
        start = time.perf_counter()
        file_hash = ck.save_checkpoint(ck.checkpoint_path(ctx["run_dir"] / CKPT_DIR, t),
                                       state, meta)
        run.session["last_checkpoint_round"] = t
        run.event("checkpoint_written", round=t, seconds=time.perf_counter() - start,
                  file_sha256=file_hash)
    else:
        run.save()
    return h


def _train(ctx, run, train, test, state, start_round, prev_hash, archived):
    cfg, manifest, device, weights = ctx["cfg"], ctx["manifest"], ctx["device"], ctx["weights"]
    stop = ctx["flags"]["stop_after_round"]
    if stop is not None and start_round > stop:
        run.end_session("stopped")
        return "stopped"
    for t in range(start_round, ctx["rounds"] + 1):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if t == 0:
            stats, update_norm, local_s, agg_s = [], None, 0.0, 0.0
            new = state
        else:
            states, stats = {}, []
            for cid in weights:
                s, st = local_train(state, train, manifest, cid, t, cfg, device)
                if st["num_examples"] != weights[cid]:
                    raise RuntimeError(f"client {cid}: num_examples != num_train")
                states[cid] = s
                stats.append(st)
            t1 = time.perf_counter()
            new = fedavg_aggregate(states, dict(weights))
            del states
            update_norm = math.sqrt(sum(float(((new[k].double() - state[k].double()) ** 2).sum())
                                        for k in new))
            local_s, agg_s = t1 - t0, time.perf_counter() - t1
        t2 = time.perf_counter()
        ev = evaluate_round(new, t, train, test, manifest, cfg, device,
                            local_stats=stats if t > 0 else None)
        eval_s = time.perf_counter() - t2
        mem = (torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None
        timing = {"local_s": local_s, "aggregate_s": agg_s, "evaluate_s": eval_s}
        record = _round_record(ctx, run, t, new, ev, prev_hash, stats, timing, update_norm, mem)
        record["timing"]["round_s"] = time.perf_counter() - t0
        prev_hash = _commit_round(ctx, run, t, new, record, archived)
        state = new
        if ck.source_snapshot_sha256(PROJECT_ROOT) != ctx["code"]["snapshot_sha256"]:
            raise CodeChanged("source files changed during the run")
        if stop is not None and t >= stop and t < ctx["rounds"]:
            run.end_session("stopped")
            return "stopped"
    run.end_session("completed")
    return "completed"


def _guarded(run, fn):
    try:
        return fn()
    except KeyboardInterrupt:
        run.end_session("interrupted", error="KeyboardInterrupt")
        raise
    except BaseException as exc:
        run.end_session("failed", error=f"{type(exc).__name__}: {exc}")
        raise


# --- run lock (F8.1) --------------------------------------------------------------------------
def _acquire_lock(ctx, mode, command):
    lock = run_lock.RunLock(ctx["run_dir"], ctx["run_id"], mode, command,
                            ctx["code"]["git_commit"])
    try:
        return lock.acquire()
    except run_lock.LockError as exc:
        raise RunRefused(str(exc)) from None


def _release_lock(lock, run_obj):
    """Delete our own lock through its handle; record the outcome if a session exists."""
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


# --- public entry points ----------------------------------------------------------------------
def run(manifest, config, rounds, device, out_root="outputs/runs", allow_dirty=False,
        stop_after_round=None, command="api", data_path="loader"):
    """Fresh run; refuses if the run folder exists."""
    ctx = _prepare(manifest, config, rounds, device, out_root, allow_dirty, False,
                   stop_after_round, data_path)
    run_dir = ctx["run_dir"]
    if run_dir.exists():
        raise RunRefused(f"{run_dir} exists; use --resume (runs are never overwritten)")
    train, test = _load_data(ctx["manifest"], ctx["flags"]["data_path"], ctx["device"])
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()                                     # atomic: one process wins
    except FileExistsError:
        raise RunRefused(f"{run_dir} was created by another process; use --resume") from None
    lock = _acquire_lock(ctx, "fresh", command)             # before any file is created
    r = None
    try:
        (run_dir / CKPT_DIR).mkdir()
        (run_dir / LOG_NAME).touch()
        r = _Run(ctx, {"schema": SCHEMA, "run_id": ctx["run_id"], "identity": ctx["identity"],
                       "code_at_creation": ctx["code"], "env": ck.env_fingerprint(),
                       "device": ck.device_fingerprint(device), "sessions": []})
        r.start_session("fresh", 0, command, lock.info)
        state0 = {k: v.to(device) for k, v in build_model(seed=ctx["manifest"]["seed"])
                  .state_dict().items()}
        status = _guarded(r, lambda: _train(ctx, r, train, test, state0, 0, None, {}))
        return {"status": status, "run_dir": str(run_dir)}
    finally:
        _release_lock(lock, r)


def _read_log(path, run_id=None):
    """(records, raw_lines, partial_fragment) after full chain and canonical-form checks.

    With `run_id`, every record must belong to that run (not only the checkpoint rounds).
    """
    try:
        text = Path(path).read_bytes().decode("ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise RunRefused(f"log unreadable: {exc}") from exc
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
        if run_id is not None and rec.get("run_id") != run_id:
            raise RunRefused(f"log line {i}: record belongs to another run "
                             f"({rec.get('run_id')!r})")
        if rec.get("prev_record_sha256") != prev:
            raise RunRefused(f"log line {i}: hash chain broken")
        prev = record_sha256(rec)
        records.append(rec)
    return records, parts, partial


def check_checkpoint_rounds(ckpt_dir, ctx):
    """Every round_XXXX.pt in the folder must be <= R and on the approved schedule."""
    bad = []
    for p in sorted(Path(ckpt_dir).iterdir()) if Path(ckpt_dir).is_dir() else []:
        match = ck.NAME_RE.match(p.name)
        if match is None:
            continue
        t = int(match.group(1))
        if t > ctx["rounds"]:
            bad.append(f"{p.name}: round {t} exceeds R={ctx['rounds']}")
        elif not _scheduled(t, ctx):
            bad.append(f"{p.name}: round {t} is not on the checkpoint schedule "
                       f"(0, every {ctx['every']}, {ctx['rounds']})")
    if bad:
        raise RunRefused("checkpoints outside the approved schedule (evidence preserved):\n  "
                         + "\n  ".join(bad))


def _resolve_latest(ckpt_dir, expect, mode, quarantine_invalid, run_dir):
    """Latest valid checkpoint; refuses on any skipped file unless dev quarantine applies."""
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
            shutil.move(str(src_path), str(dest))
            moved.append({"path": src_path.name, "to": str(dest.relative_to(run_dir)),
                          "reason": s["reason"]})
        res = ck.find_latest_valid(ckpt_dir, expect)
        if res["skipped"]:
            raise RunRefused("checkpoint folder still invalid after quarantine")
    if res["latest"] is None:
        raise RunRefused("no valid checkpoint; resume refused (no silent restart)")
    return res["latest"], moved


def resume(manifest, config, rounds, device, out_root="outputs/runs", allow_dirty=False,
           quarantine_invalid=False, stop_after_round=None, command="api", data_path="loader",
           clear_stale_lock=False):
    """Resume an existing run after strict checkpoint and log reconciliation.

    The run lock is taken before anything in the run folder can change (F8.1).
    """
    ctx = _prepare(manifest, config, rounds, device, out_root, allow_dirty, quarantine_invalid,
                   stop_after_round, data_path, clear_stale_lock)
    run_dir = ctx["run_dir"]
    if not (run_dir / RUN_JSON).is_file():
        raise RunRefused(f"{run_dir} has no {RUN_JSON}; nothing to resume")
    cleared = None
    if clear_stale_lock:
        try:
            cleared = run_lock.clear_stale_lock(run_dir, ctx["run_id"], command)
        except run_lock.LockError as exc:
            raise RunRefused(str(exc)) from None
    lock = _acquire_lock(ctx, "resume", command)
    try:
        return _resume_locked(ctx, lock, cleared, command)
    finally:
        _release_lock(lock, getattr(lock, "run_obj", None))


def _resume_locked(ctx, lock, cleared, command):
    run_dir, device = ctx["run_dir"], ctx["device"]
    quarantine_invalid = ctx["flags"]["quarantine_invalid"]
    data = json.loads((run_dir / RUN_JSON).read_text(encoding="utf-8"))
    if data.get("run_id") != ctx["run_id"] or data.get("identity") != ctx["identity"]:
        raise RunRefused("run identity differs from this invocation")
    created = data["code_at_creation"]
    for key in ("snapshot_sha256", "git_commit"):
        if created[key] != ctx["code"][key]:
            raise RunRefused(f"code {key} differs from the run's creation; resume refused")

    ckpt_dir = run_dir / CKPT_DIR
    check_checkpoint_rounds(ckpt_dir, ctx)
    expect = ck.resume_expectation(ctx["cfg"], ctx["manifest"], ctx["weights"], device,
                                   code=ctx["code"])
    records, lines, partial = _read_log(run_dir / LOG_NAME, ctx["run_id"])
    latest, moved = _resolve_latest(ckpt_dir, expect, ctx["identity"]["mode"],
                                    quarantine_invalid, run_dir)
    r = latest["round"]
    if r > ctx["rounds"] or not _scheduled(r, ctx):         # defence in depth
        raise RunRefused(f"latest checkpoint round {r} is outside the approved schedule")
    zero = ck.checkpoint_path(ckpt_dir, 0)
    try:
        _, meta0 = ck.load_checkpoint(zero, expect)
    except ck.CheckpointError as exc:
        raise RunRefused(f"round-0 checkpoint missing or invalid: {exc}") from exc
    for rnd, meta in ((0, meta0), (r, latest["meta"])):
        if len(records) <= rnd:
            raise RunRefused(f"log has no record for checkpoint round {rnd}")
        if records[rnd]["weights_sha256"] != meta["weights_sha256"]:
            raise RunRefused(f"round {rnd}: log weights hash != checkpoint weights hash")
        if record_sha256(records[rnd]) != meta["extra"].get("log_record_sha256"):
            raise RunRefused(f"round {rnd}: log record hash != checkpoint's log_record_sha256")
        if records[rnd]["run_id"] != ctx["run_id"]:
            raise RunRefused(f"round {rnd}: log record belongs to another run")

    run_obj = _Run(ctx, data)
    lock.run_obj = run_obj                                  # for the release event
    run_obj.start_session("resume", r + 1, command, lock.info)
    if cleared is not None:
        run_obj.event("stale_lock_cleared", **cleared)
    for m in moved:
        run_obj.event("quarantined", **m)
    archived = {rec["round"]: rec for rec in records[r + 1:]}
    if archived or partial is not None:
        DISC = run_dir / DISCARDED_DIR
        DISC.mkdir(exist_ok=True)
        k = run_obj.session["session"]
        original = DISC / f"session{k}_original_rounds.jsonl"
        shutil.copyfile(run_dir / LOG_NAME, original)          # byte-for-byte evidence
        kept = "".join(l + "\n" for l in lines[: r + 1])
        tmp = run_dir / f"{LOG_NAME}.tmp-{os.getpid()}"
        tmp.write_text(kept, encoding="ascii", newline="\n")
        os.replace(tmp, run_dir / LOG_NAME)
        run_obj.event("log_archived", kept_through_round=r,
                      archived_rounds=sorted(archived), partial_line=partial is not None,
                      original_copy=str(original.relative_to(run_dir)))

    if r == ctx["rounds"]:
        run_obj.end_session("completed")
        return {"status": "completed", "run_dir": str(run_dir)}
    prev_hash = record_sha256(records[r])

    def _load_and_train():                                  # inside the guard (F8.1 item 6)
        state, _ = ck.load_checkpoint(latest["path"], expect)
        state = {k: v.to(device) for k, v in state.items()}
        train, test = _load_data(ctx["manifest"], ctx["flags"]["data_path"], ctx["device"])
        return _train(ctx, run_obj, train, test, state, r + 1, prev_hash, archived)

    status = _guarded(run_obj, _load_and_train)
    return {"status": status, "run_dir": str(run_dir)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="FedAvg pretraining runner (F6)")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    parser.add_argument("--out-root", default="outputs/runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--quarantine-invalid", action="store_true")
    parser.add_argument("--stop-after-round", type=int, default=None)
    parser.add_argument("--data-path", choices=DATA_PATHS, default="loader")
    parser.add_argument("--clear-stale-lock", action="store_true")
    args = parser.parse_args(argv)
    command = " ".join([Path(sys.executable).name, "-m", "src.train_fedavg"] + (argv or sys.argv[1:]))
    try:
        if args.resume:
            out = resume(args.manifest, args.config, args.rounds, args.device, args.out_root,
                         args.allow_dirty, args.quarantine_invalid, args.stop_after_round,
                         command, args.data_path, args.clear_stale_lock)
        else:
            if args.quarantine_invalid:
                raise RunRefused("--quarantine-invalid applies to --resume only")
            if args.clear_stale_lock:
                raise RunRefused("--clear-stale-lock applies to --resume only")
            out = run(args.manifest, args.config, args.rounds, args.device, args.out_root,
                      args.allow_dirty, args.stop_after_round, command, args.data_path)
    except (RunRefused, PermissionError) as exc:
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
