"""RC-1 integrity and system preflight (stops of protocol section "stops").

Every check raises IntegrityError with a reason; nothing is repaired or retried.

Code and protected assets
  * clone: git HEAD descends from the base commit; no tracked file outside rc1/ differs
    from the base commit (accepted src/, configs/, spec/, tests/, validation/, partitions);
    no untracked, non-ignored file outside rc1/
  * sealed (Stage S and C): additionally the whole tree is clean and HEAD is a commit after
    the base commit (the seal), so the code, configuration and seed lock are committed
  * the validated repository: HEAD = base commit and a clean status (read-only git calls)
  * .claude/settings.local.json absent in the clone and in the validated repository
Data
  * CIFAR-10 files verified against their published MD5 (accepted verify_cifar_files)
  * each manifest: accepted load_manifest (hash and structure), labels digest and histograms
    against the data (accepted verify_manifest_dataset), and the RC-1 partition lock
System
  * no pending Windows reboot (read-only registry query)
  * exactly one GPU, < 4096 MiB in use, and no Python process on it (nvidia-smi)
  * free disk >= 1.5 x the stage's disk need
  * single instance: an exclusive lock file; a stale lock is never cleared by code
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from rc1 import BASE_COMMIT

# Release change (v1.0.0-manuscript): the original workstation path was replaced by the repository root,
# overridable with MTC_VALIDATED_REPO. On the original workstation both resolve to the same directory.
VALIDATED_REPO = Path(os.environ.get("MTC_VALIDATED_REPO", Path(__file__).resolve().parents[1]))
DATA_DIR = VALIDATED_REPO / "data" / "cifar-10-batches-py"
PARTITION_LOCK = Path("rc1/partition_lock.json")
RC1_PARTITIONS = Path("rc1/partitions")
E0_MANIFEST = Path("outputs/partitions/cifar10_alpha0.5_seed42.json")
GPU_NAME = "NVIDIA RTX A4500"
GPU_MEM_LIMIT_MIB = 4096
DISK_FACTOR = 1.5
STAGE_DISK_GB = {"E0": 0.2, "S": 1.0, "S_SENS": 0.2, "C": 0.3}
LOCK_NAME = "RC1_RUNNING.lock"


class IntegrityError(RuntimeError):
    pass


def _git(args, root):
    out = subprocess.run(["git", "--no-optional-locks", *args], cwd=root, capture_output=True,
                         text=True, timeout=60)
    if out.returncode != 0:
        raise IntegrityError(f"git {' '.join(args)} failed in {root}: {out.stderr.strip()}")
    return out.stdout


def check_clone(root=".", sealed=False):
    root = Path(root)
    head = _git(["rev-parse", "HEAD"], root).strip()
    try:
        _git(["merge-base", "--is-ancestor", BASE_COMMIT, head], root)
    except IntegrityError as exc:
        raise IntegrityError(f"clone HEAD {head} does not descend from {BASE_COMMIT}") from exc
    changed = [p for p in _git(["diff", "--name-only", BASE_COMMIT, "--"], root).splitlines()
               if p and not p.startswith("rc1/")]
    if changed:
        raise IntegrityError(f"accepted files differ from the base commit: {changed[:10]}")
    status = _git(["status", "--porcelain", "--untracked-files=all"], root).splitlines()
    outside = [ln for ln in status if ln[3:].strip('"') and not ln[3:].strip('"').startswith("rc1/")]
    if outside:
        raise IntegrityError(f"changes outside rc1/: {outside[:10]}")
    if sealed:
        if status:
            raise IntegrityError("tree is not clean: the RC-1 configuration is not sealed")
        if head == BASE_COMMIT:
            raise IntegrityError("HEAD is the base commit: no seal commit exists")
    for repo in (root, VALIDATED_REPO):
        if (Path(repo) / ".claude" / "settings.local.json").exists():
            raise IntegrityError(f".claude/settings.local.json exists in {repo}: stop and report")
    return {"head": head, "sealed": sealed, "untracked_rc1": len(status)}


def check_validated_repo(path=VALIDATED_REPO):
    head = _git(["rev-parse", "HEAD"], path).strip()
    if head != BASE_COMMIT:
        raise IntegrityError(f"validated repository HEAD {head} != {BASE_COMMIT}")
    if _git(["status", "--porcelain"], path).strip():
        raise IntegrityError("validated repository is not clean")
    return {"head": head, "clean": True}


def check_data(data_dir=DATA_DIR):
    from src.data import verify_cifar_files
    try:
        return verify_cifar_files(data_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise IntegrityError(f"CIFAR-10 data check failed: {exc}") from exc


def manifest_path(seed, root="."):
    if seed == 42:
        return Path(root) / E0_MANIFEST
    return Path(root) / RC1_PARTITIONS / f"cifar10_alpha0.5_seed{seed}.json"


def load_locked_manifest(seed, train_dataset, root="."):
    """Accepted load + validation, then the pinned hash (E0) or the RC-1 partition lock."""
    from src.data import load_manifest, verify_manifest_dataset
    from rc1.registry import sha256_file
    path = manifest_path(seed, root)
    if not path.is_file():
        raise IntegrityError(f"manifest for seed {seed} does not exist: {path}")
    m = load_manifest(path)
    if m["seed"] != seed or m["alpha"] != 0.5:
        raise IntegrityError(f"{path} is not the alpha 0.5 manifest of seed {seed}")
    try:
        verify_manifest_dataset(m, train_dataset)
    except ValueError as exc:
        raise IntegrityError(f"manifest {seed} does not match the data: {exc}") from exc
    if seed != 42:
        lock_path = Path(root) / PARTITION_LOCK
        if not lock_path.is_file():
            raise IntegrityError("rc1/partition_lock.json does not exist")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        entry = lock.get("manifests", {}).get(str(seed))
        if not entry or entry["file_sha256"] != sha256_file(path) \
                or entry["manifest_sha256"] != m["manifest_sha256"]:
            raise IntegrityError(f"manifest {seed} does not match the partition lock")
    return m, {"path": path.as_posix(), "file_sha256": sha256_file(path),
               "manifest_sha256": m["manifest_sha256"]}


def check_no_reboot_pending():
    try:
        import winreg
    except ImportError:
        return {"checked": False}
    keys = (r"SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired",
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending")
    for k in keys:
        try:
            winreg.CloseKey(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, k))
        except FileNotFoundError:
            continue
        raise IntegrityError(f"a reboot is pending ({k})")
    return {"checked": True}


def check_gpu(run=subprocess.run):
    q = run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=60)
    rows = [r for r in q.stdout.splitlines() if r.strip()]
    if q.returncode != 0 or len(rows) != 1:
        raise IntegrityError("nvidia-smi does not report exactly one GPU")
    name, mem = [x.strip() for x in rows[0].split(",")]
    if name != GPU_NAME:
        raise IntegrityError(f"GPU is {name!r}, expected {GPU_NAME!r}")
    if int(mem) >= GPU_MEM_LIMIT_MIB:
        raise IntegrityError(f"GPU memory in use {mem} MiB >= {GPU_MEM_LIMIT_MIB} (another workload?)")
    apps = run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
               capture_output=True, text=True, timeout=60)
    if any("python" in ln.lower() for ln in apps.stdout.splitlines()):
        raise IntegrityError("a Python process is using the GPU")
    return {"gpu": name, "memory_used_mib": int(mem)}


def check_disk(stage, path="."):
    free_gb = shutil.disk_usage(path).free / 1e9
    need = DISK_FACTOR * STAGE_DISK_GB[stage]
    if free_gb < need:
        raise IntegrityError(f"free disk {free_gb:.1f} GB < {need:.1f} GB")
    return {"free_gb": round(free_gb, 1), "need_gb": need}


class InstanceLock:
    """Exclusive lock file. A leftover lock is reported, never removed by code."""

    def __init__(self, directory):
        self.path = Path(directory) / LOCK_NAME
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise IntegrityError(f"{self.path} exists: another RC-1 run is active or a "
                                 "previous run stopped; inspect and report (no automatic "
                                 "clearing)") from exc
        os.write(self.fd, f"pid {os.getpid()}\n".encode("ascii"))
        return self

    def __exit__(self, *exc):
        os.close(self.fd)
        os.remove(self.path)
        return False
