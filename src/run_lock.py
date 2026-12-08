"""Exclusive run lock (F8.1; Design Revision 1). No training code; no scientific effect.

One lock file per run folder, `run.lock`, holding a JSON owner record. On Windows (the
validated platform; behaviour checked by the F8.1 probe P0-1..P0-9):

Acquire   CreateFileW(CREATE_NEW, GENERIC_READ|GENERIC_WRITE|DELETE, share FILE_SHARE_READ,
          non-inheritable). Exactly one process can create it. While the owner's handle is
          open no other process can delete, rename or write it; it can only be read.
Release   FileDispositionInfo(DeleteFile=TRUE) on the owner's own handle, then CloseHandle:
          deletes exactly the file object this process created, never a path looked up again.
Inspect   Opening with DELETE access and share FILE_SHARE_READ succeeds only if no other
          handle with write or delete access is open, i.e. no owner holds it. Verdicts:
            NONE       no lock file
            LIVE       someone holds it (sharing violation)
            STALE      nobody holds it, the record is complete and valid for this run and
                       host, and the recorded owner process is gone (not running, or its PID
                       now belongs to a process with a different creation time)
            AMBIGUOUS  anything else (incomplete or foreign record, other host, owner
                       process alive or not queryable, unexpected errors) -> fail closed
Recover   (explicit only) open with DELETE + share READ, judge STALE through that handle,
          rename THAT handle into stale_locks/run.lock.<nonce>.json (no replace), check the
          bytes, close; write a sidecar stale_locks/run.lock.<nonce>.cleared.json. Evidence
          is never deleted. A lock is never removed because it is old.
On other systems a lock is still exclusive (O_EXCL) but stale recovery is refused.

Reading a held lock (F8.1 fix 1): because the owner's handle has WRITE and DELETE access
and shares only READ, an ordinary Python/PowerShell read (open(..., "rb"),
Path.read_bytes(), Get-Content) is refused while the lock is held: the C runtime opens
with share READ|WRITE but not DELETE, which conflicts with the owner's DELETE access
(ERROR_SHARING_VIOLATION, surfaced as PermissionError errno 13). This is the intended
protection, not a fault. Use read_record(), which opens with GENERIC_READ only and share
READ|WRITE|DELETE, so it never blocks the owner's release or a recoverer's rename.
"""

import getpass
import hashlib
import json
import os
import re
import secrets
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

LOCK_NAME = "run.lock"
EVIDENCE_DIR = "stale_locks"
SCHEMA, KIND = 1, "vgfu-run-lock"
MAX_RECORD = 65536
NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
LIVE, STALE, NONE, AMBIGUOUS = "LIVE", "STALE", "NONE", "AMBIGUOUS"
RECORD_KEYS = ("schema", "kind", "run_id", "run_dir", "nonce", "pid", "process_created",
               "host", "user", "executable", "command", "mode", "created_utc", "git_commit")
IS_WINDOWS = os.name == "nt"


class LockError(RuntimeError):
    """The lock could not be taken, released or recovered; the caller refuses."""


class LockHeld(LockError):
    """run.lock exists; the message carries the inspection verdict."""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Win32 layer --------------------------------------------------------------------------
if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes as wt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GENERIC_READ, _GENERIC_WRITE, _DELETE = 0x80000000, 0x40000000, 0x00010000
    _SHARE_READ, _SHARE_WRITE, _SHARE_DELETE = 1, 2, 4
    _CREATE_NEW, _OPEN_EXISTING, _ATTR_NORMAL = 1, 3, 0x80
    _RENAME_INFO, _DISPOSITION_INFO = 3, 4
    _QUERY_LIMITED, _STILL_ACTIVE = 0x1000, 259
    _INVALID = ctypes.c_void_p(-1).value
    _k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD,
                                 wt.DWORD, wt.HANDLE]
    _k32.CreateFileW.restype = wt.HANDLE
    _k32.WriteFile.argtypes = [wt.HANDLE, wt.LPCVOID, wt.DWORD, ctypes.POINTER(wt.DWORD),
                               wt.LPVOID]
    _k32.WriteFile.restype = wt.BOOL
    _k32.ReadFile.argtypes = [wt.HANDLE, wt.LPVOID, wt.DWORD, ctypes.POINTER(wt.DWORD),
                              wt.LPVOID]
    _k32.ReadFile.restype = wt.BOOL
    _k32.FlushFileBuffers.argtypes = [wt.HANDLE]
    _k32.FlushFileBuffers.restype = wt.BOOL
    _k32.CloseHandle.argtypes = [wt.HANDLE]
    _k32.CloseHandle.restype = wt.BOOL
    _k32.SetFilePointerEx.argtypes = [wt.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wt.DWORD]
    _k32.SetFilePointerEx.restype = wt.BOOL
    _k32.SetFileInformationByHandle.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
    _k32.SetFileInformationByHandle.restype = wt.BOOL
    _k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    _k32.OpenProcess.restype = wt.HANDLE
    _k32.GetProcessTimes.argtypes = [wt.HANDLE] + [ctypes.POINTER(wt.FILETIME)] * 4
    _k32.GetProcessTimes.restype = wt.BOOL
    _k32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
    _k32.GetExitCodeProcess.restype = wt.BOOL
    _k32.GetCurrentProcess.restype = wt.HANDLE


class WinCallError(OSError):
    def __init__(self, op, code):
        self.code = code
        super().__init__(f"{op} failed (Windows error {code})")


def _check(ok, op):
    if not ok:
        raise WinCallError(op, ctypes.get_last_error())


def _create(path, access, share, disposition):
    h = _k32.CreateFileW(str(path), access, share, None, disposition, _ATTR_NORMAL, None)
    if h is None or h == _INVALID:
        raise WinCallError("CreateFileW", ctypes.get_last_error())
    return h


def _open_owner(path):
    return _create(path, _GENERIC_READ | _GENERIC_WRITE | _DELETE, _SHARE_READ, _CREATE_NEW)


def _open_recover(path):
    return _create(path, _GENERIC_READ | _DELETE, _SHARE_READ, _OPEN_EXISTING)


def _open_reader(path):
    """Read-only handle that neither conflicts with nor blocks owner or recoverer."""
    return _create(path, _GENERIC_READ, _SHARE_READ | _SHARE_WRITE | _SHARE_DELETE,
                   _OPEN_EXISTING)


def _close(h):
    _k32.CloseHandle(h)


def _write_all(h, data):
    n = wt.DWORD(0)
    _check(_k32.WriteFile(h, data, len(data), ctypes.byref(n), None) and n.value == len(data),
           "WriteFile")
    _check(_k32.FlushFileBuffers(h), "FlushFileBuffers")


def _read_all(h):
    _check(_k32.SetFilePointerEx(h, 0, None, 0), "SetFilePointerEx")
    buf = ctypes.create_string_buffer(MAX_RECORD + 1)
    n = wt.DWORD(0)
    _check(_k32.ReadFile(h, buf, MAX_RECORD + 1, ctypes.byref(n), None), "ReadFile")
    return buf.raw[:n.value]


def _set_delete(h):
    flag = ctypes.c_ubyte(1)
    _check(_k32.SetFileInformationByHandle(h, _DISPOSITION_INFO, ctypes.byref(flag), 1),
           "SetFileInformationByHandle(FileDispositionInfo)")


def _rename_handle(h, target):
    name = str(target)

    class _RenameInfo(ctypes.Structure):
        _fields_ = [("Flags", wt.DWORD), ("RootDirectory", wt.HANDLE),
                    ("FileNameLength", wt.DWORD), ("FileName", wt.WCHAR * (len(name) + 1))]

    info = _RenameInfo(0, None, len(name) * 2, name)          # ReplaceIfExists = FALSE
    _check(_k32.SetFileInformationByHandle(h, _RENAME_INFO, ctypes.byref(info),
                                           ctypes.sizeof(info)),
           "SetFileInformationByHandle(FileRenameInfo)")


def process_identity(pid=None):
    """(creation FILETIME int or None, running bool, error code). pid=None: this process."""
    if not IS_WINDOWS:
        return None, False, -1
    if pid is None:
        h, own = _k32.GetCurrentProcess(), True
    else:
        h, own = _k32.OpenProcess(_QUERY_LIMITED, False, int(pid)), False
        if not h:
            return None, False, ctypes.get_last_error()
    try:
        t = [wt.FILETIME() for _ in range(4)]
        if not _k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
            return None, False, ctypes.get_last_error()
        code = wt.DWORD(0)
        if not _k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return None, False, ctypes.get_last_error()
        return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime, code.value == _STILL_ACTIVE, 0
    finally:
        if not own:
            _close(h)


# --- record and judgement -----------------------------------------------------------------
def _judge(raw, run_id):
    """(verdict STALE or AMBIGUOUS, record or None, reasons) for an unheld lock file."""
    try:
        rec = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return AMBIGUOUS, None, ["record unreadable or incomplete (crash while writing?)"]
    if not isinstance(rec, dict) or any(k not in rec for k in RECORD_KEYS):
        return AMBIGUOUS, None, ["record incomplete: missing fields"]
    if rec["schema"] != SCHEMA or rec["kind"] != KIND:
        return AMBIGUOUS, rec, ["record has an unknown schema or kind"]
    if not isinstance(rec["nonce"], str) or not NONCE_RE.match(rec["nonce"]):
        return AMBIGUOUS, rec, ["record nonce malformed"]
    if rec["run_id"] != run_id:
        return AMBIGUOUS, rec, [f"record belongs to run {rec['run_id']!r}"]
    if rec["host"] != socket.gethostname():
        return AMBIGUOUS, rec, [f"lock was taken on host {rec['host']!r}"]
    if not isinstance(rec["pid"], int) or not isinstance(rec["process_created"], int):
        return AMBIGUOUS, rec, ["record pid or process_created malformed"]
    created, running, err = process_identity(rec["pid"])
    if created is None:
        if err == 87:                                         # ERROR_INVALID_PARAMETER
            return STALE, rec, [f"owner pid {rec['pid']} no longer exists"]
        return AMBIGUOUS, rec, [f"owner pid {rec['pid']} cannot be queried (error {err})"]
    if not running:
        return STALE, rec, [f"owner pid {rec['pid']} has exited"]
    if created != rec["process_created"]:
        return STALE, rec, [f"pid {rec['pid']} now belongs to another process (PID reuse)"]
    return AMBIGUOUS, rec, [f"owner process {rec['pid']} is still running"]


def inspect(run_dir, run_id):
    """Read-only verdict on run_dir/run.lock (never modifies anything)."""
    path = Path(run_dir) / LOCK_NAME
    if not IS_WINDOWS:
        return {"verdict": AMBIGUOUS if path.exists() else NONE,
                "reasons": ["stale-lock inspection is supported on Windows only"]}
    try:
        h = _open_recover(path)
    except WinCallError as e:
        if e.code in (2, 3):
            return {"verdict": NONE, "reasons": ["no lock file"]}
        if e.code == 32:
            return {"verdict": LIVE, "reasons": ["held by a running process"]}
        return {"verdict": AMBIGUOUS, "reasons": [f"cannot open lock (Windows error {e.code})"]}
    try:
        raw = _read_all(h)
    finally:
        _close(h)
    verdict, rec, reasons = _judge(raw, run_id)
    return {"verdict": verdict, "reasons": reasons, "record": rec,
            "raw_sha256": hashlib.sha256(raw).hexdigest()}


def read_record(run_dir):
    """Raw bytes of run_dir/run.lock, readable while the lock is held (None if absent).

    Read-only; never changes the lock or its sharing state for anyone else.
    """
    path = Path(run_dir) / LOCK_NAME
    if not IS_WINDOWS:
        return path.read_bytes() if path.exists() else None
    try:
        h = _open_reader(path)
    except WinCallError as e:
        if e.code in (2, 3):
            return None
        raise LockError(f"cannot read the lock record (Windows error {e.code})") from None
    try:
        return _read_all(h)
    finally:
        _close(h)


def describe(run_dir, run_id):
    info = inspect(run_dir, run_id)
    v = info["verdict"]
    owner = info.get("record") or {}
    who = (f" (owner pid {owner.get('pid')}, host {owner.get('host')}, since "
           f"{owner.get('created_utc')}, mode {owner.get('mode')})") if owner else ""
    hint = {LIVE: "another process is using this run; wait for it to finish",
            STALE: "the owner is gone; rerun with --resume --clear-stale-lock",
            AMBIGUOUS: "ownership cannot be established safely; see the manual procedure "
                       "in the F8.1 guide (never delete run.lock blindly)",
            NONE: "the lock disappeared meanwhile; retry"}[v]
    return f"run is locked: {v}{who}: {'; '.join(info['reasons'])}. {hint}"


# --- the lock -------------------------------------------------------------------------------
class RunLock:
    def __init__(self, run_dir, run_id, mode, command, git_commit):
        self.path = Path(run_dir) / LOCK_NAME
        self.run_dir, self.run_id = Path(run_dir), run_id
        self.mode, self.command, self.git_commit = mode, command, git_commit
        self.handle, self.fd, self.raw, self.record = None, None, None, None

    def acquire(self):
        created, _, _ = process_identity()
        rec = {"schema": SCHEMA, "kind": KIND, "run_id": self.run_id,
               "run_dir": str(self.run_dir), "nonce": secrets.token_hex(16),
               "pid": os.getpid(), "process_created": created, "host": socket.gethostname(),
               "user": getpass.getuser(), "executable": sys.executable,
               "command": self.command, "mode": self.mode, "created_utc": _now(),
               "git_commit": self.git_commit}
        raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if IS_WINDOWS:
            try:
                h = _open_owner(self.path)
            except WinCallError as e:
                if e.code == 80:                                   # ERROR_FILE_EXISTS
                    raise LockHeld(describe(self.run_dir, self.run_id)) from None
                raise LockError(f"cannot create {self.path} (Windows error {e.code})") from None
            try:
                _write_all(h, raw)
            except WinCallError as e:
                try:
                    _set_delete(h)                                 # our own empty file
                finally:
                    _close(h)
                raise LockError(f"cannot write the lock record ({e})") from None
            self.handle = h
        else:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            except FileExistsError:
                raise LockHeld(f"run is locked: {self.path} exists (stale-lock recovery is "
                               "supported on Windows only)") from None
            os.write(fd, raw)
            os.fsync(fd)
            self.fd = fd
        self.raw, self.record = raw, rec
        return self

    @property
    def info(self):
        r = self.record or {}
        return {"nonce": r.get("nonce"), "pid": r.get("pid"), "host": r.get("host")}

    def mark_delete(self):
        """Mark our own lock file for deletion on close. Returns None or an error string."""
        if self.handle is None and self.fd is None:
            return "lock not held"
        try:
            if IS_WINDOWS:
                if _read_all(self.handle) != self.raw:
                    return "lock content differs from this process's record; not deleted"
                _set_delete(self.handle)
            else:
                os.lseek(self.fd, 0, 0)
                if os.read(self.fd, MAX_RECORD + 1) != self.raw:
                    return "lock content differs from this process's record; not deleted"
                os.remove(self.path)
            return None
        except OSError as e:
            return str(e)

    def close(self):
        if self.handle is not None:
            _close(self.handle)
            self.handle = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def release(self):
        try:
            return self.mark_delete()
        finally:
            self.close()


def clear_stale_lock(run_dir, run_id, operator_command=""):
    """Explicit recovery of a STALE lock; returns the evidence dict or raises LockError.

    Never deletes anything; on any doubt it refuses and leaves the folder as it was.
    """
    run_dir = Path(run_dir)
    path = run_dir / LOCK_NAME
    if not IS_WINDOWS:
        raise LockError("stale-lock recovery is supported on Windows only")
    try:
        h = _open_recover(path)
    except WinCallError as e:
        if e.code in (2, 3):
            raise LockError("--clear-stale-lock given, but the run has no lock file") from None
        if e.code == 32:
            raise LockHeld("run is locked: LIVE: held by a running process; not cleared") from None
        raise LockError(f"cannot open the lock (Windows error {e.code}); not cleared") from None
    evid = run_dir / EVIDENCE_DIR
    made_dir = False
    try:
        raw = _read_all(h)
        verdict, rec, reasons = _judge(raw, run_id)
        if verdict != STALE:
            raise LockError(f"run is locked: {verdict}: {'; '.join(reasons)}; not cleared")
        if not evid.exists():
            evid.mkdir()
            made_dir = True
        target = evid / f"{LOCK_NAME}.{rec['nonce']}.json"
        try:
            _rename_handle(h, target)
        except WinCallError as e:
            raise LockError(f"could not move the stale lock ({e}); not cleared") from None
        made_dir = False                                    # the folder now holds evidence
        if _read_all(h) != raw:
            raise LockError("stale lock changed during recovery; evidence kept, not cleared")
    finally:
        _close(h)
        if made_dir:
            try:
                evid.rmdir()
            except OSError:
                pass
    evidence = {"evidence": f"{EVIDENCE_DIR}/{target.name}",
                "raw_sha256": hashlib.sha256(raw).hexdigest(), "old_record": rec,
                "reasons": reasons, "cleared_utc": _now(), "cleared_by_pid": os.getpid(),
                "cleared_by_host": socket.gethostname(), "command": operator_command}
    sidecar = evid / f"{LOCK_NAME}.{rec['nonce']}.cleared.json"
    with open(sidecar, "x", encoding="utf-8") as f:            # never overwrites
        json.dump(evidence, f, indent=2, sort_keys=True)
        f.write("\n")
    return evidence
