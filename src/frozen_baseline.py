"""Frozen-baseline guard for F10 (F10.0).

    python -m src.frozen_baseline write --base <40-hex commit> --run <accepted run dir> ... \
        --out spec/f10_frozen_baseline.json
    python -m src.frozen_baseline check [--baseline spec/f10_frozen_baseline.json]

`write` records, at the verified master commit:
  tracked    every file tracked at that commit, with its git blob ID (`git ls-tree -r`).
             The working copy must equal the commit (checked with `git hash-object`,
             which applies the repository's line-ending rules, so CRLF checkouts compare
             correctly).
  artifacts  every file inside the accepted run folders named with --run (outputs are
             git-ignored), with SHA-256 of the raw bytes and the size. A folder holding a
             run.lock is refused (it may be live).
`check` recomputes both and reports every missing, changed or added file. New files
elsewhere in the repository are allowed: F10 only adds files.

Nothing here parses a manifest, loads a checkpoint, or uses any seed. Partition
manifests are not covered; `python -m src.check_manifests` already guards them.
"""

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = Path("spec/f10_frozen_baseline.json")
SCHEMA = 1
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class BaselineError(RuntimeError):
    pass


def _git(args, root, stdin=None):
    try:
        proc = subprocess.run(["git", *args], cwd=root, input=stdin, capture_output=True,
                              text=True, encoding="utf-8", timeout=300)
    except FileNotFoundError as exc:
        raise BaselineError("git is not available on PATH") from exc
    if proc.returncode != 0:
        raise BaselineError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def tracked_at(commit, root):
    """{posix path: blob id} of every blob tracked at `commit`."""
    out = _git(["ls-tree", "-r", "--full-tree", "-z", commit], root)
    files = {}
    for entry in filter(None, out.split("\0")):
        meta, path = entry.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind == "blob":
            files[path] = blob
    return files


def working_blobs(paths, root):
    """{path: blob id of the working copy, or None if missing} (git line-ending rules)."""
    present = [p for p in paths if (Path(root) / p).is_file()]
    result = {p: None for p in paths}
    if present:
        out = _git(["hash-object", "--stdin-paths"], root, stdin="\n".join(present) + "\n")
        for path, blob in zip(present, out.split()):
            result[path] = blob
    return result


def _rel(path, root):
    p = Path(path)
    p = p if p.is_absolute() else Path(root) / p
    try:
        return p.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError as exc:
        raise BaselineError(f"{path} is outside the repository") from exc


def artifact_files(run_dir, root):
    """{posix path: (sha256, bytes)} of every file under an accepted run folder."""
    rel = _rel(run_dir, root)
    base = Path(root) / rel
    if not base.is_dir():
        raise BaselineError(f"run folder {rel} does not exist")
    files = {}
    for p in sorted(base.rglob("*")):
        if p.is_file():
            files[p.relative_to(Path(root)).as_posix()] = (_sha256_file(p), p.stat().st_size)
    return rel, files


def write_baseline(base, runs, out, root=PROJECT_ROOT):
    root = Path(root)
    if not HEX40.match(base or ""):
        raise BaselineError("--base must be a full 40-character commit id")
    head = _git(["rev-parse", "HEAD"], root).strip()
    if head != base:
        raise BaselineError(f"HEAD is {head}, not the verified base {base}")
    out_path = Path(out) if Path(out).is_absolute() else root / out
    if out_path.exists():
        raise BaselineError(f"{out} already exists; refusing to overwrite a baseline")
    if not runs:
        raise BaselineError("name at least one accepted run folder with --run")

    tracked = tracked_at(base, root)
    work = working_blobs(sorted(tracked), root)
    changed = sorted(p for p, blob in tracked.items() if work[p] != blob)
    if changed:
        raise BaselineError("working copy differs from the base commit: " + ", ".join(changed))

    roots, artifacts = [], {}
    for run in runs:
        rel, files = artifact_files(run, root)
        if any(Path(f).name == "run.lock" for f in files):
            raise BaselineError(f"{rel} holds a run.lock; refusing a possibly live run")
        if not files:
            raise BaselineError(f"{rel} is empty")
        if rel in roots:
            raise BaselineError(f"{rel} named twice")
        roots.append(rel)
        artifacts.update(files)

    record = {
        "schema": SCHEMA,
        "purpose": "F10 frozen baseline: accepted FedAvg code, configs, decisions and runs",
        "base_commit": base,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tracked": [{"path": p, "blob": tracked[p]} for p in sorted(tracked)],
        "artifact_roots": roots,
        "artifacts": [{"path": p, "sha256": artifacts[p][0], "bytes": artifacts[p][1]}
                      for p in sorted(artifacts)],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                   newline="\n")
    tmp.replace(out_path)
    return record


def load_baseline(path=BASELINE_PATH, root=PROJECT_ROOT):
    p = Path(path) if Path(path).is_absolute() else Path(root) / path
    record = json.loads(p.read_text(encoding="utf-8"))
    problems = []
    if record.get("schema") != SCHEMA:
        problems.append("schema")
    if not HEX40.match(str(record.get("base_commit", ""))):
        problems.append("base_commit")
    for item in record.get("tracked", []):
        if sorted(item) != ["blob", "path"] or not HEX40.match(item["blob"]):
            problems.append(f"tracked entry {item!r}")
    for item in record.get("artifacts", []):
        if sorted(item) != ["bytes", "path", "sha256"] or not HEX64.match(item["sha256"]):
            problems.append(f"artifact entry {item!r}")
    if not record.get("tracked") or not record.get("artifact_roots"):
        problems.append("tracked or artifact_roots empty")
    if problems:
        raise BaselineError("malformed baseline: " + "; ".join(problems))
    return record


def check_baseline(record, root=PROJECT_ROOT):
    """Return a sorted list of problems (empty = everything unchanged)."""
    root = Path(root)
    problems = []
    expected = {i["path"]: i["blob"] for i in record["tracked"]}
    work = working_blobs(sorted(expected), root)
    for path, blob in sorted(expected.items()):
        if work[path] is None:
            problems.append(f"MISSING tracked {path}")
        elif work[path] != blob:
            problems.append(f"CHANGED tracked {path}")

    want = {i["path"]: (i["sha256"], i["bytes"]) for i in record["artifacts"]}
    seen = {}
    for rel in record["artifact_roots"]:
        base = root / rel
        if not base.is_dir():
            problems.append(f"MISSING run folder {rel}")
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                seen[p.relative_to(root).as_posix()] = p
    for path, (digest, size) in sorted(want.items()):
        p = seen.get(path)
        if p is None:
            problems.append(f"MISSING artifact {path}")
        elif p.stat().st_size != size or _sha256_file(p) != digest:
            problems.append(f"CHANGED artifact {path}")
    for path in sorted(set(seen) - set(want)):
        problems.append(f"ADDED artifact {path}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--base", required=True)
    w.add_argument("--run", action="append", default=[])
    w.add_argument("--out", default=str(BASELINE_PATH))
    c = sub.add_parser("check")
    c.add_argument("--baseline", default=str(BASELINE_PATH))
    args = parser.parse_args()
    if args.cmd == "write":
        rec = write_baseline(args.base, args.run, args.out)
        print(f"base_commit     {rec['base_commit']}")
        print(f"tracked files   {len(rec['tracked'])}")
        print(f"artifact roots  {len(rec['artifact_roots'])}")
        print(f"artifact files  {len(rec['artifacts'])}")
        print(f"written         {args.out}")
    else:
        rec = load_baseline(args.baseline)
        problems = check_baseline(rec)
        for line in problems:
            print(line)
        print(f"tracked {len(rec['tracked'])}, artifacts {len(rec['artifacts'])}, "
              f"problems {len(problems)}")
        if problems:
            raise SystemExit(1)
        print("FROZEN BASELINE CHECK PASSED")


if __name__ == "__main__":
    main()
