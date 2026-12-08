"""Deterministic execution settings and environment reporting (correction C7, decision D6).

Usage:  python -m src.env            -> prints the report, writes outputs/env.json
In every training entry point, call configure_determinism() before building models.
"""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REQUIRED_CUBLAS = ":4096:8"


def configure_determinism():
    """Switch torch to deterministic kernels and exact float32 math.

    Raises if CUBLAS_WORKSPACE_CONFIG was not set before torch was imported.
    """
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is not set; import `src` before torch")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # TF32 off: full float32 precision, so results do not depend on TF32 support.
    torch.set_float32_matmul_precision("highest")
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    except AttributeError:  # attribute layout may change in future releases
        pass


def _nvidia_smi():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or out.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def determinism_probe(device):
    """Five SGD steps on fixed random data, twice. Returns (identical, sha256)."""
    import hashlib

    import torch
    import torch.nn.functional as F

    from src.model import CNN3

    def run():
        g = torch.Generator().manual_seed(0)
        torch.manual_seed(0)
        model = CNN3().to(device)
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        x = torch.randn(64, 3, 32, 32, generator=g).to(device)
        y = torch.randint(0, 10, (64,), generator=g).to(device)
        for _ in range(5):
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        h = hashlib.sha256()
        for k, v in sorted(model.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    a, b = run(), run()
    return a == b, a


def environment_report():
    import numpy as np
    import torch

    rep = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "nvidia_smi": _nvidia_smi(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if rep["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        rep["gpu"] = torch.cuda.get_device_name(0)
        rep["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        rep["gpu_memory_gib"] = round(props.total_memory / 2**30, 1)
    return rep


def main():
    configure_determinism()
    rep = environment_report()
    ok = True
    for dev in ["cpu"] + (["cuda"] if rep["cuda_available"] else []):
        same, digest = determinism_probe(dev)
        rep[f"determinism_probe_{dev}"] = {"identical": same, "sha256": digest}
        ok &= same
    out = Path("outputs") / "env.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    print("ENV CHECK", "PASSED" if ok and rep["cuda_available"] else "FAILED", "->", out)
    sys.exit(0 if ok and rep["cuda_available"] else 1)


if __name__ == "__main__":
    main()
