"""Project package.

Importing any `src.*` module imports this file first, so the cuBLAS workspace setting
below is in place before torch initializes CUDA. It is required for deterministic
cuBLAS once torch.use_deterministic_algorithms(True) is on (decision D6).
Scripts must import from `src` before importing torch themselves.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
