"""Purpose-specific seed derivation (correction C3).

Every random draw in the project comes from its own stream, identified by
(base seed, purpose, *parts). A stream's seed is the first 8 bytes of

    SHA-256( "vgfu-seed-v1|<base seed>|<purpose>|<part1>|<part2>|..." )

read as a little-endian unsigned integer and masked to 63 bits. This is identical on
every platform and Python version (unlike Python's hash()), and adding a new purpose
never changes an existing stream. Because draws depend only on (seed, purpose, round,
client), a run resumed from a checkpoint reproduces an uninterrupted run.

Registered purposes and their parts:
    partition     (alpha_code)                      class-wise Dirichlet allocation
    val_split     (alpha_code, client, class)       stratified validation selection
    leaver        (alpha_code)                      leaving-client choice
    init          ()                                theta_init, shared by pretraining and retraining
    batch_order   (round, client)                   per-round, per-client shuffling
Reserved for later stages (not used yet):
    marker_split, omega_ran, probe, bootstrap, generator
"""
import hashlib

import numpy as np

SEED_SCHEME = "vgfu-seed-v1"
PURPOSES = ("partition", "val_split", "leaver", "init", "batch_order",
            "marker_split", "omega_ran", "probe", "bootstrap", "generator")
_MASK_63 = (1 << 63) - 1


def derive_seed(seed: int, purpose: str, *parts: int) -> int:
    """Return a 63-bit seed for one stream. All arguments must be integers."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown seed purpose: {purpose!r}")
    values = (seed, *parts)
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values):
        raise TypeError("seed and parts must be integers (use alpha_code for alpha)")
    key = "|".join([SEED_SCHEME, str(int(seed)), purpose, *(str(int(p)) for p in parts)])
    digest = hashlib.sha256(key.encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") & _MASK_63


def numpy_rng(seed: int, purpose: str, *parts: int) -> np.random.Generator:
    """NumPy Generator (PCG64) for one stream."""
    return np.random.Generator(np.random.PCG64(derive_seed(seed, purpose, *parts)))


def torch_generator(seed: int, purpose: str, *parts: int):
    """CPU torch.Generator for one stream (CPU keeps draws identical across devices)."""
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(derive_seed(seed, purpose, *parts))
    return g


def alpha_code(alpha: float) -> int:
    """Integer code for a Dirichlet alpha: 1.0 -> 1000, 0.5 -> 500, 0.1 -> 100."""
    code = round(float(alpha) * 1000)
    if code <= 0 or abs(code - float(alpha) * 1000) > 1e-6:
        raise ValueError(f"alpha must be a positive multiple of 0.001, got {alpha}")
    return int(code)
