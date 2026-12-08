# Computing environment

| Component | Version or setting |
|---|---|
| GPU | NVIDIA RTX A4500, 20 GB, driver 597.30 |
| CPU | Intel Xeon w3-2435, 8 cores |
| Memory | 32 GB installed |
| Operating system | Windows 11 Pro |
| Python | 3.14.5 |
| PyTorch | 2.10.0+cu128 (CUDA 12.8 runtime, cuDNN 9.10.2) |
| NumPy | 2.5.2 |
| SciPy | 1.18.1 (statistical tests) |
| Figures | matplotlib 3.11.2 with NumPy 2.5.5 in a separate figure environment (`requirements-figures.txt`) |

Where the versions come from:

- **Per-run records:** every confirmatory run recorded the GPU name, the code commit, the source snapshot hash and
  the freeze hashes.
- **Software versions:** these were read from the single virtual environment used for all runs. No package in it was
  installed or updated after 20 November 2026, before the confirmatory stage.

## Deterministic execution (`src/env.py`, `src/__init__.py`)

- `torch.use_deterministic_algorithms(True)`
- `torch.backends.cudnn.benchmark = False`, `torch.backends.cudnn.deterministic = True`
- `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`
- `torch.set_float32_matmul_precision("highest")`
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`; importing `src` sets it before torch initializes CUDA, so scripts import `src`
  first.

## Random streams (`src/seeding.py`)

- **Seed derivation:** every random draw uses its own stream, whose seed is derived from the SHA-256 of
  (scheme, configuration seed, purpose, integer indices).
- **Purposes:** model initialization, partitioning, held-out split, departing-client selection, minibatch order and
  the initialization of the retraining replicates.

## GPU sharing

- **Confirmatory study:** three worker processes shared the GPU, and briefly four (`docs/PROVENANCE.md`). The
  recorded durations of the confirmatory runs are therefore not runtime measurements.
- **Runtime measurements:** runtime comes only from the exclusive-GPU timing runs in `outputs/n2/timing_*`. Their GPU
  process lists contain only the benchmark process.
