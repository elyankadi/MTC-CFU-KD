# Data availability and preparation

None of the four datasets is redistributed in this repository. All are publicly available from their original
sources:

| Dataset | Source | Used split | Classes | Input |
|---|---|---|---|---|
| CIFAR-10 | https://www.cs.toronto.edu/~kriz/cifar.html (Python version) | official 50,000 train / 10,000 test | 10 | 3 × 32 × 32 |
| CIFAR-100 | same page (Python version, fine labels) | official 50,000 / 10,000 | 100 | 3 × 32 × 32 |
| Fashion-MNIST | https://github.com/zalandoresearch/fashion-mnist (also via torchvision) | official 60,000 / 10,000 | 10 | 1 × 28 × 28 |
| EMNIST Letters | https://www.nist.gov/itl/products-and-services/emnist-dataset (gzip archive) | official 124,800 / 20,800 | 26 (labels 1 to 26 mapped to 0 to 25) | 1 × 28 × 28, transposed to upright |

## Preparation commands

These are the commands used to produce the prepared files; they were not re-executed during the release validation.

| Data | Command | Location the code expects |
|---|---|---|
| CIFAR-10 | Extract `cifar-10-python.tar.gz` | `data/cifar-10-batches-py`, inside the directory named `VALIDATED_REPO` in `rc1/integrity.py` (an absolute path of the original workstation, see below) |
| CIFAR-100 | `python -m n1.v3_prepare <raw_root> <out_root>` | `<out_root>/cifar100-batches-py`; also writes `n1/v3_data_lock.json` |
| Fashion-MNIST (full, native) | `python -m n2.data_prep fmnist_full <raw_dir> <out_dir>` | written to `<out_dir>`; recorded in `n2/data_lock.json` |
| EMNIST Letters (full, native) | `python -m n2.data_prep emnist_full <raw_dir> <out_dir>` | written to `<out_dir>`; recorded in `n2/data_lock.json` |

`raw_root` and `raw_dir` hold the downloaded archives in the torchvision layout.

## Hashes and dataset directories

- **Hash checks:** `n2/data_lock.json` and `n1/v3_data_lock.json` record the SHA-256 of every raw archive and every
  prepared file. The code verifies these hashes before training and refuses to run on different data.
- **Redacted `dir` fields:** in this release, the `dir` field of each dataset is shown with the workstation's home
  directory replaced by `<USER_HOME>`. Set each `dir` to the location of your prepared files before running a
  configuration. `release_manifest.json` lists the SHA-256 of the original lock files.

## Absolute paths in the code

- **`rc1/integrity.py` (portable):** `VALIDATED_REPO`, the directory that holds `data/cifar-10-batches-py`, is the
  repository root by default. Set the environment variable `MTC_VALIDATED_REPO` to use another directory. In the
  development copy, this was an absolute path of the original workstation that resolved to the same directory.
- **Frozen files (unchanged):** two frozen files still contain absolute paths of the original workstation, and they
  are released unchanged so that the recorded hashes stay valid:
  - `n1/stage2.py`: development log and sealed-run directories;
  - `n1/mtc_eval.py`: a development trajectory directory.

  These paths are used only by development entry points that are not part of the confirmatory study.

## Partitioning procedure

The procedure is implemented in `src/partition.py` (generator) and applied to all four datasets through
`n2/adapter.py`.

1. **Dirichlet label skew:** for each class c, client shares q_c ~ Dir_K(α) with K = 10 are drawn, the class's
   shuffled indices are split by multinomial counts Mult(n_c, q_c), and the clients' indices are concatenated.
   - If any client receives fewer than 100 examples, the whole partition is redrawn from the same random stream.
   - The number of attempts is recorded in the manifest.
2. **Held-out split:** each client sets aside a class-stratified 10% held-out split V_k. The exact integer rule
   (round half up, largest remainder, at least one training example per class) is in the module docstring.
3. **Departing client:** the departing client is drawn uniformly over the ten clients.
   - Its share p_u = n_u / Σ_k n_k is recorded in the manifest.
4. **Random streams:** every random draw uses its own stream, derived from the SHA-256 of (configuration seed,
   purpose, indices) (`src/seeding.py`). The streams are `partition`, `val_split` and `leaver`.
5. **Manifests are the reference:** each manifest stores the indices and its own SHA-256, and is locked in a
   partition lock file.
   - NumPy samplers can change between versions, so the stored manifests, not regeneration, are the reference.
   - `src/partition.py` validates a manifest against the dataset labels.

**Seed lists:**

- **Confirmatory:** seeds 811 to 854. The seed table, with each seed's dataset and α, is in `n2/confirm.py` and
  `n2/N2_CONFIRM_PROTOCOL.md`.
- **Development and prototype:** their seeds are listed in `data/README.md`.

## Partitions

- **Released manifests:** the Dirichlet partitions of all 44 confirmatory configurations and of the development
  configurations 805 to 810 are released in `n2/partitions/`, with SHA-256 in `n2/partition_lock.json`.
- **What each manifest gives:** the training and held-out indices of every client and the departing client.
- **When they were made:** they were generated and locked after the freeze (commit `ba87ed3` of the development
  repository, which changed no frozen file).
- **Timing benchmark:** the CIFAR-10 development configuration (seed 434) comes from the earlier N1 evaluation pool;
  its manifest is released in `n1/partitions_mtc/` (since v1.1.0).
- **Prototype stage (since v1.1.0):** manifests of the N1 evaluation and the X100 study are in `n1/partitions_mtc`,
  `n1/partitions_val`, `n1/partitions_v3` and `n1/partitions_x100`, locked in `n1/*_partition_lock.json`.
