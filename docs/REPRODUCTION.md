# Reproduction guide

Run all commands from the repository root, with the environment of `requirements.txt` active.

## Level 1: verify the released results (validated for this release)

```
python tools/verify_release.py
```

This checks the frozen hashes and the module imports, and recomputes all statistics and manuscript numbers from the
44 released per-configuration result files. Expected output: seven `[PASS]` lines.

## Level 1b: verify the prototype and development summaries (validated for release v1.1.1)

```
python tools/verify_prestudy.py
```

Reruns the X100 statistics, the development phase-3 analysis, the development sensitivity tables and the CFU
calibration study on the released raw outputs, and compares each with the released summary. The phase-3 timing
columns are excluded, because they pool all timing runs present (see the script's docstring).

## Level 2: regenerate the analysis, tables and figures (validated for this release)

```
python -m n2.conf_analysis out/analysis
python paper/tables/make_results_tables_v2.py results/confirmatory outputs/n2c outputs/n2 paper/tables/confirm_partition_lock_ba87ed3.json out/tables
python paper/figures/make_results_figures_v2.py results/confirmatory outputs/n2 out/figures
```

The third command needs `requirements-figures.txt`. The outputs equal the released files in `results/confirmatory/`,
`paper/tables/` and the CSV data in `paper/figures/`.

## Level 3: rerun confirmatory configurations (not executed during release validation)

1. Prepare the datasets and set the dataset directories as described in `docs/DATA.md`.
2. Commit the repository so that the working tree of `n2/` is clean. The runner refuses to start otherwise, and it
   also refuses if any frozen file differs from `n2/FREEZE.json`.
3. Rerun the configurations:
   - one configuration: `python -m n2.confirm run <seed>` with a seed from 811 to 854;
   - all of them: `sh outputs/n2c/queue_confirm.sh`, which ran three workers on one GPU. Edit its `cd` line and its
     interpreter path `P` for your machine first.
4. Each run writes `outputs/n2c/c_<dataset>_a<alpha>_s<seed>_<UTC time>/` with model checkpoints and the JSON files
   released here.
5. Recompute the statistics with Level 2.

Each configuration trains M0 for 100 rounds, every unlearning method and three retraining replicates of 100 rounds.
In the original study, with three configurations sharing the GPU, one configuration took 43 to 124 minutes.
Deterministic settings make reruns on the same hardware and software reproducible. Results on other GPUs, drivers or
library versions may differ numerically.

## Level 4: timing benchmark (not executed during release validation)

```
python -m n2.timing_bench c10 434 3
python -m n2.timing_bench cell <completed configuration directory> 3
```

The manuscript's timings come from four runs on 6 December 2026, after the confirmatory study, with no other job on
the GPU. The four runs used these configurations:

- CIFAR-10: development seed 434;
- CIFAR-100: development configuration 809, regenerated with `python -m n2.confirm smoke 809`;
- Fashion-MNIST: development configuration 805;
- EMNIST Letters: development configuration 807.

The `cell` form needs a completed configuration directory including model checkpoints, which are not released.
Regenerate it first. The CIFAR-10 form also needs development results of the N1 evaluation that are not part of this
release. The released records are in `outputs/n2/timing_*`, and `outputs/n2c/queue_timing.sh` shows the original
sequence.
