# Results data: stages, files and data dictionary

This file describes every result file of the release, the experimental stage it belongs to and how it can be checked.
All result data are plain text (CSV, JSON, JSON Lines, Markdown or logs). Model checkpoints are not released; the
SHA-256 of every saved model is recorded in the run records instead. Datasets are not redistributed
(`docs/DATA.md`).

`data/stage_manifest.csv` lists every file added in releases v1.1.0 and v1.1.1 with its stage, experiment, origin, size and
SHA-256, and whether a workstation path was redacted. The confirmatory files of v1.0.0 are listed in
`release_manifest.json`.

## 1. Experimental stages

| Stage | Purpose | Seeds and datasets | Used in the manuscript as | Location |
|---|---|---|---|---|
| **Confirmatory** | frozen test of MTC-CFU-KD (protocol `n2/N2_CONFIRM_PROTOCOL.md`, frozen at `n2-freeze-v1`) | 44 configurations, seeds 811 to 854: CIFAR-10 and CIFAR-100 (12 each, α 0.1, 0.5, 1.0), Fashion-MNIST (10, α 0.05, 0.5), EMNIST Letters (10, α 0.1, 1.0) | **evidence** (Section 7, all hypothesis tests) | `outputs/n2c/c_*`, `results/confirmatory/`, `paper/` |
| **Development** | design of MTC-CFU-KD from N1: pilot, phase-3 factorial, CFU calibration, timing | 13 configurations: CIFAR-10 seeds 434, 435, 439, 440, 444 to 448; Fashion-MNIST 805, 806; EMNIST Letters 807, 808; smoke and timing seeds 809, 810 | design choices only (Sections 4.10 and 6.4); **not evidence** (effect sizes optimistic) | `outputs/n2/` (except `timing_*_2026-12-06*`), `data/development/` |
| **Prototype** | specification and evaluation of the initial prototype N1 and of the size estimators | N1 evaluation: CIFAR-10 seeds 431 to 440 (H-MTC), 441 to 454 (V1, V2), CIFAR-100 seeds 701 to 705 (V3); X100: CIFAR-100 seeds 711 to 730 | motivation for the estimator design (Section 5.5, Table 8); **not evidence** for MTC-CFU-KD | `outputs/n1/mtc_eval_*`, `val_eval_*`, `v3_eval_*`, `x100_*`, `data/prototype/` |
| **Prototype development** | N1 development runs and data pilots | CIFAR-10 development; CIFAR-100 seed 691; Fashion-MNIST seed 591 | not cited | `outputs/n1/mtc_dev_*`, `v3_pilot_*` |
| **Exploratory** | precursor stages and retired candidate methods (MCGR, MNSE, vEM) | CIFAR-10 seeds in the range 401 to 430 | not reported; kept for transparency | `outputs/n1/stage1_*`, `stage2_*`, `mcgr_prelim_*`, `mnse_dev_*`, `vem_*` |
| **Infrastructure** | smoke tests and interrupted runs | as named | no results used | `outputs/n2/SMOKE*`, `INTERRUPTED*`, `outputs/n2c/INCOMPLETE_*` |

The prototype and development stages overlap: nine CIFAR-10 development configurations reuse seeds of the N1
evaluation pool. No confirmatory seed was used before the confirmatory stage.

## 2. Confirmatory data (one directory per configuration)

`outputs/n2c/c_<dataset>_a<α>_s<seed>_<UTC start>/` contains:

| File | Content |
|---|---|
| `run.json` | dataset, α, seed, code commit, data and partition hashes, frozen-file hashes, departing client, environment |
| `evals.json` | evaluation of every model state (keys below) |
| `arms.json`, `<method>.json` | per-method records of the departing-client step: accuracies on D_u and V_u, κ̂, κ, the number of selected examples, a hash of the selected set, losses and timings |
| `signals.json` | per-round retained-training loss and update norm during MTC-CFU-KD recovery (inputs of the adaptive-stop rule) |
| `confidence_history.json` | the departing client's confidence history (logged rounds and summary) |
| `cost.json` | measured wall-clock time per method under the shared-GPU execution (not used as runtime evidence) |
| `failures.json` | safeguard failures recorded by the runner |
| `state_sha256.json` | SHA-256 of every saved model state |
| `DONE.json` | completion marker |

**Keys of `evals.json` (model states):**

| Key | Manuscript name |
|---|---|
| `M0` | original model after 100 FedAvg rounds |
| `A100`, `B100`, `C100` | exact retraining replicates A^(1), A^(2), A^(3) without the departing client (100 rounds) |
| `KD_T3`, `KD_T1`, `KD_T21`, `KD_TAS` | MTC-CFU-KD with 3, 1 and 21 rounds, and the adaptive-stop variant |
| `N1_T21`, `N1_T3`, `N1_T1` | prototype N1 with 21, 3 and 1 rounds |
| `RO_T3`, `RO_T1`, `RO_T20` | retained-only training with 3, 1 and 20 rounds |
| `CE_T3`, `CE_T1` | cross-entropy anchor in place of the distillation anchor |
| `NOA_T3`, `NOA_T1` | no anchor |
| `RND_T3`, `RND_T1` | random selection of κ examples |
| `KDk_T3`, `KDk_T1` | uncorrected size κ̂ instead of the damped κ |
| `CFU_c01`, `CFU_c12` | CFU, selected setting and sensitivity setting |
| `PGA_r0`, `PGA_r20` | PGA without and with 20 recovery rounds |
| `FedOSD`, `FedMemPrune` | adapted FedOSD* and FedMemPrune* |
| `_sets` | sizes of the evaluation subsets |

**Metrics of each state (accuracies are fractions in [0, 1]):**

| Field | Definition |
|---|---|
| `u_train` | accuracy on the departing client's training data D_u (forgetting metric; g = u_train − u_train(A100)) |
| `u_val` | accuracy on the departing client's held-out data V_u |
| `r_train`, `r_val` | accuracy on the retained clients' training and held-out data |
| `test` | accuracy on the official test set |
| `unseen` | accuracy on retained held-out examples class-matched to D_u |
| `typ`, `typA` | accuracy on examples of D_u that M0 and the retraining reference(s) classify correctly |
| `mem`, `memA`, `amb` | accuracy on examples of D_u that M0 classifies correctly but the reference(s) do not, or only one does |
| `mia_auc` | membership-inference AUC (loss-based attack, D_u members against V_u non-members); 0.5 = no separation |
| `Gamma`, `Gamma_SE`, `Gamma_z` | N1 evaluation statistic (kept from the frozen evaluator; not used in the manuscript) |

**`results/confirmatory/conf_rows.csv`** (one row per configuration and method, produced by `n2.conf_analysis`):

| Column | Definition |
|---|---|
| `seed`, `dataset`, `alpha`, `arm` | configuration and method (`arm` uses the keys above) |
| `g`, `absg` | signed and absolute accuracy gap to A100 on D_u |
| `dr_val`, `dtest` | difference to A100 in retained held-out and test accuracy |
| `unseen_vs_A`, `u_val_vs_A` | difference to A100 in `unseen` and `u_val` |
| `s1` | failed M0-referenced checks (protocol safeguard S1; semicolon-separated) |
| `s2`, `s2_alpha_tau` | failed retraining-relative checks (S2) with tolerances pooled by dataset, and by dataset and α |
| `mia_auc`, `mia_dist_A100` | attack AUC and its absolute distance to the AUC of A100 |
| `typA`, `memA` | as in `evals.json` |

`results/confirmatory/conf_results.json` holds every frozen test, the tolerances τ and all descriptive summaries.
`paper/tables/supplementary_statistical_tests.csv` lists all 26 frozen tests and the H5 rule.

## 3. Manuscript tables and figures

| Item | Machine-readable source |
|---|---|
| Tables 9 to 19 (as typeset) | `paper/tables/manuscript_tables/table_NN_<name>.csv`, captions in `index.json` |
| Every number of Sections 6 and 7 | `paper/tables/results_numbers_v2.json` (from `make_results_tables_v2.py`) |
| Table 16 (S2 failures) | `paper/tables/s2_failure_details.csv` |
| Table 18 (runtime) | `paper/tables/timing_detail.csv` and `outputs/n2/timing_*_2026-12-06*/timings.json` |
| Figures 2 to 8 | `paper/figures/fig*.csv` (data), `.png` and `.pdf`, script `make_results_figures_v2.py` |

Figure 1 is the algorithm flowchart and Tables 1 to 8 are not experimental.

## 4. Prototype data

- **Raw run outputs:** `outputs/n1/<experiment>_s<seed>_<UTC>/` hold the evaluation JSON files of each configuration
  (same metric names as above, produced by the frozen N1 evaluator), ledgers and run records.
- **Summaries of the N1 evaluation:** `data/prototype/validation_summary/` contains
  - `algorithm_cells_long.csv`, with one row per configuration, method and state, and safeguard columns
    `pass_*`/`viol_*`;
  - `estimator_cells.csv`, with the size estimators against the retraining-based target;
  - `statistics.csv`, the tests of the prototype protocols;
  - `trajectories_independent.csv`;
  - `provenance_register.csv`, which maps each row to its run directory and hashes;
  - `environment.json`.

  These were produced on 30 November 2026 by validation scripts outside this repository and are released as
  records.
- **X100 summaries:** `data/prototype/x100/data/` contains the per-configuration tables (`x100_cells_long.csv`,
  `x100_estimators.csv`, `x100_trajectories.csv`), the tests (`x100_statistics.csv`) and the descriptive tables. The
  test `X-H4` gives the estimator comparison cited in Section 5.5:
  - mean absolute error 393.6 (κ̂) against 284.9 (κ_DC) examples;
  - κ̂ underestimates the target in 19 of 20 configurations, and κ_DC in 0 of 20;
  - one-sided sign test p = 0.058.

  `data/prototype/x100/scripts/x100_statistics.py` regenerates all of these tables.
- **Partitions:** `n1/partitions_mtc`, `partitions_val`, `partitions_v3` and `partitions_x100` hold the partition
  manifests, locked in `n1/*_partition_lock.json`.

## 5. Development data

- **Raw run outputs:** `outputs/n2/`, organized by experiment:
  - `pilot_s*`: the nine CIFAR-10 pilot configurations;
  - `p3_*`, `p3x_*`, `p3r_*`, `p3ro_*`: phase-3 factorial, supplementary, repair and retained-only trajectory runs;
  - `cell_*`: Fashion-MNIST and EMNIST development configurations;
  - `cfu_s*`: CFU calibration grid;
  - `timing_*_2026-12-05*`: component benchmark, not used in the manuscript;
  - queue scripts and logs.
- **Summaries:**
  - `data/development/phase3/p3_rows.csv`: one row per configuration, arm and budget, with `g`, `tow`, safeguards,
    `transfers` and timing;
  - `p3_sensitivity.md`: the source of the damping effect of −0.0005 cited in Section 4.10;
  - `data/development/pilot/`;
  - `data/development/cfu_study/cfu_study.md`: the selection of CFU setting c01 by the pre-declared rule;
  - `data/development/key_tables/` and `data/development/figure_data/`: the development figures, data only.

## 6. Reproducing without retraining

```
python tools/verify_release.py      # confirmatory: hashes, statistics, every number of Sections 6 and 7 (7 checks)
python tools/verify_prestudy.py     # prototype and development summaries from the raw outputs (4 checks)
```

Neither command needs a GPU or the datasets. `docs/REPRODUCTION.md` gives the commands that regenerate the tables and
figures and that rerun training.

## 7. Units and conventions

- **Accuracies** are fractions. **Differences** are reported as method minus reference.
- **Gap direction:** a negative paired difference in |g| favours MTC-CFU-KD.
- **Times** are in seconds of wall-clock time. **Model sizes** are in bytes of float32 parameters, and 1 MB = 10⁶
  bytes.
- **Transfers** count model uploads and downloads (Eq. (30) of the manuscript).
- **Timestamps:** directory names carry the UTC start time.
- **Redacted paths:** the string `<USER_HOME>` replaces the workstation's home directory in redacted files.
