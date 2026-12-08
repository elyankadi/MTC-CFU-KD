# MTC-CFU-KD: reproducibility release

This repository contains the code, frozen protocol, per-configuration results and analysis scripts for the manuscript
*MTC-CFU-KD: Efficient Memorization-Targeted Counterfactual Federated Unlearning with Knowledge Distillation under
Data Heterogeneity* (Al Kadi, Darwich and Watfa; under review). Use it to inspect the frozen implementation, verify
the reported statistics from the released per-configuration results, regenerate the figures and tables of Sections
6 and 7, and rerun individual configurations.

## 1. Research problem

In federated learning, a client that leaves the federation may ask for its training data to be removed from the
global model. Exact retraining without the client is the reference result, but it costs as many federated rounds as
the original training. MTC-CFU-KD removes one client's contribution with a short federated procedure. The study asks
how close this procedure gets to exact retraining, and at what cost in utility, communication and computation.

## 2. Algorithm in brief

MTC-CFU-KD (frozen as tag `n2-freeze-v1`) runs in five steps:

1. During training, every client keeps a running confidence history for its own examples over the logged rounds
   5, 10, …, 100.
2. At a removal request, the departing client estimates a forget-subset size κ as the rounded mean of an uncorrected
   estimate and a bias-corrected estimate.
3. It selects the κ correctly classified examples with the weakest confidence history.
4. It trains on counterfactual labels with a knowledge-distillation anchor to the pre-request model M0
   (β = 1, 400 iterations, learning rate 10⁻³, momentum 0.9, batches of 64 + 64), in one federated round with the
   other clients.
5. The retained clients then run two recovery rounds.

T = 3 federated rounds follow the request in total. The full specification is `n2/N2_SPEC.md`, and the
confirmatory protocol is `n2/N2_CONFIRM_PROTOCOL.md`.

## 3. Frozen release and provenance

- **Freeze commit:** the algorithm, runner, evaluation and configuration files (24 files) were frozen in the private
  development repository at commit `cea11f57fe8b0e2b56688c180c2e11d47ba309bf` (tag `n2-freeze-v1`,
  2026-12-05 22:00:36 UTC).
- **Recorded hashes:** their SHA-256 hashes are in `n2/FREEZE.json`.
- **This release:** the code is copied byte for byte from the development repository at commit
  `8cc10ce` (see `release_manifest.json`), with one exception: `rc1/integrity.py`, which is not frozen, reads the
  data location from the repository root instead of an absolute path of the original workstation
  (`docs/PROVENANCE.md`). The frozen files are identical to the freeze, which `tools/verify_release.py` checks.
- **Development history:** this public repository starts a new history. The development history is not published
  because it contains personal and internal material. `docs/PROVENANCE.md` explains the mapping.
- **Releases:**
  - `v1.0.0-manuscript` contains the confirmatory study.
  - `v1.1.1` adds the prototype, development and exploratory result data, the data dictionary, the manuscript
    tables as CSV and `tools/verify_prestudy.py`. Its code, frozen files and confirmatory results are unchanged.
  - The manuscript cites `v1.1.1`.
  - `v1.1.0` is incomplete and superseded: its `data/` folder was excluded by an ignore rule.

## 4. Repository layout

| Path | Content |
|---|---|
| `src/`, `rc1/`, `n1/`, `n2/` | Python code (federated training, retraining, N1 prototype, MTC-CFU-KD, baselines, evaluation, analysis); byte-identical to the development repository except `rc1/integrity.py` (portable data path) |
| `configs/` | Federated training, retraining and CFU configuration files |
| `n2/FREEZE.json` | SHA-256 of the 24 frozen files |
| `n2/N2_SPEC.md`, `n2/N2_CONFIRM_PROTOCOL.md` | Frozen algorithm specification and confirmatory protocol (internal, not publicly preregistered) |
| `n2/confirm.py` | Confirmatory runner; contains the seed table (seeds 811 to 854) |
| `n2/partition_lock.json`, `n2/partitions/` | Locked Dirichlet partition manifests with SHA-256 (44 confirmatory configurations plus development configurations 805 to 810) |
| `n2/data_lock.json`, `n1/v3_data_lock.json` | SHA-256 of the prepared dataset files; the `dir` fields must be set locally (`docs/DATA.md`) |
| `outputs/n2c/c_*` | Per-configuration result files of the 44 admitted confirmatory configurations (metrics, selected sizes, signals, hashes of the saved models; no checkpoints) |
| `outputs/n2c/INCOMPLETE_*`, `progress_log.txt`, `*.sh` | Records of the failed and void attempts and the execution queue |
| `outputs/n2/timing_*_2026-12-06*` | The four exclusive-GPU timing runs used in the manuscript |
| `outputs/n2/` (other) | Development-stage raw outputs (pilot, phase 3, CFU calibration, Fashion-MNIST and EMNIST development configurations, 5 December component benchmark) |
| `outputs/n1/` | Prototype-stage raw outputs (N1 evaluation, X100 study) and exploratory precursor runs |
| `n1/partitions_*`, `n1/*_partition_lock.json` | Partition manifests and locks of the prototype stage |
| `data/` | Data dictionary (`data/README.md`), stage manifest, prototype and development summary tables |
| `paper/tables/manuscript_tables/` | Tables 9 to 19 of the manuscript as CSV |
| `results/confirmatory/` | Output of the frozen analysis `n2.conf_analysis` (`conf_results.json`, `conf_rows.csv`, `conf_tables.md`) |
| `paper/tables/` | Extraction of every manuscript number (`make_results_tables_v2.py`, `results_numbers_v2.json`), the supplementary table of all frozen statistical tests, the S2 failure details and the timing details |
| `paper/figures/` | Figures 2 to 8 (PNG and PDF), their source data (CSV) and the generating script |
| `tools/verify_release.py` | Verification of hashes, imports and recomputation of all statistics |
| `tools/verify_prestudy.py` | Recomputation of the prototype and development summaries from the raw outputs |
| `docs/` | Environment, data, reproduction, baselines, statistics, provenance and release notes |

## 5. Computing environment

The experiments ran on one workstation with:

- an NVIDIA RTX A4500 GPU (20 GB, driver 597.30);
- an Intel Xeon w3-2435 processor (8 cores);
- 32 GB of memory;
- Windows 11 Pro.

The software was Python 3.14.5, PyTorch 2.10.0 (CUDA 12.8, cuDNN 9.10.2), NumPy 2.5.2 and SciPy 1.18.1. Exact
versions are in `requirements.txt`, and the figures used matplotlib 3.11.2 (`requirements-figures.txt`).

All runs used deterministic execution:

- PyTorch deterministic algorithms;
- cuDNN autotuning off;
- TF32 off;
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, set by `src/__init__.py`.

See `docs/ENVIRONMENT.md` for details.

## 6. Installation

```
python -m venv .venv
.venv\Scripts\activate            (Windows; on Linux or macOS: source .venv/bin/activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-figures.txt      (only for regenerating figures)
```

Run every command from the repository root.

## 7. Verifying the release (no GPU, no datasets needed)

```
python tools/verify_release.py
```

This command:

- checks the 24 frozen files against `n2/FREEZE.json`;
- imports every module;
- reruns the frozen analysis on the 44 released per-configuration result files;
- recomputes every number used in Sections 6 and 7 of the manuscript.

Expected output: seven lines starting with `[PASS]`. This command was executed successfully for the release.

```
python tools/verify_prestudy.py
```

This command reruns the prototype and development analyses from the released raw outputs:
- the X100 statistics, including the estimator comparison cited in Section 5.5;
- the development phase-3 rows and sensitivity tables;
- the CFU calibration study.

It compares each result with the released summaries. Expected output: four `[PASS]` lines. The data and the
experimental stages are described in `data/README.md`.

## 8. Reproducing the statistics, tables and figures

```
python -m n2.conf_analysis <out_dir>
python paper/tables/make_results_tables_v2.py results/confirmatory outputs/n2c outputs/n2 paper/tables/confirm_partition_lock_ba87ed3.json <out_dir>
python paper/figures/make_results_figures_v2.py results/confirmatory outputs/n2 <out_dir>
```

- **First command:** writes `conf_results.json`, `conf_rows.csv` and `conf_tables.md`. These are identical to
  `results/confirmatory/`.
- **Second command:** writes the manuscript numbers, the supplementary test table, the S2 failure details and the
  timing details.
- **Third command:** writes Figures 2 to 8 and their data. The CSV data are identical to `paper/figures/`.

## 9. Datasets

CIFAR-10, CIFAR-100, Fashion-MNIST and EMNIST Letters are public datasets and are not redistributed here.
`docs/DATA.md` describes:

- where to download them;
- the preparation commands;
- the SHA-256 hashes that the code verifies before every run.

## 10. Rerunning a confirmatory configuration (GPU required)

```
python -m n2.confirm run 811
```

This runs one configuration with all methods and all references. In the confirmatory study, with up to three
configurations sharing the GPU, one configuration took 43 to 124 minutes (54.0 hours in total).

Requirements:

- the prepared datasets;
- the `dir` fields of the data locks set to their location;
- a clean git working tree for `n2/`, which the runner checks;
- `docs/REPRODUCTION.md` lists further prerequisites.

This command was **not** executed during the release validation. Bitwise identity of results on other hardware or
driver versions is not guaranteed.

## 11. Compared methods

- **Implementation status:** CFU is reconstructed from its publication, because no public code was found. PGA is
  reimplemented from its publication and the authors' public notebook. FedOSD* and FedMemPrune* are partial
  adaptations. None of them is an official implementation, and the results do not rank the published methods in
  general.
- **Details:** settings, adaptations and differences from the publications are in `docs/BASELINES.md`.

## 12. Main confirmatory results (44 configurations)

- **H1 supported.** MTC-CFU-KD (3 rounds) was non-inferior to the prototype N1 (21 rounds) in the absolute
  accuracy gap to exact retraining: median paired difference −0.0188, upper bound −0.0092, margin 0.01, Holm-adjusted
  p = 4.1 × 10⁻⁶.
- **H2 supported.** It was closer to retraining than retained-only training with three rounds: Holm-adjusted
  p = 4.7 × 10⁻¹⁰.
- **H4 not supported.** MTC-CFU-KD had 3 hard utility failures against 0 for N1, which exceeds the allowance of 2, so
  the overall primary success criterion was not met.
- **Fashion-MNIST:** the per-dataset hypotheses were not supported on Fashion-MNIST.
- **Distillation anchor:** the comparison of the distillation anchor with a cross-entropy anchor was not significant
  after Holm correction.

## 13. Limitations

- The results come from one workstation, ten clients, full participation, one departing client and small CNNs.
- The accuracy gap does not establish equivalence of models or certified unlearning.
- The membership-inference attack is one empirical probe, not a privacy guarantee.

## 14. Citation

See `CITATION.cff`. Cite release `v1.1.1` together with the article. The bibliographic entry will be updated once the manuscript is published.

## 15. License

- **Code:** all source code, configuration files and scripts are released under the MIT License (`LICENSE`).
- **Results and documentation:** the results, tables, figures and documentation are released under the Creative
  Commons Attribution 4.0 International License (`LICENSE-DATA`).
- **Third parties:** attributions are in `THIRD_PARTY_NOTICES.md`. The datasets are not redistributed and keep their
  own terms.
