# Compared methods: implementation status and settings

No official implementation was used for any baseline. All methods share one training recipe:

- FedAvg with ten clients and full participation;
- one local epoch of SGD per round, with learning rate 0.01, momentum 0.9 and batch size 64;
- no weight decay;
- the optimizer state reset in every round.

The results therefore describe these implementations in this recipe. They are not reproductions of published
numbers and do not rank the published methods in general.

| Method | Status | Code | Settings | Rounds after the request |
|---|---|---|---|---|
| MTC-CFU-KD | proposed, frozen | `n2/mtc2.py`, `n1/mtc_cfu.py`, `n1/mtc_dc.py` | T = 3, β = 1, I = 400, η_u = 10⁻³, μ = 0.9, B = 64 + 64 | 3 |
| MTC-CFU-KD, 1 round / adaptive stop | secondary variants | same | adaptive stop: first round t ≥ 6 at which the running minimum of the retained training loss improved by less than 5% over the last three rounds, otherwise 21 (`n2/phase3_analysis.py`, `stop_as`) | 1 / 6 to 21 |
| N1 | initial prototype, frozen | `n1/mtc_cfu.py` | uncorrected size, cross-entropy preservation | 21 |
| CFU | **reconstructed** from Jiang et al. (IEEE TPAMI, 2026) | `src/cfu_*.py`, `src/contrastive.py`, `src/calibrate.py`, `src/dfkd.py`, `configs/cfu_dev.json` | γ = 0.2, learning rate 0.001, 50 steps (selected before the freeze, see below) | 20 |
| CFU, sensitivity setting | reconstructed | same | γ = 0.8, learning rate 0.01, 500 steps (largest values of the grid) | 20 |
| PGA | **reimplemented** from Halimi et al. (arXiv:2207.05521) and the authors' notebook | `n1/pga.py` | κ* = 2; evaluated without recovery and after 20 retained-only rounds | 1 / 1 + 20 |
| FedOSD* | **adapted** from Pan et al. (AAAI 2025) | `n1/recovery_baselines.py` (`fedosd_style`) | starts from the PGA output; in each of 20 retained-only rounds, removes the component of the aggregated update that points back to M0 (all layers) | 1 + 20 |
| FedMemPrune* | **adapted** from Wei et al. (KDD 2026) | `n1/recovery_baselines.py` (`MEMPRUNE_STYLE`) | resets the 40% of parameters with the smallest gradient saliency on retained data to a fresh initialization, then 20 retained-only rounds | 20 |
| Retained-only training | matched-budget control | `rc1/trajectories.py` | FedAvg of the retained clients from M0 | 1, 3, 20 |
| Exact retraining | reference | `rc1/trajectories.py` | 100 rounds on the retained clients; replicate A(1) from the initialization of M0, A(2) and A(3) from distinct initializations and minibatch orders | 100 |

## CFU reconstruction and selection rule

- **Code availability:** neither version of the CFU publication links to code, and a search on 4 December 2026
  found no public repository.
- **Unspecified settings:** settings that the publication leaves open, such as the local optimizer, follow the
  shared recipe.
- **Candidates:** before the freeze, twelve grid settings (γ ∈ {0.2, 0.5, 0.8}, learning rate ∈ {0.001, 0.01},
  steps ∈ {50, 500}) and several documented departures from the publication were compared on nine CIFAR-10
  development configurations.
- **Rule declared in advance:**
  1. exclude settings that failed more verification checks than the least perturbing setting
     (γ = 0.2, learning rate 0.001, 50 steps);
  2. select the setting with the highest median trade-off score ToW (Eq. 35 of the CFU paper, computed relative to
     retraining);
  3. order settings within 0.005 of the best score by their number of departures from the publication.
- **Outcome:** the rule selected the least perturbing setting.
- **Sensitivity setting:** the grid setting with the largest value of all three hyperparameters applies the
  strongest unlearning pressure. It was evaluated as a sensitivity check; stronger pressure is not better overall
  performance.
- **Scope:** CIFAR-100 results for CFU extend its evaluation, because the publication did not evaluate CIFAR-100.

## Differences from the publications

- **PGA:**
  - the reference model is the training-size-weighted mean of the retained clients' models, whereas the paper and
    code use the unweighted mean;
  - the stopping radius is κ* = 2 times the initial distance;
  - gradient clipping at norm 5 and the projection radius follow the authors' notebook (see `n1/pga.py`).
- **FedOSD\*:**
  - the unlearning loss of FedOSD is not used; the PGA output is the starting point;
  - the orthogonal projection is applied to the aggregate over all layers;
  - the complete published method is therefore not evaluated.
- **FedMemPrune\*:**
  - the fraction of 40% is the value the publication reports for non-IID CIFAR-10;
  - the publication's optimizer (Adam, learning rate 10⁻⁴, three local epochs, 30 rounds) was replaced by the shared
    recipe and 20 rounds for comparability.
