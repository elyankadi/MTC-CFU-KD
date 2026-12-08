# N2_CONFIRM_PROTOCOL — independent confirmatory evaluation of MTC-CFU-KD (v1)

- **Written and frozen before any confirmatory cell runs.** The UTC time and SHA-256 are recorded in `n2/FREEZE.json`. The user authorised freezing and launching on 5 Dec 2026.
- **Selection disclosure.** The budget T = 3 and the KD anchor were chosen **after** examining development results (docs 08–10; 13 development cells, several budgets, 8 + 3 arms). The development effect sizes are therefore optimistic. This study uses **only previously unused seeds** (811–854) and re-estimates every effect. No development cell counts as confirmation.

## 1. Arms (every cell; all from the same M0)

| Label | What | Budgets evaluated |
|---|---|---|
| KD | MTC-CFU-KD (frozen spec) | T = 3 (primary), T = 1, AS(0.05) stop round, T = 21 (descriptive) |
| N1 | frozen MTC-CFU (R1) | T = 21 (comparator); T = 1, 3 (descriptive) |
| KDk | KD with k̂ instead of k_mix | T = 1, 3 |
| CE | k_mix with N1's CE anchor (DMP) | T = 1, 3 |
| NOA | k_mix, no anchor (NOPRES_DMP) | T = 1, 3 |
| RND | KD with random selection (PKD_SRAND) | T = 1, 3 |
| RO | retained-only continuation | T = 1, 3, 20 |
| CFU | reconstructed CFU: **c01** = CFU-best (faithful, doc 04a rule, fixed before this study); **c12** = strongest in-grid setting (sensitivity) | 20 rounds |
| PGA | Halimi et al., N1 settings (κ* = 2, δ_P), r0 and r20 | – |
| FedOSD*, FedMemPrune* | N1 adaptations (20 rounds) | – |
| A100, B100, C100 | exact retraining, 3 replicas (initialisation and order variants) | reference / noise |

**Baseline labels:**
- CFU: our **faithful reconstruction** (no official code exists). CIFAR-100 results for CFU are **our extended benchmark**; the CFU paper did not evaluate CIFAR-100.
- PGA: our reimplementation (N1).
- FedOSD* and FedMemPrune*: **adaptations** (N1).
- No official implementation is used for any baseline.

## 2. Datasets, heterogeneity, seeds (frozen table in `n2/confirm.py`)

| Dataset | Model | α | Seeds | Cells |
|---|---|---|---|---|
| CIFAR-10 | CNN3 | 0.1 / 0.5 / 1.0 | 811–814 / 815–818 / 819–822 | 12 |
| CIFAR-100 | CNN3-100 | 0.1 / 0.5 / 1.0 | 823–826 / 827–830 / 831–834 | 12 |
| Fashion-MNIST (60k) | two-layer CNN | 0.05 (CFU paper) / 0.5 | 835–839 / 840–844 | 10 |
| EMNIST-letters | two-layer CNN | 0.1 (CFU paper) / 1.0 | 845–849 / 850–854 | 10 |

- **Total:** 44 cells. Partitions are generated and SHA-locked by `python -m n2.confirm make` after the freeze.
- **Execution order:** round-robin over (dataset, α), so partial results stay balanced.
- **Sample size.** Development paired SD of Δ|g| (KD-3R − N1@T21) = 0.026, median −0.012 (13 cells).
  - Per dataset (n = 10–12), the one-sided non-inferiority test at δ = 0.010 has approximate power 0.6 if the true median Δ is −0.005, and about 0.9 if it is −0.012.
  - Pooled over 44 cells, power is > 0.95 in both cases.
  - n is limited by compute (about 35 GPU-h). The per-dataset results are therefore secondary to the pooled primary test, which is a pre-declared choice made for this reason.
- **Mini-ImageNet and AG News: not included.** Their pipelines do not exist in N2, and adding them reliably would compromise the core study (doc 05). They are recorded as future work.

## 3. Outcomes

- **Primary:** |g| = |acc(θ;D_u) − acc(A100;D_u)|.
- **Utility:** r_val, test, unseen, u_val, typA; S1 (N1 bounds, reported unchanged) and **S2**.
- **S2 rule** (doc 09): an arm fails metric m if arm_m < mean(A,B,C)_m − τ_m.
  - τ_m = t_{0.95,df}·σ_m·√(1 + 1/3).
  - σ_m is the pooled within-cell SD of the three replicas over the confirmatory cells **of the same dataset**.
  - df = 2 × number of cells.
  - **Assumptions:** replica values are exchangeable and approximately normal within a cell, and the within-cell spread is homogeneous within a dataset.
  - **Limitation:** an extreme-skew cell inflates the pooled σ (FMNIST α 0.05). S2 is therefore additionally reported with τ pooled per (dataset, α), as a sensitivity analysis only.
  - Metrics: r_val and test (A100-referenced, "hard"), unseen, u_val, typA (typA references: B100, C100).
- **Over-forgetting:** g < −0.03.
- **Privacy (descriptive):** loss-threshold MIA AUC, |AUC − 0.5| and |AUC − AUC_A100|. No privacy claim is made.
- **Efficiency:** rounds, transfers, bytes, and post-request GPU-s from a separate **exclusive-GPU** benchmark.
  - It reports both *direct end-to-end* measurements of KD-3R, KD-1R, N1@21 and CFU, and component-assembled estimates.
  - Pre-request cost is measured for all clients.

## 4. Hypotheses, tests and decision rules

Paired by cell. **Δ = |g|_KD-3R − |g|_comparator.**

### Primary family (pooled over all 44 cells; Holm over H1, H2, H4)

| ID | Statement | Test | Success |
|---|---|---|---|
| **H1** | KD-3R non-inferior to N1@T21 in closeness | One-sided Wilcoxon signed-rank of Δ − δ against 0, with δ = **0.010**; bootstrap (10,000, seed 0) 95% upper bound of the median Δ | Holm-adjusted p < 0.05 **and** bootstrap upper bound < δ |
| **H2** | KD-3R closer than RO@T3 | One-sided Wilcoxon of Δ (vs RO@T3) < 0 | Holm-adjusted p < 0.05 |
| **H4** | No excess utility loss | Cells with ≥ 1 S2 failure: KD-3R vs N1@T21. Exact one-sided McNemar test of "KD-3R fails more often" | Not rejected at 0.05 (Holm), **and** the excess of KD-3R hard (r_val/test) S2 failures over N1's ≤ 2 of 44 cells |

- **Overall primary success:** H1 ∧ H2 ∧ H4.
- **H4 is a "no evidence of harm" criterion, not a proof of equivalence.** It is reported together with the counts and the median Δr_val with its CI.

### Secondary family (Holm within the family)

- **Per-dataset H1 and H2** (4 + 4 tests).
- **H3:** KD-3R non-inferior to CFU c01 (δ = 0.010), plus two-sided superiority.
- **H5:** over-forgetting cells of KD-3R ≤ those of N1 + 2.
- **KD-1R:** H1, H2 and H4 at T = 1.
- **KD-AS:** H1 and H4.
- **Components at T = 3, two-sided Wilcoxon on |g| and McNemar on S2 any-failure:**
  - KD vs CE (anchor);
  - KD vs NOA (no anchor);
  - KD vs RND (selection);
  - KD vs KDk (damped estimator).

### Descriptive

- Per-α results, means and medians, Hodges–Lehmann shifts, rank-biserial effect sizes, win/loss/tie counts, raw and adjusted p.
- **PGA, FedOSD*, FedMemPrune*.**
- MIA.
- The ratio of medians and the median of paired differences are reported **separately**.

**Interpretation rules**
- A non-significant superiority test is never read as equivalence. Only H1's non-inferiority criterion supports "comparable closeness".
- If H1 holds but superiority does not, the claim is *comparable closeness at a fraction of the rounds and cost*.

## 5. Conduct and stopping rules

- **No interim efficacy analysis and no early stopping for results.** All 44 cells are run, and the analysis is run once all cells are complete.
  - Progress tables may be produced earlier; they are labelled *interim, not for inference*.
- **Technical failures** (exception, non-finite metric, failed arm, missing file):
  - the cell is rerun once with identical code and seed;
  - if it fails again, it is excluded and reported, with the reason.
  - A DONE.json file alone does not mark success: `failures.json` must be empty and every expected arm present.
- **Integrity:** the runner refuses to run if `N2_SPEC.md` or this protocol differs from the frozen hashes, or if any code under `n2/*.py`, `n1/`, `src/` or `rc1/` differs from the frozen commit.
- **GPU scheduling:** at most 3 concurrent cells (the CUDA fault occurred at about 7). Timing benchmarks run alone on the GPU.
- **No modification** of the algorithm, arms, margins, safeguards or tests after the freeze. Analysis-code bugs may be fixed only if the fix is logged and does not change any rule.
