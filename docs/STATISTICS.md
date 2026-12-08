# Frozen statistical analysis

## Implementation

- **Code:** the analysis is implemented in `n2/conf_analysis.py`, and the frozen protocol is
  `n2/N2_CONFIRM_PROTOCOL.md`.
- **Unit of analysis:** all tests are paired by configuration (n = 44).
- **Paired difference:** Δ = |g(MTC-CFU-KD, 3 rounds)| − |g(comparator)|; negative values favour MTC-CFU-KD.

## Hypotheses and decision rules

| Label | Family | Test and decision rule |
|---|---|---|
| H1 | primary | one-sided Wilcoxon signed-rank test on Δ − 0.01 (alternative: less); supported if Holm-adjusted p < 0.05 **and** the one-sided 95% bootstrap upper bound of median(Δ) < 0.01 |
| H2 | primary | one-sided Wilcoxon on Δ versus retained-only training with 3 rounds; Holm-adjusted p < 0.05 |
| H4 | primary | exact one-sided McNemar test on "any S2 failure" (alternative: MTC-CFU-KD fails more often) not rejected after Holm correction, **and** hard failures of MTC-CFU-KD minus those of N1 ≤ 2 |
| Overall | primary | H1, H2 and H4 together; Holm correction over these three tests |
| Per dataset H1, H2 (8 tests) | secondary | as H1 and H2 within each dataset |
| H3 (2 tests) | secondary | non-inferiority to reconstructed CFU (as H1) and two-sided superiority |
| 1-round variant (3 tests) | secondary | H1, H2 and H4 analogues |
| Adaptive-stop variant (2 tests) | secondary | H1 and H4 analogues |
| Components (8 tests) | secondary | anchor versus cross-entropy, anchor versus none, history versus random selection, damped versus uncorrected size: two-sided Wilcoxon on \|g\| and two-sided exact McNemar on S2 failures |
| H5 | secondary decision rule | configurations with g < −0.03: MTC-CFU-KD ≤ N1 + 2 (no test) |

The secondary family has 23 tests, Holm-corrected together. `paper/tables/supplementary_statistical_tests.csv`
lists every primary and secondary test with its effect size, confidence interval, win, loss and tie counts, raw p and
Holm-adjusted p.

## Settings

| Item | Setting |
|---|---|
| Wilcoxon | `scipy.stats.wilcoxon(..., zero_method="wilcox")`; zero differences are discarded; SciPy chooses between exact and normal-approximation p-values by default (SciPy 1.18.1) |
| Bootstrap | 10,000 resamples of the paired differences, `numpy.random.default_rng(0)`; 95% CI = 2.5th and 97.5th percentiles of the bootstrap medians; one-sided upper bound = 95th percentile |
| McNemar | exact binomial test on the discordant counts b (only MTC-CFU-KD fails) and c (only the comparator fails); two-sided p = 2 × the smaller one-sided p, capped at 1 |
| Holm | step-down Holm adjustment with monotonicity enforced |
| Effect sizes | Hodges-Lehmann estimator (median of Walsh averages); matched-pairs rank-biserial correlation (zeros removed; negative values favour MTC-CFU-KD) |
| S2 tolerance | τ_m = t(0.95, df) · sqrt(mean of the per-configuration replicate variances) · sqrt(1 + 1/R), pooled over the configurations of a dataset; R = 3 replicates (2 for typical-example accuracy) and df = configurations × (R − 1); a failure is a metric below (replicate mean − τ_m); retained held-out and test accuracy failures are hard |
| S1 | fixed tolerances of the prototype, descriptive only |
| Descriptive | results by α, PGA, FedOSD*, FedMemPrune*, membership inference, efficiency, S2 with tolerances pooled by dataset and α |

Non-significant results are not read as equivalence. The research questions in the manuscript were formulated after
the confirmatory study to organize these analyses; they changed no hypothesis, test or decision rule.
