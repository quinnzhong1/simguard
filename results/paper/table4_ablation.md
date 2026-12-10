# Ablations and alternative designs

## Table 4: five runs per query; difference and Holm P against SimGuard

| Variant | Accuracy (%) | Out-of-class (%) | No commit (%) | Difference [95% CI] | P |
|---|---|---|---|---|---|
| Baseline | 26.9 | 71.9 | 1.2 | -- | -- |
| 1. Blind retry | 65.4 | 30.7 | 3.9 | -24.7 [-31.2, -18.5] | 4.5 x 10^-9 |
| 2. Search instruction | 76.1 | 18.3 | 5.6 | -14.1 [-20.0, -8.1] | 2.2 x 10^-5 |
| 3. Self-judged retry | 61.5 | 35.6 | 2.9 | -28.6 [-36.1, -21.5] | 2.2 x 10^-9 |
| 4. Verdict only | 36.6 | 3.6 | 59.8 | -53.6 [-61.0, -45.9] | 2.8 x 10^-15 |
| 5. Verdict and rejected IDs | 87.6 | 6.4 | 5.9 | -2.5 [-6.1, +1.0] | 0.243 |
| 6. Plus search suggestion | 92.2 | 5.8 | 2.0 | +2.0 [-0.8, +5.1] | 0.243 |
| 7. Sonnet researcher | 81.0 | 5.6 | 13.4 | -9.2 [-15.4, -2.7] | 0.002 |
| 8. Rule-based verifier | 75.4 | 10.2 | 14.4 | -14.7 [-22.2, -7.5] | 0.001 |
| 9. Top-k with reranking | 77.6 | 22.2 | 0.2 | -12.5 [-19.3, -5.8] | 0.002 |
| 10. SimGuard, Sonnet researcher | 95.3 | 3.9 | 0.8 | +5.1 [+0.5, +9.8] | 0.036 |
| SimGuard | 90.2 | 5.6 | 4.2 | -- | -- |
