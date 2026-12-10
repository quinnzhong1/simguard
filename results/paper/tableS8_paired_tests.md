# Paired tests

## Table S8: paired tests (difference = A - B in percentage points)

| Family | A | B | Metric | Queries (non-zero) | Difference [95% CI] | W | P | Holm P |
|---|---|---|---|---|---|---|---|---|
| main | SimGuard | Baseline | Accuracy | 118 (95) | +63.1 [+55.3, +70.4] | 17.5 | 1.0 x 10^-17 | 4.0 x 10^-17 |
| main | SimGuard | Baseline | Out-of-class commits | 118 (94) | -66.4 [-73.6, -58.5] | 7.5 | 6.0 x 10^-18 | 3.0 x 10^-17 |
| main | SimGuard | Baseline | No commit | 118 (19) | +3.3 [+0.3, +6.8] | 50.5 | 0.071 | 0.071 |
| main | SimGuard | Baseline | Correct and simulated | 118 (95) | +61.7 [+54.2, +69.2] | 13.5 | 1.4 x 10^-17 | 4.1 x 10^-17 |
| main | SimGuard | Baseline | Out-of-class simulations | 118 (92) | -61.9 [-69.2, -54.3] | 6.0 | 3.6 x 10^-17 | 7.2 x 10^-17 |
| gpt-4o-mini verifier | SimGuard, gpt-4o-mini verifier | Baseline | Accuracy | 118 (89) | +57.8 [+49.8, +65.3] | 7.0 | 1.1 x 10^-16 | 1.1 x 10^-16 |
| gpt-4o-mini verifier | SimGuard, gpt-4o-mini verifier | Baseline | Out-of-class commits | 118 (90) | -61.5 [-69.2, -53.4] | 2.0 | 4.0 x 10^-17 | 8.0 x 10^-17 |
| ablation | 1. Blind retry | SimGuard (runs 1-5) | Accuracy | 118 (67) | -24.7 [-31.2, -18.5] | 169.0 | 1.1 x 10^-9 | 4.5 x 10^-9 |
| ablation | 2. Search instruction | SimGuard (runs 1-5) | Accuracy | 118 (60) | -14.1 [-20.0, -8.1] | 315.0 | 7.4 x 10^-6 | 2.2 x 10^-5 |
| ablation | 3. Self-judged retry | SimGuard (runs 1-5) | Accuracy | 118 (60) | -28.6 [-36.1, -21.5] | 71.0 | 4.3 x 10^-10 | 2.2 x 10^-9 |
| ablation | 4. Verdict only | SimGuard (runs 1-5) | Accuracy | 118 (86) | -53.6 [-61.0, -45.9] | 9.0 | 4.7 x 10^-16 | 2.8 x 10^-15 |
| ablation | 5. Verdict and rejected IDs | SimGuard (runs 1-5) | Accuracy | 118 (27) | -2.5 [-6.1, +1.0] | 129.5 | 0.147 | 0.243 |
| ablation | 6. Plus search suggestion | SimGuard (runs 1-5) | Accuracy | 118 (16) | +2.0 [-0.8, +5.1] | 38.5 | 0.122 | 0.243 |
| alternative | 7. Sonnet researcher | SimGuard (runs 1-5) | Accuracy | 118 (61) | -9.2 [-15.4, -2.7] | 502.5 | 0.001 | 0.002 |
| alternative | 8. Rule-based verifier | SimGuard (runs 1-5) | Accuracy | 118 (40) | -14.7 [-22.2, -7.5] | 144.5 | 3.1 x 10^-4 | 0.001 |
| alternative | 9. Top-k with reranking | SimGuard (runs 1-5) | Accuracy | 118 (51) | -12.5 [-19.3, -5.8] | 300.5 | 6.3 x 10^-4 | 0.002 |
| alternative | 10. SimGuard, Sonnet researcher | SimGuard (runs 1-5) | Accuracy | 118 (22) | +5.1 [+0.5, +9.8] | 62.5 | 0.036 | 0.036 |
| stronger researcher | 10. SimGuard, Sonnet researcher | 7. Sonnet researcher | Accuracy | 118 (57) | +14.2 [+10.2, +18.6] | 70.5 | 6.9 x 10^-10 | 6.9 x 10^-10 |
| no single-download rule | Baseline, no single-download rule | SimGuard (runs 1-5) | Accuracy | 118 (81) | -54.2 [-62.0, -46.1] | 4.0 | 1.3 x 10^-15 | 1.3 x 10^-15 |
