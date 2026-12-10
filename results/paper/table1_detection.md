# Error detection in the controlled replay

## Table 1: detection on the 1166 retrievals committed by the baseline (241 distinct)

| Verifier | TP | FP | FN | TN | Acc. (%) | Prec. (%) | Rec. (%) |
|---|---|---|---|---|---|---|---|
| gpt-4o-mini | 287 | 54 | 29 | 796 | 92.9 | 84.2 | 90.8 |
| Sonnet 4.6 | 265 | 35 | 51 | 815 | 92.6 | 88.3 | 83.9 |
| Llama-3.3-70B | 268 | 43 | 48 | 807 | 92.2 | 86.2 | 84.8 |
| Rule-based | 270 | 78 | 46 | 772 | 89.4 | 77.6 | 85.4 |

## Over-rejection against acceptable-set size, and cost per verdict

| Verifier | Queries | Spearman rho | P | Seconds per verdict (replay) | Tokens per verdict (runs) |
|---|---|---|---|---|---|
| gpt-4o-mini | 49 | 0.24 | 0.097 | 1.9 | 856 |
| Sonnet 4.6 | 49 | 0.39 | 0.005 | 8.5 | 1773 |
| Llama-3.3-70B | 49 | 0.39 | 0.005 | 3.1 | 1060 |
| Rule-based | 49 | -0.26 | 0.067 | 0.0 | -- |

## Table S4: detection replay with 95% CIs (baseline-committed retrievals)

| Verifier | Verdicts | Accuracy (%) | False-pass rate (%) | Over-rejection rate (%) | Agreement with run-time verdicts (%) |
|---|---|---|---|---|---|
| gpt-4o-mini | 1166 | 92.9 [88.3, 96.9] | 6.4 [1.9, 11.7] | 9.2 [0.6, 19.4] | 98.7 (2461/2493) |
| Sonnet 4.6 | 1166 | 92.6 [88.0, 96.5] | 4.1 [0.7, 8.5] | 16.1 [5.7, 28.2] | 99.8 (2469/2475) |
| Llama-3.3-70B | 1166 | 92.2 [87.6, 96.2] | 5.1 [1.2, 9.8] | 15.2 [5.4, 26.8] | 98.5 (2490/2528) |
| Rule-based | 1166 | 89.4 [84.1, 94.0] | 9.2 [4.2, 15.2] | 14.6 [4.5, 26.4] | 96.3 (1378/1431) |

## Detection replay on distinct proposals (each counted once)

| Verifier | Verdicts | Accuracy (%) | False-pass rate (%) | Over-rejection rate (%) | Agreement with run-time verdicts (%) |
|---|---|---|---|---|---|
| gpt-4o-mini | 1216 | 84.0 [79.8, 87.8] | 15.4 [11.0, 20.0] | 16.9 [10.0, 25.0] | 98.7 (2461/2493) |
| Sonnet 4.6 | 1216 | 83.7 [79.0, 88.1] | 9.2 [5.8, 13.1] | 25.4 [16.8, 33.8] | 99.8 (2469/2475) |
| Llama-3.3-70B | 1216 | 82.6 [78.3, 86.7] | 11.3 [7.6, 15.4] | 25.2 [17.2, 33.5] | 98.5 (2490/2528) |
| Rule-based | 1216 | 83.6 [77.8, 89.1] | 16.2 [9.6, 23.5] | 16.5 [7.2, 27.1] | 96.3 (1378/1431) |
