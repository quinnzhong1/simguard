# Cost per run

## Table S6: means per run, LLM cost per correct run, and median wall time

| System | N | Searches | LLM calls | Verdicts | Tokens (k) | LLM cost (US cents) | Simulator time (s) | LLM cost per correct run (US cents) | Wall time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 1180 | 0.37 | 5.6 | 0.00 | 17.8 | 0.28 | 66.5 | 1.03 | 63 |
| SimGuard | 1180 | 1.32 | 13.1 | 2.57 | 21.2 | 2.79 | 49.7 | 3.10 | 80 |
| SimGuard, gpt-4o-mini verifier | 1180 | 1.31 | 13.4 | 2.63 | 18.1 | 0.31 | 45.7 | 0.36 | 65 |
