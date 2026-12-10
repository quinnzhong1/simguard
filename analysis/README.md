# Analysis

These scripts recompute every table, figure and reported number of the paper from the run records
and the detection replay verdicts. They make no API calls and finish in about 15 s.

```bash
bash analysis/make_all.sh [RUNS_DIR] [REPLAY_DIR] [OUT] [EXAMPLE_DIR]
# defaults: data/runs  data/detection_replay  results/analysis  data/example_runs
```

Each script can also run on its own, for example
`python analysis/table2_correction.py --runs-dir data/runs --out results/analysis`. The outputs on
the released data are in [`results/paper/`](../results/paper/).

## Display items

| Paper item | Script | Output |
|---|---|---|
| Fig. 1 (NCBD/ACTR example) | `figure1_example.py` | `figure1_example.md` |
| Table 1 (detection on the baseline's committed retrievals) | `table1_detection.py` | `table1_detection.md` |
| Table 2 (correction by retries) | `table2_correction.py` | `table2_correction.md` |
| Fig. 3 (cumulative solve rate) | `figure3_cumulative_solve.py` | `figure3_cumulative_solve.pdf`, `.md` |
| Table 3 (run outcomes, wasted simulation) | `table3_outcomes.py` | `table3_outcomes.md` |
| Table 4 (ablations and alternative designs) | `table4_ablation.py` | `table4_ablation.md` |
| Supplementary Figs. S1 to S3, Table S3 (ProtBench) | `si_benchmark.py` | `figureS1_gt_sizes.pdf`, `figureS2_query_length.pdf`, `figureS3_chain_length.pdf`, `tableS3_queries.tex`, `si_benchmark.md` |
| Supplementary Table S4 (detection replay with intervals) | `table1_detection.py` | `table1_detection.md` |
| Supplementary Table S5 (other verifiers) | `tableS5_verifiers.py` | `tableS5_verifiers.md` |
| Supplementary Table S6 (cost) | `tableS6_cost.py` | `tableS6_cost.md` |
| Supplementary Table S7 (over-rejection and recovery) | `tableS7_overrejection.py` | `tableS7_overrejection.md` |
| Supplementary Table S8 (paired tests) | `tableS8_paired_tests.py` | `tableS8_paired_tests.md` |
| Supplementary Note 10 (repeat downloads) | `note10_repeat_downloads.py` | `note10_repeat_downloads.md` |
| Supplementary Note 11 (no single-download rule) | `note11_single_download.py` | `note11_single_download.md` |

Numbers quoted in the text come from the same outputs: the correlation of over-rejection with
acceptable-set size and the cost per verdict (`table1_detection.md`), the runs with more than three
retries (`table2_correction.md`), the simulator time and the runs without a completed simulation
(`table3_outcomes.md`), and the benchmark statistics (`si_benchmark.md`). One number cannot be
recomputed from the released data: the token count of the one-off specification extraction of the
rule-based verifier.

## Definitions

* A run is **correct** if the structure it hands to the simulator is in the query's acceptable set.
  Every run counts in the denominator, including runs that crash or commit nothing.
* **Retries** of a run: the index of the verdict whose PASS led to the commit, or the number of
  verdicts minus one if nothing was committed.
* **Wasted-simulation rate**: the share of completed simulations that ran on an out-of-class
  structure.
* **Verdict counts** take PASS as the positive class: TP passes an in-class structure, FP passes an
  out-of-class structure, FN rejects an in-class structure (over-rejection), TN rejects an
  out-of-class structure.

## Statistics

Runs of the same query are correlated, so intervals come from a query-level cluster bootstrap
(`bootstrap.py`): 10,000 resamples of the 118 queries with replacement, 95% percentile intervals,
fixed seeds. Rates average each query's runs first and then average over queries; ratios with a
denominator that varies by query (for example the correction rate) pool numerators and denominators.
Paired comparisons use a two-sided Wilcoxon signed-rank test on per-query differences with Holm
correction within each family. Systems with five runs per query are compared with runs 1 to 5 of
the main systems.

## Files

| File | Contents |
|---|---|
| `common.py` | Loads `index.csv` and the run records, scores each run, shared metrics |
| `bootstrap.py` | Query-level cluster bootstrap |
| `data/seed_chain_lengths.csv` | Chain length of each seed entity in RCSB PDB, for Fig. S3 |
| `make_all.sh` | Runs every script |
