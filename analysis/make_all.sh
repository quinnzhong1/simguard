#!/usr/bin/env bash
# Regenerate every table and figure from the released runs and replay verdicts.
set -euo pipefail
cd "$(dirname "$0")"
RUNS_DIR="${1:-../data/runs}"
REPLAY_DIR="${2:-../data/detection_replay}"
OUT="${3:-../results/analysis}"
EXAMPLE_DIR="${4:-../data/example_runs}"
for s in table1_detection table2_correction figure3_cumulative_solve table3_outcomes table4_ablation \
         si_benchmark tableS5_verifiers tableS6_cost tableS7_overrejection tableS8_paired_tests \
         note10_repeat_downloads note11_single_download; do
  echo "== $s"
  python "$s.py" --runs-dir "$RUNS_DIR" --replay-dir "$REPLAY_DIR" --out "$OUT" > /dev/null
done
echo "== figure1_example"
python figure1_example.py --example-dir "$EXAMPLE_DIR" --out "$OUT" > /dev/null
echo "Outputs written to $OUT"
