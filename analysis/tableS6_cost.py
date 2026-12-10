"""Supplementary Table S6: searches, LLM calls, verdicts, tokens, cost and time per run.

Cost uses list prices per million tokens without prompt-cache discounts. LLM calls, tokens and
cost cover the agents whose tokens are recorded; the simulator agent is not among them. Simulator
time sums the simulator-node time of completed simulations and divides it by all runs.
"""

from __future__ import annotations

import numpy as np

import common as C


def main() -> None:
    args = C.parser(__doc__).parse_args()
    systems = [C.BASELINE, C.SIMGUARD, C.MINI]
    runs = C.load_runs(args.runs_dir, systems)
    rows = []
    for v in systems:
        rs = [r for r in runs if r["system"] == v]
        ok = [r for r in rs if r["has_metrics"]]
        costs = [r["cost"] for r in ok]
        n_corr = sum(r["correct"] for r in rs)
        rows.append([C.name(v), len(rs), f"{np.mean([r['tavily'] for r in ok]):.2f}",
                     f"{np.mean([r['llm_calls'] for r in ok]):.1f}", f"{np.mean([r['verifier_calls'] for r in ok]):.2f}",
                     f"{np.mean([r['tokens'] for r in ok]) / 1000:.1f}", f"{100 * np.mean(costs):.2f}",
                     f"{sum(r['sim_time'] for r in rs if r['sim_ok']) / len(rs):.1f}", f"{100 * sum(costs) / n_corr:.2f}",
                     f"{np.median([r['wall_s'] for r in rs]):.0f}"])
    rep = C.Report("Cost per run")
    rep.table("Table S6: means per run, LLM cost per correct run, and median wall time",
              ["System", "N", "Searches", "LLM calls", "Verdicts", "Tokens (k)", "LLM cost (US cents)",
               "Simulator time (s)", "LLM cost per correct run (US cents)", "Wall time (s)"], rows)
    rep.write(args.out, "tableS6_cost.md")


if __name__ == "__main__":
    main()
