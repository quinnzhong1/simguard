"""Supplementary Table S8: paired Wilcoxon signed-rank tests with Holm correction.

For each query, the rate of a metric is the mean over a system's runs on that query. Systems with
five runs per query are compared with runs 1 to 5 of the main systems. The per-query differences
are tested with a two-sided Wilcoxon signed-rank test (queries with a zero difference dropped),
and P values are Holm-corrected within each family. The difference is reported with its 95%
query-level bootstrap interval.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

import common as C
from bootstrap import RunBootstrap, pp

B5, SG5 = C.BASELINE + C.R5, C.SIMGUARD + C.R5
Metric = Callable[[Dict], float]

COMPARISONS: List[Tuple[str, str, str, str, Metric]] = [
    ("main", C.SIMGUARD, C.BASELINE, "Accuracy", C.corr),
    ("main", C.SIMGUARD, C.BASELINE, "Out-of-class commits", C.wrong),
    ("main", C.SIMGUARD, C.BASELINE, "No commit", C.noc),
    ("main", C.SIMGUARD, C.BASELINE, "Correct and simulated", C.e2e),
    ("main", C.SIMGUARD, C.BASELINE, "Out-of-class simulations", C.wsim),
    ("gpt-4o-mini verifier", C.MINI, C.BASELINE, "Accuracy", C.corr),
    ("gpt-4o-mini verifier", C.MINI, C.BASELINE, "Out-of-class commits", C.wrong),
    *[("ablation", f"variant_{i:02d}", SG5, "Accuracy", C.corr) for i in range(1, 7)],
    *[("alternative", f"variant_{i:02d}", SG5, "Accuracy", C.corr) for i in range(7, 11)],
    ("stronger researcher", "variant_10", "variant_07", "Accuracy", C.corr),
    ("no single-download rule", C.MULTI, SG5, "Accuracy", C.corr),
]


def per_query(runs: List[Dict], system: str, f: Metric) -> Dict[str, float]:
    """Mean of ``f`` over each query's runs of one system."""
    acc: Dict[str, List[float]] = {}
    for r in runs:
        if r["system"] == system:
            acc.setdefault(r["pb"], []).append(f(r))
    return {q: float(np.mean(x)) for q, x in acc.items()}


def holm(ps: List[float]) -> List[float]:
    """Holm step-down adjusted P values in input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def fmt_p(p: float) -> str:
    """Format a P value."""
    if p >= 0.001:
        return f"{p:.3f}"
    mant, e = f"{p:.1e}".split("e")
    return f"{mant} x 10^{int(e)}"


def run_tests(runs: List[Dict]) -> List[Dict]:
    """Run every comparison and add Holm-corrected P values."""
    bt = RunBootstrap(runs)
    rows = []
    for fam, a, b, metric, f in COMPARISONS:
        qa, qb = per_query(runs, a, f), per_query(runs, b, f)
        qs = sorted(set(qa) & set(qb))
        d = np.array([qa[q] - qb[q] for q in qs])
        nz = int(np.sum(d != 0))
        if nz == 0:
            stat, p = float("nan"), 1.0
        else:
            res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            stat, p = float(res.statistic), float(res.pvalue)
        rows.append({"family": fam, "A": a, "B": b, "metric": metric, "queries": len(qs), "nonzero": nz,
                     "ci": bt.diff(a, b, f), "W": stat, "p": p})
    for fam in dict.fromkeys(r["family"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["family"] == fam]
        for i, ph in zip(idx, holm([rows[i]["p"] for i in idx])):
            rows[i]["p_holm"] = ph
    return rows


def main() -> None:
    args = C.parser(__doc__).parse_args()
    runs = C.with_r5(C.load_runs(args.runs_dir))
    rows = run_tests(runs)
    rep = C.Report("Paired tests")
    rep.table("Table S8: paired tests (difference = A - B in percentage points)",
              ["Family", "A", "B", "Metric", "Queries (non-zero)", "Difference [95% CI]", "W", "P", "Holm P"],
              [[r["family"], C.name(r["A"]), C.name(r["B"]), r["metric"], f"{r['queries']} ({r['nonzero']})",
                pp(r["ci"]), f"{r['W']:.1f}", fmt_p(r["p"]), fmt_p(r["p_holm"])] for r in rows])
    rep.write(args.out, "tableS8_paired_tests.md")


if __name__ == "__main__":
    main()
