"""Supplementary Note 11: the baseline without the single-download rule.

Compared with runs 1 to 5 of SimGuard on the same queries; intervals are 95% query-level
bootstrap intervals.
"""

from __future__ import annotations

import common as C
from bootstrap import RunBootstrap, pc, pp

SG5 = C.SIMGUARD + C.R5


def main() -> None:
    args = C.parser(__doc__).parse_args()
    runs = [r for r in C.with_r5(C.load_runs(args.runs_dir, [C.SIMGUARD, C.MULTI])) if r["system"] in (C.MULTI, SG5)]
    bt = RunBootstrap(runs)
    multi = lambda r: float(len(set(r["download_ids"])) > 1)
    rows = [[label, pc(bt.rate(C.MULTI, f))] for label, f in
            (("Accuracy", C.corr), ("Out-of-class commits", C.wrong), ("No commit", C.noc),
             ("Runs that try two or more distinct structures", multi))]
    rows.append(["Accuracy minus SimGuard (runs 1-5), pp", pp(bt.diff(C.MULTI, SG5, C.corr))])
    rep = C.Report("Baseline without the single-download rule")
    rep.table(f"{C.name(C.MULTI)} (N = {len(bt.by_v[C.MULTI])})", ["Metric", "% [95% CI]"], rows)
    rep.write(args.out, "note11_single_download.md")


if __name__ == "__main__":
    main()
