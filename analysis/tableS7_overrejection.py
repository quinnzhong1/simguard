"""Supplementary Table S7: over-rejection and recovery within the SimGuard runs.

A run over-rejects when the verifier returns FAIL on an in-class structure, counted over the
verdicts up to and including the one that led to the commit (all verdicts if nothing was
committed). The run recovers when it still commits an in-class structure.
"""

from __future__ import annotations

from typing import Dict

import common as C


def n_over(r: Dict) -> int:
    """Number of FAIL verdicts on in-class structures before or at the commit."""
    atts = r["attempts"] if r["commit_idx"] is None else r["attempts"][: r["commit_idx"] + 1]
    return sum(a.get("verdict") == "FAIL" and (a.get("pdb_id") or "").upper() in r["gt"] for a in atts)


def main() -> None:
    args = C.parser(__doc__).parse_args()
    rep = C.Report("Over-rejection and recovery")
    groups = [("Never over-rejects", lambda k: k == 0), ("Over-rejects once", lambda k: k == 1),
              ("Over-rejects twice or more", lambda k: k >= 2), ("Over-rejects at least once", lambda k: k >= 1),
              ("All runs", lambda k: True)]
    for v in (C.SIMGUARD, C.MINI):
        rs = C.load_runs(args.runs_dir, [v])
        rows = []
        for label, pred in groups:
            g = [r for r in rs if pred(n_over(r))]
            c = sum(r["correct"] for r in g)
            rows.append([label, len(g), c, sum(r["wrong_commit"] for r in g), sum(r["no_commit"] for r in g),
                         f"{100 * c / len(g):.1f}" if g else "--"])
        title = "Table S7" if v == C.SIMGUARD else "Same breakdown"
        rep.table(f"{title}: {C.name(v)}", ["Group", "Runs", "Correct", "Wrong commit", "No commit", "Correct (%)"],
                  rows)
    rep.write(args.out, "tableS7_overrejection.md")


if __name__ == "__main__":
    main()
