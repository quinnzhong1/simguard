"""Figure 1 example: the baseline and SimGuard on the NCBD/ACTR query, ten runs each.

For each run the script lists the structures the verifier judged and the structure committed to
the simulator; the only acceptable structure is 1KBH.
"""

from __future__ import annotations

from pathlib import Path

import common as C


def main() -> None:
    p = C.parser(__doc__)
    p.add_argument("--example-dir", type=Path, default=C.REPO / "data" / "example_runs")
    args = p.parse_args()
    runs = C.load_runs(args.example_dir)
    rep = C.Report("NCBD/ACTR example")
    for system in (C.BASELINE, C.SIMGUARD):
        rs = sorted((r for r in runs if r["system"] == system), key=lambda r: r["rep"])
        rows = [[r["rep"], " -> ".join(f"{a.get('pdb_id')} {a.get('verdict')}" for a in r["attempts"]) or "--",
                 r["committed"] or "--", "yes" if r["correct"] else "no", "yes" if r["sim_ok"] else "no"] for r in rs]
        rep.table(f"{C.name(system)}: {sum(r['correct'] for r in rs)} of {len(rs)} runs correct",
                  ["Run", "Verdicts", "Committed", "In class", "Simulation completed"], rows)
    rep.write(args.out, "figure1_example.md")


if __name__ == "__main__":
    main()
