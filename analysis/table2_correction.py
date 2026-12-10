"""Table 2: SimGuard runs grouped by the number of retries used."""

from __future__ import annotations

import collections

import common as C


def main() -> None:
    args = C.parser(__doc__).parse_args()
    sg = C.load_runs(args.runs_dir, [C.SIMGUARD])
    n = len(sg)
    by = collections.defaultdict(lambda: [0, 0])
    for r in sg:
        by[C.retries(r)][0] += 1
        by[C.retries(r)][1] += r["correct"]
    rows = [[k, runs, c, f"{100 * c / n:.1f}", f"{100 * c / runs:.1f}"] for k, (runs, c) in sorted(by.items())]
    n1 = sum(v[0] for k, v in by.items() if k >= 1)
    c1 = sum(v[1] for k, v in by.items() if k >= 1)
    call = sum(r["correct"] for r in sg)
    rows.append([">=1", n1, c1, f"{100 * c1 / n:.1f}", f"{100 * c1 / n1:.1f}"])
    rows.append(["All", n, call, f"{100 * call / n:.1f}", f"{100 * call / n:.1f}"])
    rep = C.Report("Correction by retries")
    rep.table(f"Table 2: SimGuard runs by retries used (N = {n})",
              ["Retries", "Runs", "Correct", "Correct/N (%)", "Correct/Runs (%)"], rows)
    long = [r for r in sg if C.retries(r) > 3]
    rep.text(f"Runs with more than three retries: {len(long)} ({100 * len(long) / n:.1f}% of runs), "
             f"{100 * sum(r['tokens'] for r in long) / sum(r['tokens'] for r in sg):.1f}% of all SimGuard tokens; "
             f"correct {sum(r['correct'] for r in long)}, wrong commit {sum(r['wrong_commit'] for r in long)}, "
             f"no commit {sum(r['no_commit'] for r in long)}.")
    rep.write(args.out, "table2_correction.md")


if __name__ == "__main__":
    main()
