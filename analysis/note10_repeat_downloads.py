"""Supplementary Note 10: how often a run downloads a structure it already tried.

A run stops at the first PASS, so every earlier download in the run was rejected, and a repeat
download is a download of an already-rejected structure. Runs 1 to 5 of each system.
"""

from __future__ import annotations

import common as C

SYSTEMS = ["variant_04", "variant_05", C.SIMGUARD]


def main() -> None:
    args = C.parser(__doc__).parse_args()
    runs = [r for r in C.load_runs(args.runs_dir, SYSTEMS) if r["has_metrics"] and r["rep"] <= 5]
    rows = []
    for v in SYSTEMS:
        n_runs = downloads = repeats = with_repeat = 0
        for r in (r for r in runs if r["system"] == v):
            ids = [i for i in r["downloads"] if i]
            rep = sum(i in ids[:k] for k, i in enumerate(ids))
            n_runs += 1
            downloads += len(ids)
            repeats += rep
            with_repeat += rep > 0
        rows.append([C.name(v), n_runs, downloads, repeats, f"{100 * repeats / downloads:.1f}", with_repeat,
                     f"{100 * with_repeat / n_runs:.1f}"])
    rep = C.Report("Repeat downloads")
    rep.table("Repeat downloads (runs 1-5)", ["System", "Runs", "Downloads", "Repeat downloads",
                                              "Share of downloads (%)", "Runs with a repeat", "Share of runs (%)"],
              rows)
    rep.write(args.out, "note10_repeat_downloads.md")


if __name__ == "__main__":
    main()
