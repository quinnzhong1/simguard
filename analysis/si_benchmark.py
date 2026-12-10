"""Supplementary Figures S1-S3 and Supplementary Table S3: ProtBench distributions and queries.

Seed chain length is the sample sequence length of the seed entry's polymer entity in RCSB PDB,
stored in ``data/seed_chain_lengths.csv``.
"""

from __future__ import annotations

import collections
import csv
import json
import statistics
from pathlib import Path
from typing import Callable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

import common as C

CHAIN_CSV = Path(__file__).resolve().parent / "data" / "seed_chain_lengths.csv"
C_GT, C_QUERY, C_CHAIN = "#C44E52", "#4C72B0", "#55A868"
ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def light(color: str, f: float = 0.55) -> tuple:
    """Lighter shade of a colour."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def bins(vals: Sequence[int], preds: Sequence[Callable[[int], bool]]) -> List[int]:
    """Count values per bin."""
    return [sum(1 for v in vals if p(v)) for p in preds]


def stacked(out: Path, labels: Sequence[str], core: Sequence[int], ext: Sequence[int], color: str,
            xlabel: str) -> None:
    """Bar chart with the extension set stacked on the core set."""
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    x = range(len(labels))
    ax.bar(x, core, color=color, edgecolor="white", linewidth=0.6, label=f"Core set ({sum(core)})")
    ax.bar(x, ext, bottom=core, color=light(color), edgecolor="white", linewidth=0.6,
           label=f"Extension set ({sum(ext)})")
    tot = [c + e for c, e in zip(core, ext)]
    for i, t in enumerate(tot):
        ax.text(i, t + max(tot) * 0.03, f"{t}", ha="center", va="bottom", fontsize=8.5, color="0.15")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(tot) * 1.15)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("# queries")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handlelength=1.2, columnspacing=1.5, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = C.parser(__doc__).parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    entries = json.loads(C.PROTBENCH.read_text())["entries"]
    with CHAIN_CSV.open() as fh:
        chain = {r["pb_id"]: int(r["chain_length"]) for r in csv.DictReader(fh)}
    core = [e for e in entries if e["split"] == "core"]
    ext = [e for e in entries if e["split"] == "extension"]
    rep = C.Report("ProtBench distributions")

    specs = []
    gt_bins = [("1", lambda v: v == 1), ("2-5", lambda v: 2 <= v <= 5), ("6-20", lambda v: 6 <= v <= 20),
               ("21-100", lambda v: 21 <= v <= 100), (">100", lambda v: v > 100)]
    specs.append(("figureS1_gt_sizes", "Figure S1: acceptable-set size", gt_bins, lambda e: e["n_acceptable"],
                  C_GT, r"$|G(q)|$, # acceptable structures"))
    edges = [10, 20, 30, 40, 50, 60, 70, 80, 91]
    q_bins = [(f"{lo}-{hi - 1}", (lambda lo, hi: lambda v: lo <= v < hi)(lo, hi)) for lo, hi in zip(edges, edges[1:])]
    specs.append(("figureS2_query_length", "Figure S2: query length (words)", q_bins,
                  lambda e: len(e["query"].split()), C_QUERY, "query length (words)"))
    cedges = [0, 50, 100, 150, 200, 250, 10_000]
    c_labels = ["<50", "50-99", "100-149", "150-199", "200-249", "250+"]
    c_bins = [(lab, (lambda lo, hi: lambda v: lo <= v < hi)(lo, hi)) for lab, lo, hi in zip(c_labels, cedges, cedges[1:])]
    specs.append(("figureS3_chain_length", "Figure S3: seed chain length (residues)", c_bins,
                  lambda e: chain[e["pb_id"]], C_CHAIN, "seed chain length (residues)"))
    for fname, title, bin_spec, value, color, xlabel in specs:
        preds = [p for _, p in bin_spec]
        cc, ec = bins([value(e) for e in core], preds), bins([value(e) for e in ext], preds)
        stacked(args.out / f"{fname}.pdf", [lab for lab, _ in bin_spec], cc, ec, color, xlabel)
        rep.table(title, ["Bin", "Core", "Extension", "Total"],
                  [[lab, c, e, c + e] for (lab, _), c, e in zip(bin_spec, cc, ec)])

    n = len(entries)
    words = [len(e["query"].split()) for e in entries]
    cl = [chain[e["pb_id"]] for e in entries]
    org = collections.Counter(e["organism"] for e in entries if e["organism"])
    cpx = collections.Counter(e["constraints"]["complex"] for e in entries)
    share = lambda k: f"{k} ({100 * k / n:.0f}%)"
    rep.table("Benchmark statistics", ["Statistic", "Value"], [
        ["Queries", n],
        ["Distinct anchor protein sets", len({tuple(sorted(e["anchor_uniprot"])) for e in entries})],
        ["Distinct source organisms", len(org)],
        ["Most frequent organism", f"{org.most_common(1)[0][0]} ({org.most_common(1)[0][1]})"],
        ["Queries with |G(q)| <= 5", share(sum(e["n_acceptable"] <= 5 for e in entries))],
        ["Queries with |G(q)| >= 100", share(sum(e["n_acceptable"] >= 100 for e in entries))],
        ["Partner constraint: tolerated / required / excluded",
         f"{share(cpx['tolerated'])} / {cpx['required']} / {cpx['excluded']}"],
        ["State constraint (a state excluded)", share(sum(bool(e["constraints"]["state_exclude"]) for e in entries))],
        ["Domain scoping", share(sum(bool(e["constraints"]["domain"]) for e in entries))],
        ["Query words: min / max / mean", f"{min(words)} / {max(words)} / {statistics.mean(words):.0f}"],
        ["Query words, mean: core / extension",
         f"{statistics.mean(len(e['query'].split()) for e in core):.0f} / "
         f"{statistics.mean(len(e['query'].split()) for e in ext):.0f}"],
        ["Seed chain length: min / max / median", f"{min(cl)} / {max(cl)} / {statistics.median(cl):.0f}"],
        ["Seed chains under 220 residues", sum(c < 220 for c in cl)],
    ])

    lines = [r"\begin{longtable}{@{}p{0.74\textwidth}cc@{}}", r"\toprule", r"Query & Seed entry & $|G(q)|$ \\",
             r"\midrule", r"\endhead"]
    for group, rows in (("Core set", core), ("Extension set", ext)):
        lines += [rf"\multicolumn{{3}}{{@{{}}l}}{{\itshape {group} (${len(rows)}$)}}\\"]
        for e in rows:
            q = "".join(ESCAPES.get(ch, ch) for ch in " ".join(e["query"].split()))
            lines += [rf"{q} & \texttt{{{e['seed_pdb_id']}}} & {e['n_acceptable']} \\", r"\addlinespace[2pt]"]
    lines += [r"\bottomrule", r"\end{longtable}"]
    (args.out / "tableS3_queries.tex").write_text("\n".join(lines) + "\n")
    rep.text(f"Table S3 written to tableS3_queries.tex ({len(core)} core + {len(ext)} extension queries).")
    rep.write(args.out, "si_benchmark.md")


if __name__ == "__main__":
    main()
