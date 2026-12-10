"""Figure 3: cumulative solve rate of SimGuard against the number of retries used."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

LINE = "#0D47A1"


def main() -> None:
    args = C.parser(__doc__).parse_args()
    sg = C.load_runs(args.runs_dir, [C.SIMGUARD])
    n = len(sg)
    ks = list(range(10))
    csr = [100 * sum(r["correct"] and C.retries(r) <= k for r in sg) / n for k in ks]
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    ax.plot(ks, csr, marker="o", ms=4.0, color=LINE, lw=1.6, zorder=3)
    for i, (x, y) in enumerate(zip(ks, csr)):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                    xytext=(0, -11) if i == 0 else (0, 5), ha="center", fontsize=8, color=LINE)
    ax.set_xlabel("# of retries used")
    ax.set_ylabel("Cumulative solve rate (%)")
    ax.set_xticks(ks)
    ax.set_xlim(-0.4, ks[-1] + 0.4)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.2)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "figure3_cumulative_solve.pdf", bbox_inches="tight")
    plt.close(fig)
    rep = C.Report("Cumulative solve rate")
    rep.table(f"Figure 3 data (N = {n})", ["Retries <= k", "Cumulative solve rate (%)"],
              [[k, f"{v:.1f}"] for k, v in zip(ks, csr)])
    rep.write(args.out, "figure3_cumulative_solve.md")


if __name__ == "__main__":
    main()
