"""Table 4: accuracy of the ablations and alternative designs against SimGuard (runs 1 to 5)."""

from __future__ import annotations

import common as C
from bootstrap import RunBootstrap
from tableS8_paired_tests import B5, SG5, fmt_p, run_tests


def main() -> None:
    args = C.parser(__doc__).parse_args()
    runs = C.with_r5(C.load_runs(args.runs_dir))
    bt = RunBootstrap(runs)
    tests = {r["A"]: r for r in run_tests(runs) if r["B"] == SG5 and r["family"] in ("ablation", "alternative")}
    pct = lambda v, f: f"{100 * bt.rate(v, f).point:.1f}"
    rows = [[C.NAMES[C.BASELINE], pct(B5, C.corr), pct(B5, C.wrong), pct(B5, C.noc), "--", "--"]]
    for v in C.VARIANTS:
        t = tests[v]
        ci = t["ci"]
        rows.append([C.NAMES[v], pct(v, C.corr), pct(v, C.wrong), pct(v, C.noc),
                     f"{100 * ci.point:+.1f} [{100 * ci.lo:+.1f}, {100 * ci.hi:+.1f}]", fmt_p(t["p_holm"])])
    rows.append([C.NAMES[C.SIMGUARD], pct(SG5, C.corr), pct(SG5, C.wrong), pct(SG5, C.noc), "--", "--"])
    rep = C.Report("Ablations and alternative designs")
    rep.table("Table 4: five runs per query; difference and Holm P against SimGuard",
              ["Variant", "Accuracy (%)", "Out-of-class (%)", "No commit (%)", "Difference [95% CI]", "P"], rows)
    rep.write(args.out, "table4_ablation.md")


if __name__ == "__main__":
    main()
