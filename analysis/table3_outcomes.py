"""Table 3: run outcomes of the baseline and SimGuard, and the wasted-simulation rate.

The difference in wasted-simulation rate carries a 95% query-level bootstrap interval. Simulator
time is the time spent in the simulator node by runs whose simulation completed.
"""

from __future__ import annotations

import collections

import common as C
from bootstrap import RunBootstrap, pp

sim_any = lambda r: float(r["sim_ok"] and not r["no_commit"])

COLS = ("In class", "Out of class", "None committed")
OUTCOMES = ("Simulation completed", "No completed simulation")


def main() -> None:
    args = C.parser(__doc__).parse_args()
    runs = C.load_runs(args.runs_dir, [C.BASELINE, C.SIMGUARD])
    rep = C.Report("Run outcomes")
    for system in (C.BASELINE, C.SIMGUARD):
        rs = [r for r in runs if r["system"] == system]
        t = collections.Counter((OUTCOMES[0] if r["sim_ok"] else OUTCOMES[1],
                                 COLS[0] if r["correct"] else COLS[1] if r["wrong_commit"] else COLS[2]) for r in rs)
        rows = []
        for o in OUTCOMES:
            vals = [t[(o, c)] for c in COLS]
            rows.append([o, *vals, sum(vals)])
        tot = [sum(t[(o, c)] for o in OUTCOMES) for c in COLS]
        rows.append(["Total", *tot, sum(tot)])
        done = t[(OUTCOMES[0], COLS[0])] + t[(OUTCOMES[0], COLS[1])]
        rep.table(f"Table 3: {C.name(system)} (N = {len(rs)})", ["Outcome", *COLS, "Total"], rows)
        rep.text(f"Wasted-simulation rate: {t[(OUTCOMES[0], COLS[1])]}/{done} = "
                 f"{100 * t[(OUTCOMES[0], COLS[1])] / done:.1f}%")
        tot_h = sum(r["sim_time"] for r in rs if r["sim_ok"]) / 3600
        waste_h = sum(r["sim_time"] for r in rs if r["sim_ok"] and r["wrong_commit"]) / 3600
        rep.text(f"Simulator time: {tot_h:.1f} h in total, {waste_h:.1f} h on out-of-class structures.")
    bt = RunBootstrap(runs)
    rep.text("Wasted-simulation rate, SimGuard minus baseline (pp): "
             f"{pp(bt.ratio_diff(C.SIMGUARD, C.BASELINE, C.wsim, sim_any))}")
    sg = bt.by_v[C.SIMGUARD]
    nc = [r for r in sg if r["no_commit"]]
    ok_no_sim = [r for r in sg if r["correct"] and not r["sim_ok"]]
    entries = collections.Counter(r["committed"] for r in ok_no_sim)
    rep.text(f"SimGuard runs without a completed simulation: {sum(not r['sim_ok'] for r in sg)}. "
             f"No commit: {len(nc)}, of which {sum(len(r['attempts']) >= 10 for r in nc)} used all ten verdicts. "
             f"In-class commit without a completed simulation: {len(ok_no_sim)}, by entry: "
             + ", ".join(f"{k} {v}" for k, v in entries.most_common()) + ".")
    rep.write(args.out, "table3_outcomes.md")


if __name__ == "__main__":
    main()
