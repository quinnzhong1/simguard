"""Supplementary Table S5: SimGuard with a gpt-4o-mini or a Llama-3.3-70B verifier.

Accuracy carries its 95% query-level bootstrap interval. A_det is the share of runs that commit an
in-class structure on the first verdict, A_cor the share that do so after at least one retry, and
CR the share of runs that entered a retry and ended in class. The wasted-simulation rate is the
out-of-class share of completed simulations; the Llama-3.3-70B configuration ran retrieval only.
"""

from __future__ import annotations

import common as C
from bootstrap import RunBootstrap, pc

is_det = lambda r: float(r["correct"] and r["commit_idx"] == 0)
is_cor = lambda r: float(r["correct"] and r["commit_idx"] != 0)
in_retry = lambda r: float(r["commit_idx"] != 0 and len(r["attempts"]) > 1)
sim_any = lambda r: float(r["sim_ok"] and not r["no_commit"])


def main() -> None:
    args = C.parser(__doc__).parse_args()
    systems = [C.SIMGUARD, C.MINI, C.LLAMA]
    bt = RunBootstrap(C.load_runs(args.runs_dir, systems))
    rows = []
    for v in systems:
        rs = bt.by_v[v]
        sims = sum(sim_any(r) for r in rs)
        waste = f"{100 * sum(C.wsim(r) for r in rs) / sims:.1f}" if sims else "--"
        rows.append([C.name(v), len(rs), pc(bt.rate(v, C.corr)), f"{100 * bt.rate(v, C.wrong).point:.1f}",
                     f"{100 * bt.rate(v, C.noc).point:.1f}", f"{100 * bt.rate(v, is_det).point:.1f}",
                     f"{100 * bt.rate(v, is_cor).point:.1f}", f"{100 * bt.ratio_rate(v, is_cor, in_retry).point:.1f}",
                     waste])
    rep = C.Report("SimGuard with other verifiers")
    rep.table("Table S5: verifier configurations",
              ["System", "N", "Accuracy (%) [95% CI]", "Out-of-class (%)", "No commit (%)", "A_det (%)",
               "A_cor (%)", "CR (%)", "Wasted sim. (%)"], rows)
    rep.write(args.out, "tableS5_verifiers.md")


if __name__ == "__main__":
    main()
