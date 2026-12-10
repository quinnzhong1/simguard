"""Scripted end-to-end runs of every system with the retrieval-only simulator."""
import json

import pytest
from simguard.metrics import METRICS
from simguard.team import SimGuardTeam, run_graph
from simguard.variants import VARIANTS

QUERY = "Find the myoglobin structure. Please run 1 molecular dynamics simulation at 313 K for 50 ps."
EXPECTED = {"baseline": "1ABC", "baseline_multi_download": "1ABC", "variant_02": "1ABC", "variant_07": "1ABC",
            "variant_01": "4ABC", "variant_09": "5ABC"}


class PassThird:
    """Rule judge stand-in that passes 3ABC."""

    spec: dict = {}

    def __call__(self, pdb_id: str) -> dict:
        ok = pdb_id == "3ABC"
        return {"verdict": "PASS" if ok else "FAIL", "reason": pdb_id, "reasoning": "",
                "query_suggestion": None if ok else "retry"}


@pytest.mark.parametrize("system", sorted(VARIANTS))
def test_run(system, offline):
    """Each system commits the expected structure and writes metrics.json."""
    v = VARIANTS[system].model_copy(update={"simulator": "stub"})
    METRICS.__init__()
    ctx = METRICS.start(str(offline / "runs"), run_id="run_1")
    team = SimGuardTeam(variant=v, parsl_run=False, null_k=3 if v.judge == "null_k" else None,
                        rule_judge=PassThird() if v.judge == "rule" else None)
    last = run_graph(team, QUERY)
    METRICS.finalize()
    agg = json.loads(open(ctx.metrics_path).read())["aggregated"]
    assert last is not None
    assert agg["committed_pdb_id"] == EXPECTED.get(system, "3ABC")
    assert agg["simulate_pdb_ids"] == [agg["committed_pdb_id"]]
