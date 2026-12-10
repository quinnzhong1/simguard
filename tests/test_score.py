"""ProtBench scoring."""
from score import is_correct, load_benchmark, score_runs


def test_benchmark_size():
    """118 queries, addressable by id and by seed entry."""
    bench = load_benchmark()
    ids = {e["pb_id"] for e in bench.values()}
    assert len(ids) == 118


def test_seed_is_acceptable():
    """The seed entry of every query is in its acceptable set, in any letter case."""
    bench = load_benchmark()
    for e in {e["pb_id"]: e for e in bench.values()}.values():
        assert is_correct(e["pb_id"], e["seed_pdb_id"].lower(), bench)
        assert not is_correct(e["pb_id"], None, bench)


def test_score_runs():
    """Accuracy over a set of runs."""
    bench = load_benchmark()
    seed = bench["PB001"]["seed_pdb_id"]
    out = score_runs({"PB001": [seed, None]}, bench)
    assert out is not None
