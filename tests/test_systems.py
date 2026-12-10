"""Configuration of the reported systems and variants."""
from simguard.team import recursion_limit_for
from simguard.variants import EXPERIMENTS, REPS, VARIANTS


def test_registry():
    """Fifteen systems, each in exactly one experiment group."""
    assert len(VARIANTS) == 15
    grouped = [s for group in EXPERIMENTS.values() for s in group]
    assert sorted(grouped) == sorted(VARIANTS)


def test_repetitions():
    """Ten repetitions for the main systems and the Llama verifier, five for the rest."""
    for s in VARIANTS:
        assert REPS[s] == (10 if s.startswith(("baseline", "simguard")) and s != "baseline_multi_download" else 5)


def test_configs_consistent():
    """Every configuration passes its own consistency check."""
    for v in VARIANTS.values():
        v.validate_consistency()
        assert v.max_verification_loops == 10


def test_simguard_verifiers():
    """The three SimGuard systems differ only in the verifier model; the Llama one is retrieval-only."""
    keys = {"variant_id", "description", "judge_model", "simulator"}
    a = VARIANTS["simguard"].model_dump(exclude=keys)
    for s in ("simguard_gpt4omini", "simguard_llama"):
        assert VARIANTS[s].model_dump(exclude=keys) == a
    assert VARIANTS["simguard"].judge_model == "claude-sonnet-4-6"
    assert VARIANTS["simguard_gpt4omini"].judge_model == "gpt-4o-mini"
    assert VARIANTS["simguard_llama"].simulator == "stub"


def test_step_budget():
    """Three steps per attempt plus the final steps."""
    assert recursion_limit_for(10) == 40
