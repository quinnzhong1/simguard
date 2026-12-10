"""Reference probe used during construction to check that a query is answerable.

It is a self-contained retrieve-and-verify agent with a fixed model and fixed prompts,
separate from the evaluated systems in ``src/``.

    from reference_agent import run_n_probes
    summary = run_n_probes(seed_pdb_id, query, acceptable_pdb_ids, n=3)
"""
from .config import PROBE_MODEL, PROBE_VERSION
from .runner import run_probe, run_n_probes

__all__ = ["PROBE_MODEL", "PROBE_VERSION", "run_probe", "run_n_probes"]
