"""Offline tests for the construction scripts, the reference probe and the scorer.

No network or LLM calls are made.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_CONSTRUCTION = Path(__file__).resolve().parents[1]
_PROTBENCH = _CONSTRUCTION.parent
for _p in (str(_CONSTRUCTION / "scripts"), str(_CONSTRUCTION), str(_PROTBENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reference_agent import agent, runner
from utils import coverage_filter
import score


def _load_script(name: str):
    """Import a numbered construction script as a module."""
    spec = importlib.util.spec_from_file_location(name, _CONSTRUCTION / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_candidates_filters_blocklist_and_non_pdb():
    """Candidate extraction keeps PDB-like ids and drops common words and years."""
    ids = agent._extract_candidates("The structure 1ABC was compared with 1ECA and JSON HTTP noise, plus 2024 and WORD.")
    assert "1ABC" in ids and "1ECA" in ids
    assert "JSON" not in ids and "HTTP" not in ids
    assert "2024" not in ids
    assert "WORD" not in ids


def test_aggregate_pass_and_discriminative():
    """Aggregation counts correct runs and runs that surfaced an acceptable id."""
    per_run = [
        {"is_correct": True, "final_pdb_id": "1ECO", "loop_count": 1,
         "candidates_per_call": [["1ECA", "9ZZZ"]], "tavily_queries": ["q"], "failed_pdb_ids": []},
        {"is_correct": False, "final_pdb_id": "9ZZZ", "loop_count": 2,
         "candidates_per_call": [["9ZZZ"]], "tavily_queries": ["q", "q2"], "failed_pdb_ids": ["8YYY"]},
    ]
    summ = runner.aggregate(per_run, ["1ECA", "1ECO"])
    assert summ["pass_at_3"] == 1
    assert summ["n_runs"] == 2
    assert summ["discriminative"] is True
    assert summ["gt_in_candidates_count"] == 1


def test_coverage_filter_drops_tag_only_member():
    """A member sharing only an expression tag with the anchor is removed."""
    tag = "MGSSHHHHHHSSGLVPRGS"
    anchor_body = "ACDEFGHIKLMNPQRSTVWY" * 6
    other_body = "WYVTSRQPNMLKIHGFEDCA" * 6
    records = {
        "1AAA": [[tag + anchor_body, ["P00001"], [["P00001", len(tag) + 1, 1, len(anchor_body)]]]],
        "1BBB": [[tag + anchor_body, ["P00001"], [["P00001", len(tag) + 1, 1, len(anchor_body)]]]],
        "1CCC": [[tag + other_body, ["P99999"], [["P99999", len(tag) + 1, 1, len(other_body)]]]],
    }
    kept, decisions = coverage_filter.filter_class("1AAA", ["P00001"], ["1BBB", "1CCC"], records)
    assert kept == ["1AAA", "1BBB"]
    assert not decisions["1CCC"].keep


def test_publish_entry_matches_released_fields():
    """Step 6 writes exactly the field set of the released benchmark."""
    publish = _load_script("06_publish")
    info = {"canonical_uniprot": ["P02185"], "organism": "Physeter macrocephalus", "domain": None,
            "state_exclude": "deoxy", "complex": "tolerated", "complex_required": None,
            "acceptable_pdb_ids": ["1a6m", "1MBN"]}
    entry = publish.public_entry("PB001", "core", "1A6M", "q", info, "2026-01-01")
    released = json.loads((_PROTBENCH / "protbench.json").read_text())["entries"][0]
    assert set(entry) == set(released)
    assert set(entry["constraints"]) == set(released["constraints"])
    assert set(entry["materialization"]) == set(released["materialization"])
    assert entry["acceptable_pdb_ids"] == ["1A6M", "1MBN"]


def test_released_benchmark_is_uniform():
    """Every released entry has the same fields and a seed inside its own acceptable set."""
    entries = json.loads((_PROTBENCH / "protbench.json").read_text())["entries"]
    assert len(entries) == 118
    assert len({tuple(sorted(e)) for e in entries}) == 1
    for e in entries:
        assert e["seed_pdb_id"] in e["acceptable_pdb_ids"]
        assert e["n_acceptable"] == len(e["acceptable_pdb_ids"])


def test_score_by_pb_id_and_seed():
    """Scoring accepts either key and is case-insensitive."""
    bench = score.load_benchmark()
    first = json.loads((_PROTBENCH / "protbench.json").read_text())["entries"][0]
    member = first["acceptable_pdb_ids"][-1].lower()
    assert score.is_correct(first["pb_id"], member, bench)
    assert score.is_correct(first["seed_pdb_id"], member, bench)
    assert not score.is_correct(first["pb_id"], None, bench)
    assert not score.is_correct(first["pb_id"], "0XXX", bench)
