"""File locations used by the construction scripts.

Every step reads the previous step's file and writes the next one under ``build/``.
The published ``protbench.json`` one level up is never overwritten.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

CONSTRUCTION = Path(__file__).resolve().parents[2]
PROTBENCH_DIR = CONSTRUCTION.parent
SCRIPTS = CONSTRUCTION / "scripts"
BUILD = CONSTRUCTION / "build"
CACHE = BUILD / "cache"
RCSB_CACHE = CACHE / "rcsb"
PROBE_RUNS = CACHE / "probe_runs"

SEED_CANDIDATES = CACHE / "seed_candidates.json"
SEEDS = BUILD / "seeds.json"
GT_SPEC = BUILD / "gt_spec.json"
ACCEPTABLE_SETS = BUILD / "acceptable_sets.json"
QUERY_CONSTRUCTION = BUILD / "query_construction.json"
GT_AUDIT_MD = BUILD / "gt_audit.md"
PROTBENCH_JSON = BUILD / "protbench.json"
PROTBENCH_CSV = BUILD / "protbench.csv"
PUBLISHED_BENCHMARK = PROTBENCH_DIR / "protbench.json"

PDB_SNAPSHOT_DATE = date.today().isoformat()


def ensure_cache() -> None:
    """Create the build and cache directories if they do not exist."""
    for d in (BUILD, CACHE, RCSB_CACHE, PROBE_RUNS):
        d.mkdir(parents=True, exist_ok=True)


def add_import_paths() -> None:
    """Put ``scripts/`` and ``construction/`` on ``sys.path``."""
    for p in (str(SCRIPTS), str(CONSTRUCTION)):
        if p not in sys.path:
            sys.path.insert(0, p)
