"""Run the reference probe several times and aggregate the results.

Per-run traces and the summary are written under ``build/cache/probe_runs/<seed>/``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from utils import io_paths

from . import config
from .agent import probe_once


def run_probe(seed_pdb_id: str, query: str, acceptable_pdb_ids: list[str], run_index: int = 0) -> dict:
    """Run one probe and persist its trace under the probe-run cache."""
    result = probe_once(seed_pdb_id, query, acceptable_pdb_ids, run_index=run_index)
    out_dir = io_paths.PROBE_RUNS / seed_pdb_id.upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"run_{run_index}.json").write_text(json.dumps(result, indent=2))
    return result


def aggregate(per_run: list[dict], acceptable_pdb_ids: list[str]) -> dict:
    """Aggregate N per-run dicts into a summary (pass@N, gt-in-candidates, discriminativeness)."""
    n = len(per_run)
    acceptable = {p.upper() for p in acceptable_pdb_ids}
    pass_at = sum(1 for r in per_run if r.get("is_correct"))

    gt_in_candidates_count = 0
    cand_counts: list[int] = []
    for r in per_run:
        all_c = {c for call in r.get("candidates_per_call", []) for c in call}
        cand_counts.append(len(all_c))
        if acceptable & all_c:
            gt_in_candidates_count += 1

    avg_loops = sum(r.get("loop_count", 0) for r in per_run) / n if n else 0.0
    avg_tavily = sum(len(r.get("tavily_queries", [])) for r in per_run) / n if n else 0.0
    avg_cands = sum(cand_counts) / n if n else 0.0

    discriminative = 0 < pass_at < n

    return {
        "acceptable_pdb_ids": sorted(acceptable),
        "probe_model": config.PROBE_MODEL,
        "probe_version": config.PROBE_VERSION,
        "n_runs": n,
        "pass_at_3": pass_at,
        "pass_rate": round(pass_at / n, 4) if n else 0.0,
        "gt_in_candidates_count": gt_in_candidates_count,
        "gt_in_candidates_rate": round(gt_in_candidates_count / n, 4) if n else 0.0,
        "avg_loop_count": round(avg_loops, 2),
        "avg_tavily_calls": round(avg_tavily, 2),
        "avg_candidate_count": round(avg_cands, 2),
        "discriminative": discriminative,
        "per_run": per_run,
    }


def run_n_probes(seed_pdb_id: str, query: str, acceptable_pdb_ids: list[str], n: int = 3,
                 sleep_between: float = 1.0) -> dict:
    """Run N sequential probes for one query and return the aggregated summary."""
    per_run: list[dict] = []
    for i in range(n):
        per_run.append(run_probe(seed_pdb_id, query, acceptable_pdb_ids, run_index=i))
        if i < n - 1 and sleep_between:
            time.sleep(sleep_between)
    summary = aggregate(per_run, acceptable_pdb_ids)
    summary["seed_pdb_id"] = seed_pdb_id.upper()
    summary["query"] = query
    out_dir = io_paths.PROBE_RUNS / seed_pdb_id.upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
