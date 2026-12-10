#!/usr/bin/env python3
"""ProtBench scorer.

A retrieved PDB id is correct if it is in the query's ``acceptable_pdb_ids``
(case-insensitive). Queries can be addressed by ``pb_id`` or by ``seed_pdb_id``.

Library:
    from score import load_benchmark, is_correct, score_runs
    bench = load_benchmark()
    is_correct("PB001", "1mbn", bench)
    score_runs({"PB001": ["1MBN", None], "PB002": ["1A8J"]}, bench)

Command line:
    python score.py PB001 1MBN
    python score.py --runs retrievals.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent / "protbench.json"


def load_benchmark(path: str | Path = BENCH) -> dict[str, dict]:
    """Load protbench.json as ``{key: entry}`` where key is both pb_id and seed_pdb_id."""
    entries = json.loads(Path(path).read_text())["entries"]
    out: dict[str, dict] = {}
    for e in entries:
        out[e["pb_id"].upper()] = e
        out[e["seed_pdb_id"].upper()] = e
    return out


def is_correct(key: str, retrieved_pdb_id: str | None, bench: dict[str, dict] | None = None) -> bool:
    """Return True if ``retrieved_pdb_id`` is in the acceptable set of query ``key``."""
    if not retrieved_pdb_id:
        return False
    bench = bench if bench is not None else load_benchmark()
    entry = bench.get(key.strip().upper())
    if entry is None:
        raise KeyError(f"unknown query: {key}")
    return retrieved_pdb_id.strip().upper() in {x.upper() for x in entry["acceptable_pdb_ids"]}


def score_runs(retrievals: dict[str, list[str | None]], bench: dict[str, dict] | None = None) -> dict:
    """Score ``{query key: [retrieved id per run]}`` per query and overall."""
    bench = bench if bench is not None else load_benchmark()
    per_query, n_correct, n_total = {}, 0, 0
    for key, runs in retrievals.items():
        hits = sum(is_correct(key, r, bench) for r in runs)
        per_query[key] = {"correct": hits, "total": len(runs),
                          "accuracy": hits / len(runs) if runs else 0.0}
        n_correct += hits
        n_total += len(runs)
    return {"per_query": per_query,
            "overall": {"correct": n_correct, "total": n_total,
                        "accuracy": n_correct / n_total if n_total else 0.0}}


def main() -> int:
    """Score one pair or a JSON file of retrievals."""
    ap = argparse.ArgumentParser(description="ProtBench scorer")
    ap.add_argument("query", nargs="?", help="pb_id or seed PDB id")
    ap.add_argument("retrieved", nargs="?", help="retrieved PDB id")
    ap.add_argument("--runs", help="JSON file {query: [retrieved ids]}")
    ap.add_argument("--benchmark", default=str(BENCH))
    args = ap.parse_args()
    bench = load_benchmark(args.benchmark)
    if args.runs:
        print(json.dumps(score_runs(json.loads(Path(args.runs).read_text()), bench)["overall"], indent=2))
        return 0
    if not (args.query and args.retrieved):
        ap.error("give QUERY RETRIEVED or --runs FILE")
    ok = is_correct(args.query, args.retrieved, bench)
    print("CORRECT" if ok else "WRONG")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
