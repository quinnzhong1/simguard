#!/usr/bin/env python3
"""Step 6: write the benchmark file in the published ProtBench format.

Every seed with an acceptable set and a refined query is written to ``build/protbench.json``
and ``build/protbench.csv`` with the same fields as the released ``protbench.json``.
Entries are sorted by seed entry and numbered from ``--start-id``.

Run:  python scripts/06_publish.py [--split core] [--start-id 1] [--skip-probe-unanswerable]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import io_paths

SEQ_RULE = ("sequence cluster: >=95% identity to {seed}; member kept if mapped to an anchor "
            "UniProt or alignment coverage >=50%")
CPX_RULE = "complex: entry contains all of {accs}"


def public_entry(pb_id: str, split: str, pid: str, query: str, info: dict, snapshot: str) -> dict:
    """Build one entry with the published field set."""
    creq = info.get("complex_required") if info.get("complex") == "required" else None
    return {
        "pb_id": pb_id,
        "split": split,
        "query": query,
        "seed_pdb_id": pid,
        "anchor_uniprot": list(info.get("canonical_uniprot") or []),
        "organism": info.get("organism"),
        "constraints": {
            "domain": info.get("domain"),
            "state_exclude": info.get("state_exclude"),
            "complex": info.get("complex"),
            "complex_required": creq,
        },
        "acceptable_pdb_ids": sorted(x.upper() for x in info["acceptable_pdb_ids"]),
        "n_acceptable": len(info["acceptable_pdb_ids"]),
        "materialization": {
            "rule": CPX_RULE.format(accs=", ".join(creq)) if creq else SEQ_RULE.format(seed=pid),
            "snapshot": snapshot,
        },
    }


def main() -> None:
    """Collect accepted entries and write build/protbench.json and build/protbench.csv."""
    ap = argparse.ArgumentParser(description="Step 6: publish")
    ap.add_argument("--split", default="core", help="value of the split field")
    ap.add_argument("--start-id", type=int, default=1, help="first PBnnn number")
    ap.add_argument("--skip-probe-unanswerable", action="store_true",
                    help="drop entries whose query the probe never answered")
    args = ap.parse_args()

    for p in (io_paths.ACCEPTABLE_SETS, io_paths.QUERY_CONSTRUCTION, io_paths.GT_SPEC):
        if not p.exists():
            sys.exit(f"missing {p}; run the earlier steps first")
    accept = json.loads(io_paths.ACCEPTABLE_SETS.read_text())
    proteins = accept["proteins"]
    snapshot = accept.get("pdb_snapshot_date", io_paths.PDB_SNAPSHOT_DATE)
    spec = json.loads(io_paths.GT_SPEC.read_text())["queries"]
    qc = json.loads(io_paths.QUERY_CONSTRUCTION.read_text())["entries"]

    droppable = {"hard_fail_unanswerable"} if args.skip_probe_unanswerable else set()
    entries, skipped = [], []
    for pid in sorted(qc):
        qentry = qc[pid]
        status = str(qentry.get("opro_status", "unknown"))
        info = proteins.get(pid.upper())
        if info is None:
            skipped.append((pid, "no_acceptable_set"))
            continue
        if status in droppable or status.startswith("error"):
            skipped.append((pid, f"opro_status={status}"))
            continue
        info = {**info, "complex_required": spec.get(pid, {}).get("complex_required")}
        pb_id = f"PB{args.start_id + len(entries):03d}"
        entries.append(public_entry(pb_id, args.split, pid.upper(), qentry.get("final_query", ""),
                                    info, snapshot))

    out = {"name": "ProtBench", "n_entries": len(entries),
           "scoring": "a run is correct if its retrieved PDB id (case-insensitive) is in acceptable_pdb_ids",
           "entries": entries}
    io_paths.PROTBENCH_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    with open(io_paths.PROTBENCH_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pb_id", "split", "seed_pdb_id", "n_acceptable", "acceptable_pdb_ids", "query"])
        for e in entries:
            w.writerow([e["pb_id"], e["split"], e["seed_pdb_id"], e["n_acceptable"],
                        ";".join(e["acceptable_pdb_ids"]), e["query"]])

    print(f"Wrote {io_paths.PROTBENCH_JSON} and {io_paths.PROTBENCH_CSV} ({len(entries)} entries)")
    if skipped:
        print(f"  {len(skipped)} skipped: " + ", ".join(f"{p}({r})" for p, r in skipped))


if __name__ == "__main__":
    main()
