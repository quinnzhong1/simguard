#!/usr/bin/env python3
"""Step 5: freeze and validate each (query, acceptable set) pair.

Two deterministic checks, written to ``build/gt_audit.md``:
  (a) the seed is in its own acceptable set;
  (b) every distinct PDB id the reference probe retrieved is labelled IN (an acceptable
      entry) or OUT (an out-of-class entry).

No network access is needed.

Run:  python scripts/05_freeze_validate.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import io_paths


def _retrieved_ids(seed_pid: str) -> dict[str, int]:
    """All distinct PDB ids the probe surfaced for a seed (candidate + chosen), with counts."""
    counts: dict[str, int] = {}
    summ_path = io_paths.PROBE_RUNS / seed_pid.upper() / "summary.json"
    if not summ_path.exists():
        return counts
    summary = json.loads(summ_path.read_text())
    for r in summary.get("per_run", []):
        ids = {c for call in r.get("candidates_per_call", []) for c in call}
        if r.get("final_pdb_id"):
            ids.add(r["final_pdb_id"].upper())
        for pid in ids:
            counts[pid.upper()] = counts.get(pid.upper(), 0) + 1
    return counts


def main() -> None:
    """Run both checks and write the audit report."""
    if not io_paths.ACCEPTABLE_SETS.exists():
        sys.exit(f"run 02_materialize_gt.py first ({io_paths.ACCEPTABLE_SETS} missing)")
    proteins = json.loads(io_paths.ACCEPTABLE_SETS.read_text())["proteins"]
    qc = (json.loads(io_paths.QUERY_CONSTRUCTION.read_text())["entries"]
          if io_paths.QUERY_CONSTRUCTION.exists() else {})

    problems, cards, clean_seeds = [], [], []
    for pid, info in proteins.items():
        acc = {x.upper() for x in info["acceptable_pdb_ids"]}
        if pid.upper() not in acc:
            problems.append(f"{pid}: SEED NOT IN ITS OWN CLASS (spec error)")
        else:
            clean_seeds.append(pid.upper())
        retrieved = _retrieved_ids(pid)
        split_lines = []
        for cid, k in sorted(retrieved.items()):
            split_lines.append(f"  {cid}(x{k}): {'IN' if cid in acc else 'OUT'}")
        status = qc.get(pid.upper(), {}).get("opro_status", "n/a")
        disp = " ".join(sorted(acc)[:12]) + (" …" if len(acc) > 12 else "")
        cards.append(f"### {pid} · {info['rule']} · n={len(acc)} · opro={status}\n"
                     f"acceptable: `{disp}`\n"
                     f"probe-retrieved split:\n" + ("\n".join(split_lines) or "  (no probe traces)"))

    header = ("# Acceptable-set freeze and validation\n\n"
              f"Generated {date.today().isoformat()} by `05_freeze_validate.py`. Per seed: "
              "(a) seed in its own class (sanity); (b) every distinct id the frozen reference probe "
              "retrieved labelled IN (same protein/condition -> correct) or OUT (a different protein "
              "-> the real difficulty).\n\n"
              f"Seeds passing sanity: {len(clean_seeds)}/{len(proteins)}. "
              f"{'PROBLEMS: ' + '; '.join(problems) if problems else 'No sanity violations.'}\n\n---\n\n")
    io_paths.GT_AUDIT_MD.write_text(header + "\n\n".join(cards))
    print(f"Wrote {io_paths.GT_AUDIT_MD}")
    print("Validation:", "; ".join(problems) if problems else "every seed in its own class ✓")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
