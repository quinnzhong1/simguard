#!/usr/bin/env python3
"""Step 4: refine each query with the reference probe.

For each seed, up to ``--max-rounds`` rounds:
  run the reference probe ``--n`` times on the current query;
  if an acceptable entry is surfaced in at least two thirds of the runs, accept the query;
  otherwise an LLM writes three rewrites against the observed failures and a judge picks one.

Correctness is acceptable-set membership, the same rule used to score evaluated systems.
Only the query is optimized; the acceptable set is never changed.

Run:  python scripts/04_opro_refine.py [--pdb 1XYZ] [--n 3] [--max-rounds 3]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io_paths, llm_client
from reference_agent import run_n_probes

_MIN_GT_IN_CAND_RATE = 2 / 3
_PDB_RE = re.compile(r"\b([1-9][A-Z0-9]{3})\b")
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

_GENERATOR_SYSTEM = """\
You are a benchmark query designer. Rewrite the following protein retrieval query to fix the
listed issues while preserving its biological-function style.

Rules:
  - 2-4 sentences; biological function and context ONLY.
  - NO PDB codes, years, author names, resolution values, or method words (x-ray/NMR/crystal).
  - END with: "Please find and download the PDB file."
  - Produce 3 candidates (A, B, C), each taking a different approach.

Output ONLY: "A:", "B:", "C:" each on its own line. Nothing else."""

_JUDGE_SYSTEM = """\
You are a strict benchmark query reviewer. Given 3 candidate queries for the same protein,
evaluate each against the provided constraints and pick the best.

Each query must: describe only biological function (no PDB codes/years/methods/resolution), be
2-4 sentences ending with "Please find and download the PDB file.", and satisfy ALL constraints.

Respond ONLY with valid JSON:
{"scores": {"A": <int 1-10>, "B": <int>, "C": <int>},
 "selected": "A"|"B"|"C", "selected_query": "<full text>",
 "remaining_violations": ["<any still unmet>"]}"""


def _top_confused(summary: dict) -> str | None:
    """Return the wrong PDB id the probe chose most often."""
    counts: dict[str, int] = {}
    for r in summary.get("per_run", []):
        for pid in r.get("failed_pdb_ids", []):
            counts[pid] = counts.get(pid, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else None


def _constraints(summary: dict, n: int) -> list[str]:
    """Turn probe results into rewrite instructions."""
    cons: list[str] = []
    if summary["gt_in_candidates_rate"] < _MIN_GT_IN_CAND_RATE:
        cons.append("The correct structure is not reliably surfaced by web search; use more "
                    "specific, distinctive biological features (function, organism, state) so the "
                    "right entry appears among search results.")
    if summary["pass_at_3"] >= n:
        confused = _top_confused(summary) or "a near-miss structure"
        cons.append(f"The query is too easy (solved every time). Make it more discriminative so a "
                    f"tempting out-of-class near-miss like {confused} is plausible but wrong.")
    if summary["pass_at_3"] == 0:
        confused = _top_confused(summary) or "an incorrect structure"
        cons.append(f"The verifier keeps accepting {confused} instead of the target; add features "
                    f"that separate the target from {confused}.")
    return cons


def _parse_candidates(raw: str) -> dict[str, str]:
    """Parse the A/B/C rewrites from the generator output."""
    cands: dict[str, str] = {}
    key, lines = None, []
    for line in raw.splitlines():
        s = line.strip()
        if s[:2] in ("A:", "B:", "C:"):
            if key and lines:
                cands[key] = " ".join(lines).strip()
            key, rest = s[0], s[2:].strip()
            lines = [rest] if rest else []
        elif key:
            lines.append(s)
    if key and lines:
        cands[key] = " ".join(lines).strip()
    return cands


def _rewrite(query: str, constraints: list[str]) -> str:
    """Generate three rewrites and return the one the judge selects."""
    viol = "\n".join(f"- {c}" for c in constraints) or "- Improve biological specificity."
    gen_user = f"Current query:\n  {query}\n\nIssues to fix:\n{viol}"
    raw = llm_client.chat(llm_client.MODEL_GENERATOR, _GENERATOR_SYSTEM, gen_user, temperature=0.8)
    cands = _parse_candidates(raw)
    if len(cands) < 2:
        cands = {"A": raw.strip(), "B": raw.strip(), "C": raw.strip()}
    judge_user = ("Constraints:\n" + viol + "\n\n"
                  + "\n".join(f"Candidate {k}:\n  {v}" for k, v in cands.items()))
    try:
        res = llm_client.chat_json(llm_client.MODEL_JUDGE, _JUDGE_SYSTEM, judge_user, temperature=0.0)
        return res.get("selected_query") or cands.get(res.get("selected", "A"), query)
    except Exception:
        return cands.get("A", query)


def _refine_entry(pid: str, entry: dict, acceptable: list[str], n: int, max_rounds: int) -> None:
    """Refine one query until an acceptable entry is reachable by the probe.

    Each run starts from the step-3 draft. Whether the probe always solves the query is
    recorded in ``probe_discriminative`` but does not block acceptance.
    """
    query = entry.get("initial_query") or entry["final_query"]
    entry["opro_history"] = []
    for rnd in range(1, max_rounds + 1):
        summary = run_n_probes(pid, query, acceptable, n=n)
        answerable = summary["gt_in_candidates_rate"] >= _MIN_GT_IN_CAND_RATE
        discriminative = 0 < summary["pass_at_3"] < n
        entry["opro_history"].append({
            "round": rnd, "query": query, "pass_at_n": summary["pass_at_3"], "n": n,
            "gt_in_candidates_rate": summary["gt_in_candidates_rate"],
            "answerable": answerable, "discriminative": discriminative,
            "top_confused": _top_confused(summary)})
        print(f"    round {rnd}: pass@{n}={summary['pass_at_3']} gt_in_cand="
              f"{summary['gt_in_candidates_rate']:.2f} ans={answerable} disc={discriminative}")
        if answerable:
            entry["final_query"], entry["opro_status"] = query, "accepted"
            entry["probe_discriminative"] = discriminative
            return
        query = _rewrite(query, _constraints(summary, n))
        time.sleep(0.5)
    entry["final_query"] = query
    entry["opro_status"] = "hard_fail_unanswerable"
    entry["probe_discriminative"] = False


def main() -> None:
    """Refine the queries in build/query_construction.json."""
    ap = argparse.ArgumentParser(description="Step 4 — trace-driven OPRO (frozen probe)")
    ap.add_argument("--pdb", help="refine only this seed")
    ap.add_argument("--n", type=int, default=3, help="probe runs per round")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0,
                    help="refine only the first N entries (0 = all)")
    args = ap.parse_args()

    if not io_paths.QUERY_CONSTRUCTION.exists():
        sys.exit(f"run 03_query_draft.py first ({io_paths.QUERY_CONSTRUCTION} missing)")
    if not io_paths.ACCEPTABLE_SETS.exists():
        sys.exit(f"run 02_materialize_gt.py first ({io_paths.ACCEPTABLE_SETS} missing)")

    qc = json.loads(io_paths.QUERY_CONSTRUCTION.read_text())
    accept_all = json.loads(io_paths.ACCEPTABLE_SETS.read_text())["proteins"]
    entries = qc["entries"]

    if args.pdb:
        targets = [args.pdb.upper()]
    elif args.limit:
        targets = list(entries.keys())[:args.limit]
    else:
        targets = list(entries.keys())
    for i, pid in enumerate(targets):
        entry = entries.get(pid)
        if entry is None:
            print(f"  [{pid}] not in query_construction.json — skip")
            continue
        acc = accept_all.get(pid, {}).get("acceptable_pdb_ids", [pid])
        print(f"  [{i+1}/{len(targets)}] {pid} refining (|GT|={len(acc)})")
        try:
            _refine_entry(pid, entry, acc, args.n, args.max_rounds)
        except Exception as exc:
            entry["opro_status"] = f"error: {exc}"
            print(f"    ERROR: {exc}")
        io_paths.QUERY_CONSTRUCTION.write_text(json.dumps(qc, ensure_ascii=False, indent=2))
        time.sleep(0.5)

    accepted = sum(1 for e in entries.values() if e.get("opro_status") == "accepted")
    print(f"\nUpdated {io_paths.QUERY_CONSTRUCTION}: {accepted} accepted / {len(entries)} entries")


if __name__ == "__main__":
    main()
