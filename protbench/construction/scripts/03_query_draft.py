#!/usr/bin/env python3
"""Step 3: draft a function-style query for each seed.

The query describes the protein by its biological role and condition and ends with a download
instruction. It must not contain PDB codes, years, author names, resolution values or
experimental-method words. Drafts are written to ``build/query_construction.json``.

Run:  python scripts/03_query_draft.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import io_paths, llm_client, rcsb_client

_PDB_RE = re.compile(r"\b([1-9][A-Z0-9]{3})\b")
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_METHOD_RE = re.compile(r"\b(x-ray|xray|nmr|crystal|resolution|angstrom|å|cryo-?em|diffraction)\b", re.I)

_QUERY_SYSTEM = """\
You are a benchmark query designer. Write a natural-language query describing a protein by its
BIOLOGICAL FUNCTION and CONDITION so that an agent can retrieve its structure.

Rules:
  - 2-4 sentences.
  - Biological function, organism (if distinctive), and functional state/complex form ONLY.
  - NO PDB codes, NO years, NO author names, NO resolution values, NO experimental-method words
    (x-ray, NMR, crystal, resolution, angstrom, cryo-EM).
  - END with exactly: "Please find and download the PDB file."

Output ONLY the query text — no preamble, no labels."""


def _leakage(q: str) -> list[str]:
    """Return the kinds of metadata leaked by a query."""
    v = []
    if _PDB_RE.search(q.upper()):
        v.append("pdb_code")
    if _YEAR_RE.search(q):
        v.append("year")
    if _METHOD_RE.search(q):
        v.append("method_or_resolution")
    return v


_COMPLEX_INSTRUCTION = {
    "required": "This structure is a protein complex — describe the protein as bound to its "
                "partner protein(s) (the title names them).",
    "excluded": "Describe the free / uncomplexed form of the protein.",
    "tolerated": None,
}


def _draft_query(pid: str, spec: dict) -> str:
    """Draft one query from the seed's RCSB metadata and identity specification."""
    summ = rcsb_client.summarize(pid)
    sx = spec.get("state_exclude")
    evidence = "\n".join(f"{k}: {v}" for k, v in {
        "Protein name": summ.get("preferred_name") or summ.get("description"),
        "Organism (drop any strain code / numbers)": spec.get("organism") or summ.get("organism"),
        "Structure title (paraphrase the biology; strip resolution/method/year/PDB-code words)":
            summ.get("title"),
        "Domain (only if the query is about this specific fragment)": spec.get("domain"),
        "WRONG functional state — do NOT describe this; describe its biological opposite instead":
            sx,
        "Complex instruction": _COMPLEX_INSTRUCTION.get(spec.get("complex")),
        "Function keywords": summ.get("keywords") or summ.get("pdbx_keywords"),
    }.items() if v)
    for _ in range(2):
        q = llm_client.chat(llm_client.MODEL_QUERY, _QUERY_SYSTEM, evidence, temperature=0.4).strip()
        if not q.endswith("Please find and download the PDB file."):
            q = q.rstrip(". ") + ". Please find and download the PDB file."
        if not _leakage(q):
            return q
        evidence += f"\n\n(Previous draft leaked {_leakage(q)}; remove it.)"
    return q


def main() -> None:
    """Draft a query for every seed in the identity specification."""
    if not io_paths.GT_SPEC.exists():
        sys.exit(f"gt_spec.json not found at {io_paths.GT_SPEC}; run 01_identity_spec.py first")
    spec_all = json.loads(io_paths.GT_SPEC.read_text())["queries"]

    entries: dict[str, dict] = {}
    for i, (pid, spec) in enumerate(spec_all.items()):
        pid = pid.upper()
        q = _draft_query(pid, spec)
        leak = _leakage(q)
        entries[pid] = {"seed_pdb_id": pid, "initial_query": q, "final_query": q,
                        "opro_history": [], "leakage_flags": leak}
        print(f"  [{i+1}/{len(spec_all)}] {pid} drafted{' LEAK=' + str(leak) if leak else ''}")

    out = {"snapshot": io_paths.PDB_SNAPSHOT_DATE, "n_entries": len(entries), "entries": entries}
    io_paths.QUERY_CONSTRUCTION.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nWrote {io_paths.QUERY_CONSTRUCTION} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
