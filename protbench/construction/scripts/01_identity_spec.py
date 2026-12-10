#!/usr/bin/env python3
"""Step 1: identity specification for each seed.

For each seed in ``build/seeds.json``:
  anchor_uniprot, organism, domain   are copied from the seed record (automatic).
  state_exclude, complex             are drafted by an LLM from the seed's RCSB title and
                                     keywords and flagged ``needs_review`` for a human.

Output: ``build/gt_spec.json``. Review the flagged fields before running step 2.

Run:  python scripts/01_identity_spec.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import io_paths, llm_client, rcsb_client

_SPEC_SYSTEM = """\
You draft two ground-truth constraint fields for a protein-retrieval benchmark seed, using ONLY the
provided RCSB metadata of THIS structure (title, keywords, name, organism). Be strict: set a
non-default value ONLY when the metadata gives explicit, concrete evidence; otherwise use the
default. A generic biological fact that a protein "usually functions as a complex" or "binds
oxygen" is NOT sufficient — only what this entry's own title/keywords state counts.

  - state_exclude: default null. Set a lowercase regex naming the WRONG functional state to exclude
    ONLY if the title/keywords explicitly name a functional state that has a well-known opposite
    (e.g. this entry is an OXY/oxygen-bound structure -> exclude "deoxy"; this entry is the ACTIVE
    enzyme -> exclude "zymogen|proenzyme"). Never exclude the state THIS structure is in.
  - complex: default "tolerated". Use "required" ONLY if the title/keywords show this structure is a
    specific complex with a NAMED, DIFFERENT partner protein essential to the entry's identity. Use
    "excluded" ONLY if the title/keywords explicitly indicate the free / uncomplexed / apo form.
    When unsure, "tolerated".
  - complex_required: only when complex=="required" — the UniProt accessions the complex must
    contain, and it MUST include at least one partner different from the seed's own anchor UniProt.

Respond ONLY with valid JSON:
{"state_exclude": <string|null>, "complex": "tolerated"|"required"|"excluded",
 "complex_required": <list|null>, "reason": "<one sentence citing the metadata>"}"""


def _draft_spec(seed: dict) -> dict:
    """Draft state_exclude and complex for one seed from its RCSB metadata."""
    pid = seed.get("seed_pdb_id", "")
    summ = rcsb_client.summarize(pid) if pid else {}
    anchors = {a for a in (seed.get("anchor_uniprot") or []) if a}
    evidence = "\n".join(f"{k}: {v}" for k, v in {
        "PDB id": pid,
        "Name": summ.get("preferred_name") or summ.get("description") or seed.get("name"),
        "Title": summ.get("title"),
        "Keywords": summ.get("keywords") or summ.get("pdbx_keywords"),
        "Organism": seed.get("organism") or summ.get("organism"),
        "Anchor UniProt": sorted(anchors),
    }.items() if v)
    try:
        res = llm_client.chat_json(llm_client.MODEL_SPEC, _SPEC_SYSTEM, evidence, temperature=0.0)
        complex_mode = res.get("complex", "tolerated")
        if complex_mode not in ("tolerated", "required", "excluded"):
            complex_mode = "tolerated"
        reason = res.get("reason", "")
        creq = None
        if complex_mode == "required":
            ents = rcsb_client.protein_entity_uniprots(pid)
            partners = [u for u in ents if u not in anchors]
            if partners and len(set(ents)) >= 2:
                creq = ents
                reason = "[complex_required auto-filled from RCSB entities] " + reason
            else:
                complex_mode = "tolerated"
                reason = "[downgraded to tolerated: no distinct protein partner in the structure] " + reason
        return {"state_exclude": res.get("state_exclude"), "complex": complex_mode,
                "complex_required": creq, "reason": reason}
    except Exception as exc:
        return {"state_exclude": None, "complex": "tolerated", "complex_required": None,
                "reason": f"draft_error_defaulted: {exc}"}


def main() -> None:
    """Draft the identity specification for every seed."""
    queries: dict[str, dict] = {}

    if not io_paths.SEEDS.exists():
        sys.exit(f"seeds.json not found at {io_paths.SEEDS}; run 00_select_seeds.py first")
    seeds = json.loads(io_paths.SEEDS.read_text())["seeds"]
    for i, (pid, seed) in enumerate(seeds.items()):
        pid = pid.upper()
        drafted = _draft_spec(seed)
        queries[pid] = {
            "anchor_uniprot": seed.get("anchor_uniprot", []),
            "organism": seed.get("organism"),
            "domain": seed.get("domain"),
            "state_exclude": drafted["state_exclude"],
            "complex": drafted["complex"],
            "complex_required": drafted["complex_required"],
            "needs_review": True,
            "_draft_reason": drafted["reason"],
        }
        print(f"  [{i+1}/{len(seeds)}] {pid} state_exclude={drafted['state_exclude']!r} "
              f"complex={drafted['complex']} (needs review)")

    out = {"snapshot": io_paths.PDB_SNAPSHOT_DATE, "identity_cutoff": 0.95,
           "n_queries": len(queries), "queries": queries}
    io_paths.GT_SPEC.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    n_review = sum(1 for q in queries.values() if q.get("needs_review"))
    print(f"\nWrote {io_paths.GT_SPEC} ({len(queries)} queries; {n_review} rows need "
          f"human review of state_exclude/complex before step 2)")


if __name__ == "__main__":
    main()
