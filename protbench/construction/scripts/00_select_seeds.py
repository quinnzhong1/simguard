#!/usr/bin/env python3
"""Step 0: select seed structures.

Five gates, in order:
  1. An LLM nominates candidate PDB entries by biological category; RCSB fills their metadata.
  2. De-duplication: drop candidates whose anchor UniProt already appears in an existing
     benchmark file (``--exclude-benchmark``), and keep candidates mutually exclusive by anchor.
  3. MD tractability: keep short, low-oligomer structures.
  4. Difficulty tag: label the most likely out-of-class distractor mechanism.
  5. Optional pre-screen with the reference probe (``--prescreen``).

Output: ``build/seeds.json``.

Run:  python scripts/00_select_seeds.py --target 120 [--prescreen]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io_paths, llm_client, rcsb_client

MAX_CHAIN_LEN = 220
MAX_PROTEIN_ENTITIES = 2
MAX_CHAIN_INSTANCES = 4

_CATEGORIES = ["enzyme", "structural", "signaling", "dna_binding", "de_novo", "transport",
               "transcription_factor", "immune", "metal_binding", "small_folding_domain"]

_DISTRACTOR_MECHANISMS = ["none", "wrong_organism_paralog", "multi_state", "complex_required",
                          "complex_excluded", "domain_fragment"]

_NOMINATE_SYSTEM = """\
You are assembling a protein-structure retrieval benchmark. Propose representative, well-studied
single-protein PDB entries that are small enough for a short molecular-dynamics simulation
(ideally a single chain under ~220 residues, no exotic cofactor requirement). Give a real,
existing 4-character PDB id for each. Do not repeat ids already listed as excluded.

Respond ONLY with valid JSON:
{"candidates": [{"pdb_id": "1XYZ", "name": "<short protein name>", "category": "<one category>"}]}"""

_DIFFICULTY_SYSTEM = """\
You label the out-of-class distractor mechanism that makes a protein-retrieval query hard — i.e.
what a retrieval agent is most likely to wrongly return instead of the correct structure. Choose
ONE from: none, wrong_organism_paralog (a same-name protein from a different species dominates
search), multi_state (apo/holo, oxy/deoxy, zymogen/active must be disambiguated), complex_required
(the target is only meaningful bound to a partner), complex_excluded (the uncomplexed form is
wanted but complexes dominate), domain_fragment (a specific domain must be separated from the full
protein). Base the label ONLY on the provided metadata.

Respond ONLY with valid JSON: {"mechanism": "<one label>", "reason": "<one sentence>"}"""


def _nominate(target: int) -> list[dict]:
    """Gate 1a — LLM nominates ~target candidates, one focused call per category.

    A single call caps out around ~50 distinct ids, so we batch per category and pass a running
    exclusion list to cut cross-call overlap, accumulating distinct candidates up to ``target``.
    """
    per_cat = max(8, target // len(_CATEGORIES) + 6)
    collected: dict[str, dict] = {}
    for cat in _CATEGORIES:
        if len(collected) >= target:
            break
        exclude = list(collected.keys())
        excl_txt = (" Do NOT propose any of these already-chosen ids: "
                    + ", ".join(exclude[-120:]) + ".") if exclude else ""
        user = (f"Propose {per_cat} distinct representative PDB entries in the '{cat}' category. "
                f"Each must be a small single-protein structure (ideally one chain under ~220 "
                f"residues) suitable for a short MD simulation.{excl_txt}")
        try:
            res = llm_client.chat_json(llm_client.MODEL_SEED, _NOMINATE_SYSTEM, user, temperature=0.7)
            cands = res.get("candidates", [])
        except Exception as exc:
            print(f"[nominate:{cat}] LLM error: {exc}")
            cands = []
        added = 0
        for c in cands:
            pid = str(c.get("pdb_id", "")).strip().upper()
            if len(pid) == 4 and pid not in collected:
                collected[pid] = {"pdb_id": pid, "name": c.get("name", ""),
                                  "category": c.get("category", cat)}
                added += 1
        print(f"[nominate:{cat}] +{added} → pool {len(collected)}")
    return list(collected.values())


def _fill_metadata(cands: list[dict]) -> list[dict]:
    """Gate 1b — fill RCSB metadata; drop ids that do not resolve."""
    filled = []
    for i, c in enumerate(cands):
        summ = rcsb_client.summarize(c["pdb_id"])
        if not summ.get("title"):
            print(f"  [{i+1}/{len(cands)}] {c['pdb_id']} — does not resolve, skip")
            continue
        c = {**c, "anchor_uniprot": [summ["uniprot"]] if summ.get("uniprot") else [],
             "organism": summ.get("organism"), "chain_length": summ.get("sequence_length"),
             "protein_entity_count": summ.get("protein_entity_count"),
             "chain_instance_count": summ.get("chain_instance_count"),
             "keywords": summ.get("keywords") or summ.get("pdbx_keywords"),
             "title": summ.get("title"), "preferred_name": summ.get("preferred_name")}
        filled.append(c)
        print(f"  [{i+1}/{len(cands)}] {c['pdb_id']} {summ.get('organism')} "
              f"len={summ.get('sequence_length')} uni={c['anchor_uniprot']}")
    return filled


def _existing_anchors(path: Path | None) -> set[str]:
    """Return the anchor UniProt accessions of an existing benchmark file."""
    if path is None or not path.exists():
        return set()
    data = json.loads(path.read_text())
    return {a for e in data.get("entries", []) for a in (e.get("anchor_uniprot") or []) if a}


def _dedup_gate(cands: list[dict], existing: set[str]) -> list[dict]:
    """Gate 2: drop anchors already benchmarked and keep candidates unique by anchor."""
    kept, used = [], set()
    for c in cands:
        anchors = {a for a in c.get("anchor_uniprot", []) if a}
        if not anchors:
            c["_drop"] = "no_uniprot_anchor"
            continue
        if anchors & existing:
            c["_drop"] = "anchor_in_existing_benchmark"
            continue
        if anchors & used:
            c["_drop"] = "duplicate_new_anchor"
            continue
        used |= anchors
        kept.append(c)
    return kept


def _md_gate(cands: list[dict]) -> list[dict]:
    """Gate 3 — keep only structures the fixed MD protocol can run cheaply."""
    kept = []
    for c in cands:
        clen = c.get("chain_length")
        n_ent = c.get("protein_entity_count") or 1
        n_inst = c.get("chain_instance_count") or 1
        if clen is None or clen > MAX_CHAIN_LEN:
            c["_drop"] = f"chain_len={clen}>{MAX_CHAIN_LEN}"
            continue
        if n_ent > MAX_PROTEIN_ENTITIES or n_inst > MAX_CHAIN_INSTANCES:
            c["_drop"] = f"oligomer entities={n_ent} instances={n_inst}"
            continue
        kept.append(c)
    return kept


def _difficulty_tag(cands: list[dict]) -> list[dict]:
    """Gate 4 — tag each survivor's distractor mechanism; report the achieved fraction."""
    for c in cands:
        evidence = f"Name: {c.get('preferred_name') or c.get('name')}\nOrganism: {c.get('organism')}\n" \
                   f"Title: {c.get('title')}\nKeywords: {c.get('keywords')}"
        try:
            res = llm_client.chat_json(llm_client.MODEL_SPEC, _DIFFICULTY_SYSTEM, evidence, temperature=0.0)
            mech = res.get("mechanism", "none")
            if mech not in _DISTRACTOR_MECHANISMS:
                mech = "none"
        except Exception:
            mech = "none"
        c["distractor_mechanism"] = mech
    n_hard = sum(1 for c in cands if c.get("distractor_mechanism") != "none")
    frac = n_hard / len(cands) if cands else 0.0
    print(f"[difficulty] {n_hard}/{len(cands)} carry a distractor ({frac:.0%}); target ~50%")
    return cands


def _prescreen(cands: list[dict], n: int) -> list[dict]:
    """Gate 5: probe a simple query and keep candidates solved in some but not all runs.

    No acceptable set exists yet, so only the candidate's own entry counts as correct.
    """
    from reference_agent import run_n_probes
    kept = []
    for c in cands:
        name = c.get("preferred_name") or c.get("name")
        where = f" from {c['organism']}" if c.get("organism") else ""
        prov_query = (f"Find and download the PDB structure of {name}{where}. "
                      "Please find and download the PDB file.")
        proxy = [c["pdb_id"]]
        summary = run_n_probes(c["pdb_id"], prov_query, proxy, n=n)
        pa = summary["pass_at_3"]
        if 0 < pa < n:
            c["prescreen_pass_at_n"] = pa
            kept.append(c)
        else:
            c["_drop"] = f"prescreen_pass@{n}={pa} (0 or trivial)"
            print(f"  [{c['pdb_id']}] pre-screen drop (pass@{n}={pa})")
    return kept


def _to_seed(c: dict) -> dict:
    """Project a surviving candidate into the seeds.json schema."""
    mech = c.get("distractor_mechanism", "none")
    return {
        "seed_pdb_id": c["pdb_id"],
        "name": c.get("preferred_name") or c.get("name") or "",
        "anchor_uniprot": c.get("anchor_uniprot", []),
        "organism": c.get("organism"),
        "domain": "domain" if mech == "domain_fragment" else None,
        "state_form": "state" if mech == "multi_state" else None,
        "complex_form": ("required" if mech == "complex_required"
                         else "excluded" if mech == "complex_excluded" else "tolerated"),
        "complex_required": None,
        "category": c.get("category"),
        "distractor_mechanism": mech,
        "chain_length": c.get("chain_length"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 0 — seed selection")
    ap.add_argument("--target", type=int, default=120, help="candidate pool size to nominate")
    ap.add_argument("--prescreen", action="store_true", help="run the opt-in gate-5 probe pre-screen")
    ap.add_argument("--prescreen-n", type=int, default=3, help="probe runs per candidate in gate 5")
    ap.add_argument("--exclude-benchmark", default=str(io_paths.PUBLISHED_BENCHMARK),
                    help="benchmark file whose anchor accessions are excluded; empty string disables")
    ap.add_argument("--reuse-nominations", action="store_true",
                    help="reuse cached seed_candidates.json instead of calling the LLM again")
    args = ap.parse_args()
    io_paths.ensure_cache()

    if args.reuse_nominations and io_paths.SEED_CANDIDATES.exists():
        nominated = json.loads(io_paths.SEED_CANDIDATES.read_text())["candidates"]
        print(f"[gate1] reusing {len(nominated)} cached nominations")
    else:
        print(f"[gate1] nominating ~{args.target} candidates...")
        nominated = _nominate(args.target)
        io_paths.SEED_CANDIDATES.write_text(json.dumps({"candidates": nominated}, indent=2))
    print(f"[gate1] {len(nominated)} distinct candidate ids")

    filled = _fill_metadata(nominated)
    print(f"[gate1] {len(filled)} resolved in RCSB")

    existing = _existing_anchors(Path(args.exclude_benchmark) if args.exclude_benchmark else None)
    deduped = _dedup_gate(filled, existing)
    print(f"[gate2] {len(deduped)} survive de-duplication")

    tractable = _md_gate(deduped)
    print(f"[gate3] {len(tractable)} survive MD-tractability")

    tagged = _difficulty_tag(tractable)

    survivors = _prescreen(tagged, args.prescreen_n) if args.prescreen else tagged
    if args.prescreen:
        print(f"[gate5] {len(survivors)} survive pre-screen")

    seeds = {c["pdb_id"]: _to_seed(c) for c in survivors}
    funnel = {"nominated": len(nominated), "rcsb_resolvable": len(filled),
              "deduplicated": len(deduped), "md_tractable": len(tractable),
              "selected": len(survivors)}
    out = {"snapshot": io_paths.PDB_SNAPSHOT_DATE, "n_seeds": len(seeds),
           "selection_gates": {"target_pool": args.target, "md_max_chain_len": MAX_CHAIN_LEN,
                               "prescreen": args.prescreen, "funnel": funnel},
           "seeds": seeds}
    io_paths.SEEDS.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nWrote {io_paths.SEEDS} with {len(seeds)} seeds")


if __name__ == "__main__":
    main()
