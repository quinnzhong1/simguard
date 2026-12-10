#!/usr/bin/env python3
"""Step 2: materialize the acceptable set of each seed.

The acceptable set is a deterministic function of the identity specification:

  complex required  ->  entries containing all required UniProt accessions
  otherwise         ->  >=95% sequence cluster of the anchor  ->  coverage filter
                        ->  state_exclude filter  ->  complex-excluded filter

Requires network access to RCSB. Output: ``build/acceptable_sets.json``.

Run:  python scripts/02_materialize_gt.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import coverage_filter, io_paths

io_paths.ensure_cache()
CACHE = str(io_paths.RCSB_CACHE)
COVERAGE_CACHE = io_paths.CACHE / "coverage_entities.json.gz"


def _get(url, body=None, tag="", retries=3):
    """GET or POST a JSON resource through the on-disk cache."""
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", tag or url)[-150:]
    cpath = os.path.join(CACHE, "mat_" + key + ".json")
    if os.path.exists(cpath):
        return json.load(open(cpath))
    last = None
    for a in range(retries):
        try:
            req = (urllib.request.Request(url) if body is None else
                   urllib.request.Request(url, data=json.dumps(body).encode(),
                                          headers={"Content-Type": "application/json"}))
            with urllib.request.urlopen(req, timeout=25) as r:
                d = json.load(r)
            json.dump(d, open(cpath, "w"))
            return d
        except urllib.error.HTTPError as e:
            if e.code == 404:
                json.dump({"__404__": 1}, open(cpath, "w"))
                return {"__404__": 1}
            last = e
        except Exception as e:
            last = e
        time.sleep(1.2 * (a + 1))
    return {"__err__": str(last)}


def entities(pid):
    """All polymer entities of an entry: [{uniprot, organism, seq, is_protein}]."""
    out = []
    for n in (1, 2, 3, 4, 5, 6):
        d = _get(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/{n}", tag=f"poly_{pid}_{n}")
        if d.get("__404__") or d.get("__err__"):
            if n <= 2:
                continue
            break
        ep = d.get("entity_poly", {}) or {}
        seq = ep.get("pdbx_seq_one_letter_code_can", "") or ""
        is_prot = "polypeptide" in (ep.get("rcsb_entity_polymer_type", "") or ep.get("type", "")).lower() \
            or (ep.get("rcsb_entity_polymer_type", "") == "Protein")
        up = ""
        for a in d.get("rcsb_polymer_entity_align", []) or []:
            if a.get("reference_database_name") == "UniProt":
                up = a.get("reference_database_accession", "") or ""
                break
        orgs = [o.get("scientific_name", "") for o in (d.get("rcsb_entity_source_organism") or [])]
        out.append({"uniprot": up, "organism": orgs, "seq": seq, "is_protein": bool(is_prot)})
    return out


def entry_text(pid):
    """Return the title and keywords of an entry."""
    d = _get(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", tag=f"entry_{pid}")
    if d.get("__404__") or d.get("__err__"):
        return {"obsolete": True, "title": "", "keywords": ""}
    return {"obsolete": False,
            "title": (d.get("struct", {}) or {}).get("title", "") or "",
            "keywords": (d.get("struct_keywords", {}) or {}).get("pdbx_keywords", "") or ""}


def anchor_seq(seed, anchor_uniprots):
    """Sequence of the seed entity matching the anchor UniProt (or longest protein)."""
    ents = [e for e in entities(seed) if e["is_protein"] and e["seq"]]
    if anchor_uniprots:
        matching = [e for e in ents if e["uniprot"] in anchor_uniprots]
        if matching:
            return max(matching, key=lambda e: len(e["seq"]))["seq"]
    return max(ents, key=lambda e: len(e["seq"]))["seq"] if ents else ""


def seq_cluster(seq, cutoff, tag):
    """All PDB entries with an entity >=cutoff identical to seq (>=95% == same protein)."""
    if not seq:
        return set()
    body = {"query": {"type": "terminal", "service": "sequence", "parameters": {
        "evalue_cutoff": 1, "identity_cutoff": cutoff, "sequence_type": "protein", "value": seq}},
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": 3000}, "scoring_strategy": "sequence"}}
    d = _get("https://search.rcsb.org/rcsbsearch/v2/query", body=body, tag=f"seqc_{tag}")
    return {r["identifier"].split("_")[0].upper() for r in d.get("result_set", [])}


def uniprot_entries(up):
    """Return every entry that contains the UniProt accession ``up``."""
    body = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "operator": "exact_match", "value": up}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
            "operator": "exact_match", "value": "UniProt"}}]},
        "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 3000}}}
    d = _get("https://search.rcsb.org/rcsbsearch/v2/query", body=body, tag=f"up_{up}")
    return {r["identifier"].upper() for r in d.get("result_set", [])}


def materialize(pdb, spec):
    """Return the acceptable set, the rule text and per-member notes for one seed."""
    anchors = spec.get("anchor_uniprot") or []
    seed = spec.get("anchor_seq_from", pdb)
    cutoff = spec.get("identity_cutoff", 0.95)
    complex_mode = spec.get("complex", "tolerated")

    if complex_mode == "required":
        sets = [uniprot_entries(u) for u in spec["complex_required"]]
        cands = set.intersection(*sets) if sets else set()
        reason = f"complex-required: contains all of {spec['complex_required']}"
    else:
        seq = anchor_seq(seed, anchors)
        cands = seq_cluster(seq, cutoff, pdb)
        reason = ">=%d%% seq cluster of %s" % (int(cutoff * 100), seed)

    cands.add(pdb.upper())
    notes = {}

    if complex_mode != "required":
        min_cov = spec.get("min_coverage", coverage_filter.MIN_COVERAGE)
        records = coverage_filter.fetch_entities(cands | {seed.upper()}, COVERAGE_CACHE)
        kept_ids, decisions = coverage_filter.filter_class(seed, anchors, cands, records, min_cov)
        for c, d in decisions.items():
            if not d.keep:
                h = d.hit
                notes[c] = (f"coverage-filtered ({d.category}; identity {h.identity:.2f}, coverage "
                            f"{h.coverage:.2f})" if h else f"coverage-filtered ({d.category})")
        cands = set(kept_ids) | {pdb.upper()}
        reason += " + coverage >=%d%%" % int(min_cov * 100)

    sx = spec.get("state_exclude")
    if sx:
        pat = re.compile(sx, re.I)
        kept = set()
        for c in cands:
            t = entry_text(c)
            if c == pdb.upper() or not pat.search(t["title"] + " " + t["keywords"]):
                kept.add(c)
            else:
                notes[c] = f"state-excluded (/{sx}/)"
        cands = kept

    if complex_mode == "excluded":
        kept = set()
        anchor_set = set(anchors)
        for c in cands:
            ents = entities(c)
            prot_ups = {e["uniprot"] for e in ents if e["is_protein"] and e["uniprot"]}
            has_nuc = any(not e["is_protein"] for e in ents)
            foreign = bool(prot_ups - anchor_set) if anchor_set else False
            if c == pdb.upper() or (not has_nuc and not foreign):
                kept.add(c)
            else:
                notes[c] = "complex-excluded (foreign partner / nucleic)"
        cands = kept

    return sorted(cands), reason, notes


def main():
    """Materialize every seed in the identity specification."""
    spec_all = json.load(open(io_paths.GT_SPEC))
    queries = spec_all["queries"]
    snapshot = spec_all.get("snapshot", io_paths.PDB_SNAPSHOT_DATE)

    out = {"name": "ProtBench", "artifact": "acceptable_sets",
           "pdb_snapshot_date": snapshot,
           "n_proteins": len(queries), "proteins": {}}
    problems = []
    for pdb, spec in queries.items():
        acc, reason, notes = materialize(pdb, spec)
        acc_set = {x.upper() for x in acc}
        if pdb.upper() not in acc_set:
            problems.append(f"{pdb}: SEED NOT IN ITS OWN GT SET (spec error)")
        out["proteins"][pdb.upper()] = {
            "canonical_uniprot": spec.get("anchor_uniprot"), "organism": spec.get("organism"),
            "domain": spec.get("domain"), "state_exclude": spec.get("state_exclude"),
            "complex": spec.get("complex"), "acceptable_pdb_ids": sorted(acc_set),
            "n_acceptable": len(acc_set), "rule": reason, "snapshot": snapshot,
            "materialization_notes": notes}
        print(f"  {pdb}: n={len(acc_set)} · {reason}")

    json.dump(out, open(io_paths.ACCEPTABLE_SETS, "w"), ensure_ascii=False, indent=2)
    print(f"\nWrote {io_paths.ACCEPTABLE_SETS} ({len(out['proteins'])} proteins), snapshot {snapshot}")
    print("Validation:", "; ".join(problems) if problems else "every seed in its own GT set ✓")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
