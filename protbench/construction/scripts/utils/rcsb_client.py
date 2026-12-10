"""Cached client for the RCSB data and search APIs.

Responses are stored under ``build/cache/rcsb`` so repeated runs are cheap. Used by
seed selection, the identity specification, query drafting and the reference probe.
"""
from __future__ import annotations

import json
import re
import time
from typing import Optional

import requests

from . import io_paths

_BASE = "https://data.rcsb.org/rest/v1/core"
_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
_TIMEOUT = 20
_RETRY_DELAY = 2.0


def _cache_path(tag: str):
    """Return the cache file for a request tag."""
    io_paths.ensure_cache()
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", tag)[-150:]
    return io_paths.RCSB_CACHE / (key + ".json")


def _get(url: str, tag: str) -> dict:
    """GET a JSON resource through the cache."""
    cp = _cache_path("get_" + tag)
    if cp.exists():
        return json.loads(cp.read_text())
    result: dict = {}
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=_TIMEOUT)
            if resp.status_code == 404:
                result = {}
                break
            resp.raise_for_status()
            result = resp.json()
            break
        except requests.RequestException:
            if attempt == 2:
                result = {}
            else:
                time.sleep(_RETRY_DELAY * (attempt + 1))
    cp.write_text(json.dumps(result))
    return result


def _post(payload: dict, tag: str) -> dict:
    """POST a search query through the cache."""
    cp = _cache_path("post_" + tag)
    if cp.exists():
        return json.loads(cp.read_text())
    result: dict = {}
    for attempt in range(3):
        try:
            resp = requests.post(_SEARCH, json=payload, timeout=_TIMEOUT)
            if resp.status_code != 200:
                result = {}
                break
            result = resp.json()
            break
        except requests.RequestException:
            if attempt == 2:
                result = {}
            else:
                time.sleep(_RETRY_DELAY * (attempt + 1))
    cp.write_text(json.dumps(result))
    return result


def fetch_entry(pdb_id: str) -> dict:
    """Fetch entry-level metadata (empty dict if the entry does not exist)."""
    return _get(f"{_BASE}/entry/{pdb_id.upper()}", tag=f"entry_{pdb_id.upper()}")


def protein_entity_uniprots(pdb_id: str) -> list[str]:
    """Return the UniProt accessions of every protein entity of an entry, in order."""
    out: list[str] = []
    seen: set[str] = set()
    for n in range(1, 7):
        d = fetch_polymer_entity(pdb_id, str(n))
        if not d:
            if n <= 2:
                continue
            break
        ep = d.get("entity_poly", {}) or {}
        ptype = (ep.get("rcsb_entity_polymer_type") or ep.get("type") or "").lower()
        if "polypeptide" not in ptype and ptype != "protein":
            continue
        up = ""
        for a in d.get("rcsb_polymer_entity_align", []) or []:
            if a.get("reference_database_name") == "UniProt":
                up = a.get("reference_database_accession", "") or ""
                break
        if up and up not in seen:
            seen.add(up)
            out.append(up)
    return out


def fetch_polymer_entity(pdb_id: str, entity_id: str = "1") -> dict:
    """Fetch polymer entity metadata for one entity of an entry."""
    return _get(f"{_BASE}/polymer_entity/{pdb_id.upper()}/{entity_id}",
                tag=f"poly_{pdb_id.upper()}_{entity_id}")


def exists(pdb_id: str) -> bool:
    """True iff ``pdb_id`` resolves to a real RCSB entry."""
    return bool(fetch_entry(pdb_id))


def summarize(pdb_id: str) -> dict:
    """Return a flat dict of useful fields for a PDB entry (identity + evidence)."""
    entry = fetch_entry(pdb_id)
    entity = fetch_polymer_entity(pdb_id)

    struct = entry.get("struct", {})
    info = entry.get("rcsb_entry_info", {})
    struct_kw = entry.get("struct_keywords") or {}
    poly = entity.get("rcsb_polymer_entity", {})
    src = (entity.get("rcsb_entity_source_organism") or [{}])[0]
    entity_poly = entity.get("entity_poly", {})

    names = (poly.get("rcsb_polymer_name_combined") or {}).get("names") or []
    preferred_name = names[0] if names else poly.get("pdbx_description")

    resolutions = info.get("resolution_combined") or []
    resolution = resolutions[0] if resolutions else None

    seq = entity_poly.get("pdbx_seq_one_letter_code_can") or ""

    uniprot = ""
    for a in entity.get("rcsb_polymer_entity_align", []) or []:
        if a.get("reference_database_name") == "UniProt":
            uniprot = a.get("reference_database_accession", "") or ""
            break

    acc_info = entry.get("rcsb_accession_info") or {}
    dep_date = acc_info.get("deposit_date", "")
    dep_year = int(dep_date[:4]) if dep_date and dep_date[:4].isdigit() else None

    return {
        "pdb_id": pdb_id.upper(),
        "title": struct.get("title"),
        "pdbx_keywords": struct_kw.get("pdbx_keywords"),
        "keywords": struct_kw.get("text"),
        "method": info.get("experimental_method"),
        "resolution_angstrom": resolution,
        "protein_entity_count": info.get("polymer_entity_count_protein"),
        "chain_instance_count": info.get("deposited_polymer_entity_instance_count"),
        "description": poly.get("pdbx_description"),
        "preferred_name": preferred_name,
        "organism": src.get("ncbi_scientific_name"),
        "uniprot": uniprot,
        "sequence_length": len(seq) if seq else None,
        "deposition_year": dep_year,
    }


def search_siblings(pdb_id: str, organism: Optional[str], keywords: Optional[str]) -> list[str]:
    """Return up to 20 entries with the same organism or keywords, excluding ``pdb_id``."""
    must: list[dict] = []
    if organism:
        must.append({"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entity_source_organism.ncbi_scientific_name",
            "operator": "contains_phrase", "value": organism, "negation": False}})
    if keywords:
        kw = keywords.split(",")[0].strip() if "," in keywords else keywords.strip()
        if kw:
            must.append({"type": "terminal", "service": "text", "parameters": {
                "attribute": "struct_keywords.pdbx_keywords",
                "operator": "contains_phrase", "value": kw, "negation": False}})
    if not must:
        return []
    node = must[0] if len(must) == 1 else {"type": "group", "logical_operator": "and", "nodes": must}
    payload = {"query": node, "return_type": "entry", "request_options": {
        "paginate": {"start": 0, "rows": 25},
        "sort": [{"sort_by": "score", "direction": "descending"}]}}
    data = _post(payload, tag=f"siblings_{pdb_id.upper()}")
    ids = [r["identifier"] for r in (data.get("result_set") or []) if r.get("identifier") != pdb_id.upper()]
    return [i.upper() for i in ids[:20]]
