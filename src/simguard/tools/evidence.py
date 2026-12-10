"""Evidence the verifier reads: PDB header records and RCSB entry metadata."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import requests
from pydantic import BaseModel, Field

RCSB_ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"


def fetch_rcsb_metadata(pdb_id: str, timeout: float = 10.0) -> Dict[str, Any]:
    """Fetch RCSB metadata for one PDB ID; a failure returns a dict with an ``error`` key."""
    try:
        resp = requests.get(RCSB_ENTRY_URL.format(pdb_id=pdb_id), timeout=timeout)
    except requests.RequestException as exc:
        return {"pdb_id": pdb_id, "error": f"RequestException: {exc}"}

    if resp.status_code != 200:
        return {"pdb_id": pdb_id, "error": f"HTTP {resp.status_code}"}

    data = resp.json()
    exptl = data.get("exptl") or []
    return {
        "pdb_id": pdb_id,
        "title": data.get("struct", {}).get("title", "N/A"),
        "keywords": data.get("struct_keywords", {}).get("pdbx_keywords", "N/A"),
        "experimental_method": exptl[0].get("method", "N/A") if exptl else "N/A",
        "polymer_entity_count": data.get("rcsb_entry_info", {}).get("polymer_entity_count", 0),
        "polymer_entity_count_protein": data.get("rcsb_entry_info", {}).get(
            "polymer_entity_count_protein", 0
        ),
        "deposition_date": data.get("rcsb_accession_info", {}).get("deposit_date", "N/A"),
    }


class VerifierOutput(BaseModel):
    """Structured output of the verifier."""

    verdict: Literal["PASS", "FAIL"]
    reasoning: str = Field(description="Step-by-step chain-of-thought analysis")
    reason: str = Field(description="Concise one-sentence reason for the verdict")
    query_suggestion: Optional[str] = Field(
        default=None,
        description="If FAIL: suggested new search keywords or approach for the researcher",
    )


_PDB_HEADER_RECORDS = frozenset({
    "HEADER", "TITLE", "COMPND", "SOURCE", "KEYWDS", "EXPDTA",
})


def read_pdb_headers(pdb_path: Optional[str]) -> Dict[str, str]:
    """Read key header records from a PDB file."""
    if not pdb_path:
        return {}
    p = Path(pdb_path)
    if not p.exists():
        return {}

    headers: Dict[str, List[str]] = {k: [] for k in _PDB_HEADER_RECORDS}
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            record_type = line[:6].strip()
            if record_type in _PDB_HEADER_RECORDS:
                headers[record_type].append(line.strip())
            if record_type in ("ATOM", "HETATM", "MODEL"):
                break

    return {k: " ".join(v) for k, v in headers.items() if v}


def get_rcsb_metadata(pdb_id: str) -> Dict:
    """Fetch RCSB REST API metadata for a PDB ID."""
    return fetch_rcsb_metadata(pdb_id.upper())


def format_headers(headers: Dict[str, str]) -> str:
    """Format PDB header dict as a human-readable string for LLM prompts."""
    if not headers:
        return "(no headers available)"
    lines = []
    for record in ("HEADER", "TITLE", "COMPND", "SOURCE", "KEYWDS", "EXPDTA"):
        if record in headers:
            lines.append(f"{record}: {headers[record]}")
    return "\n".join(lines) if lines else "(no headers available)"


_PDB_PATH_RE = re.compile(r"([^\s'\"]+\.pdb)", re.IGNORECASE)


def extract_path_from_content(content: str) -> Optional[str]:
    """Extract a .pdb file path from a tool result string."""
    m = _PDB_PATH_RE.search(content)
    return m.group(1) if m else None
