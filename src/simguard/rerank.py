"""Candidate pool and choice resolution of the top-k plus rerank variant."""
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import AIMessage, ToolMessage

from .tools.evidence import extract_path_from_content, format_headers, get_rcsb_metadata, read_pdb_headers
from .tools.md import download_structure

_CANDIDATE_PDB_RE = re.compile(r"\b([1-9][A-Z0-9]{3})\b")


_CANDIDATE_BLOCKLIST = {
    "HTTP", "HTML", "JSON", "RCSB", "NCBI", "UNIP", "PFAM", "SCOP", "CATH", "WHAT",
    "FROM", "WITH", "THAT", "THIS", "HAVE", "WILL", "BEEN", "WERE", "THEY", "THEM", "WHEN",
    "2024", "2025", "2026", "2023", "2022", "2021", "2020",
}


def _tool_call_index(messages: Sequence[Any]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                index[tc.get("id", "")] = {"name": tc.get("name", ""), "args": tc.get("args", {})}
    return index


def extract_successful_downloads(messages: Sequence[Any]) -> List[Tuple[str, str]]:
    """Return every successful ``download_structure`` call as ``(PDB_ID, path)``, deduplicated."""
    calls = _tool_call_index(messages)
    seen: Dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        info = calls.get(getattr(msg, "tool_call_id", ""), {})
        if "download_structure" not in info.get("name", ""):
            continue
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        pdb_code = str((info.get("args") or {}).get("pdb_code", "")).upper()
        if not pdb_code or "error" in content.lower() or "failed" in content.lower():
            continue
        path = extract_path_from_content(content)
        if path and pdb_code not in seen:
            seen[pdb_code] = path
    return list(seen.items())


def extract_surfaced_pdb_ids(messages: Sequence[Any]) -> List[str]:
    """PDB IDs mentioned in the attempt's Tavily results, in order of appearance."""
    calls = _tool_call_index(messages)
    seen: Dict[str, None] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        name = calls.get(getattr(msg, "tool_call_id", ""), {}).get("name", "")
        if "tavily" not in name.lower():
            continue
        text = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
        for token in _CANDIDATE_PDB_RE.findall(text.upper()):
            if token in _CANDIDATE_BLOCKLIST or not any(c.isalpha() for c in token[1:]):
                continue
            seen.setdefault(token, None)
    return list(seen)


def format_candidate_evidence(pdb_path: Optional[str], metadata: Dict[str, Any]) -> str:
    """One candidate's evidence, formatted exactly as the verifier's prompt."""
    return (
        f"PDB Headers:\n{format_headers(read_pdb_headers(pdb_path))}\n\n"
        f"RCSB Metadata:\n{json.dumps(metadata, indent=2)}"
    )


def _download_to_run_dir(pdb_id: str) -> Optional[str]:
    """Download with the researcher's own tool (``pdb-*`` dir under the run dir)."""
    out = str(download_structure.invoke({"pdb_code": pdb_id}))
    if "error" in out.lower() or "failed" in out.lower():
        return None
    return extract_path_from_content(out)


def build_candidate_pool(
    attempt_messages: Sequence[Any],
    k: int,
    fetch_metadata: Callable[[str], Dict[str, Any]] = get_rcsb_metadata,
    download: Callable[[str], Optional[str]] = _download_to_run_dir,
    max_surfaced_checks: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Up to ``k`` candidates: the researcher's downloads first, then Tavily-surfaced IDs."""
    candidates: List[Dict[str, Any]] = []
    drops: List[Dict[str, str]] = []
    taken: set = set()

    for pdb_id, path in extract_successful_downloads(attempt_messages):
        if len(candidates) >= k:
            break
        candidates.append({
            "pdb_id": pdb_id, "source": "downloaded", "path": path,
            "evidence": format_candidate_evidence(path, fetch_metadata(pdb_id)),
        })
        taken.add(pdb_id)

    budget = max_surfaced_checks if max_surfaced_checks is not None else 2 * k
    for pdb_id in extract_surfaced_pdb_ids(attempt_messages):
        if len(candidates) >= k or budget <= 0:
            break
        if pdb_id in taken:
            continue
        budget -= 1
        taken.add(pdb_id)
        metadata = fetch_metadata(pdb_id)
        if metadata.get("error"):
            drops.append({"pdb_id": pdb_id, "reason": f"rcsb: {metadata['error']}"})
            continue
        path = download(pdb_id)
        if not path:
            drops.append({"pdb_id": pdb_id, "reason": "download_failed"})
            continue
        candidates.append({
            "pdb_id": pdb_id, "source": "tavily_surfaced", "path": path,
            "evidence": format_candidate_evidence(path, metadata),
        })

    for i, c in enumerate(candidates, start=1):
        c["rank"] = i
    return candidates, drops


def render_rerank_prompt(query: str, candidates: Sequence[Dict[str, Any]]) -> str:
    """Return the reranker's user message: the query, then every candidate in retrieval order."""
    parts = [f"User query: {query}", "", f"Candidates ({len(candidates)}):"]
    for c in candidates:
        parts += ["", f"[{c['rank']}] PDB ID: {c['pdb_id']}", c["evidence"]]
    return "\n".join(parts)


def resolve_rerank_choice(candidates: Sequence[Dict[str, Any]], proposed: Optional[str],
                          last_download_pdb_id: Optional[str]) -> Tuple[Dict[str, Any], bool]:
    """Map the reranker's answer to a candidate."""
    by_id = {c["pdb_id"]: c for c in candidates}
    chosen = by_id.get((proposed or "").strip().upper())
    if chosen is not None:
        return chosen, False
    return by_id.get((last_download_pdb_id or "").upper(), candidates[0]), True


def rerank_route(routing: str, researcher_calls: int, selected: bool,
                 simulator_calls: int, sim_requested: bool) -> Tuple[str, bool]:
    """Apply the single-commit rule of the rerank variant to the supervisor's routing."""
    blocked = False
    if researcher_calls >= 1:
        if routing == "researcher":
            blocked = True
            routing = "simulator" if selected and simulator_calls == 0 else "FINISH"
        elif routing == "simulator" and not selected:
            routing = "FINISH"
    if routing == "simulator" and not sim_requested:
        routing = "FINISH"
    return routing, blocked
