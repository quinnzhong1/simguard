"""One run of the reference probe.

researcher: Tavily web search, extract candidate PDB ids, keep those that exist in RCSB,
            and let an LLM pick one.
verifier:   fetch RCSB metadata for the chosen id and let an LLM return PASS or FAIL.
loop:       on FAIL, search again excluding the rejected ids, up to ``MAX_LOOPS`` times.

No simulation is run.
"""
from __future__ import annotations

import re
from typing import Optional

from utils import llm_client, rcsb_client

from . import config

_PDB_RE = re.compile(r"\b([1-9][A-Z0-9]{3})\b")
_BLOCKLIST = {
    "HTTP", "HTML", "JSON", "RCSB", "NCBI", "UNIP", "PFAM", "SCOP", "CATH", "WHAT",
    "FROM", "WITH", "THAT", "THIS", "HAVE", "WILL", "BEEN", "WERE", "THEY", "THEM", "WHEN",
    "2024", "2025", "2026", "2023", "2022", "2021", "2020",
}
_MAX_VALIDATE = 8


def _tavily_search(query: str, max_results: int) -> str:
    """Run one Tavily search and return the concatenated result text ("" on failure)."""
    try:
        from tavily import TavilyClient
        res = TavilyClient().search(query=query, max_results=max_results)
        parts = [f"{r.get('title', '')} {r.get('content', '')}" for r in res.get("results", [])]
        return "\n".join(parts)
    except Exception:
        pass
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        results = TavilySearchResults(max_results=max_results).invoke({"query": query})
        if isinstance(results, list):
            return "\n".join(f"{r.get('title', '')} {r.get('content', '')}" for r in results
                             if isinstance(r, dict))
        return str(results)
    except Exception:
        return ""


def _extract_candidates(text: str) -> list[str]:
    """Extract deduplicated, plausible PDB ids from raw search text (no validation)."""
    seen: dict[str, None] = {}
    for token in _PDB_RE.findall(text.upper()):
        if token in _BLOCKLIST or not any(c.isalpha() for c in token[1:]):
            continue
        seen.setdefault(token, None)
    return list(seen.keys())


def _validated_candidates(raw_ids: list[str]) -> list[dict]:
    """Keep ids that resolve to a real RCSB entry; attach title + organism for ranking."""
    out: list[dict] = []
    for pid in raw_ids[:_MAX_VALIDATE]:
        summ = rcsb_client.summarize(pid)
        if summ.get("title"):
            out.append({"pdb_id": pid, "title": summ["title"], "organism": summ.get("organism")})
    return out


def _rank_candidate(query: str, cands: list[dict], exclude: set[str]) -> Optional[str]:
    """LLM picks the single best candidate id (excluding already-failed ids)."""
    pool = [c for c in cands if c["pdb_id"] not in exclude]
    if not pool:
        return None
    if len(pool) == 1:
        return pool[0]["pdb_id"]
    listing = "\n".join(f"- {c['pdb_id']}: {c['title']} (organism: {c.get('organism')})" for c in pool)
    user = f"Protein description:\n{query}\n\nCandidates:\n{listing}"
    try:
        res = llm_client.chat_json(config.PROBE_MODEL, config.RESEARCHER_SYSTEM, user,
                                   temperature=config.PROBE_TEMPERATURE)
        chosen = (res.get("chosen_pdb_id") or "").strip().upper()
        if chosen and any(chosen == c["pdb_id"] for c in pool):
            return chosen
    except Exception:
        pass
    return pool[0]["pdb_id"]


def _verify(query: str, pdb_id: str) -> dict:
    """Verifier: judge whether ``pdb_id`` matches the query, grounded in RCSB metadata."""
    summ = rcsb_client.summarize(pdb_id)
    evidence = "\n".join(f"{k}: {v}" for k, v in {
        "PDB id": pdb_id,
        "Title": summ.get("title"),
        "Preferred name": summ.get("preferred_name"),
        "Organism": summ.get("organism"),
        "UniProt": summ.get("uniprot"),
        "Keywords": summ.get("keywords") or summ.get("pdbx_keywords"),
    }.items() if v)
    user = f"User asked for:\n{query}\n\nCandidate RCSB metadata:\n{evidence}"
    try:
        res = llm_client.chat_json(config.PROBE_MODEL, config.VERIFIER_SYSTEM, user,
                                   temperature=config.PROBE_TEMPERATURE)
        verdict = "PASS" if str(res.get("verdict", "")).upper() == "PASS" else "FAIL"
        return {"verdict": verdict, "reason": res.get("reason", "")}
    except Exception as exc:
        return {"verdict": "FAIL", "reason": f"verifier_error: {exc}"}


def probe_once(seed_pdb_id: str, query: str, acceptable_pdb_ids: list[str], run_index: int = 0) -> dict:
    """Run one probe and return its trace."""
    acceptable = {p.upper() for p in acceptable_pdb_ids}
    failed: set[str] = set()
    tavily_queries: list[str] = []
    candidates_per_call: list[list[str]] = []
    verifier_decisions: list[dict] = []
    final_pdb_id: Optional[str] = None

    for loop in range(1, config.MAX_LOOPS + 1):
        if failed:
            search_q = f"{query}\n\n(Exclude these incorrect PDB entries: {', '.join(sorted(failed))}.)"
        else:
            search_q = query
        tavily_queries.append(search_q)

        text = _tavily_search(search_q, config.MAX_TAVILY_RESULTS)
        raw_ids = _extract_candidates(text)
        candidates_per_call.append(raw_ids)
        cands = _validated_candidates(raw_ids)

        chosen = _rank_candidate(query, cands, failed)
        if not chosen:
            break

        decision = _verify(query, chosen)
        verifier_decisions.append({"loop": loop, "verdict": decision["verdict"],
                                   "reason": decision["reason"], "pdb_id": chosen})
        if decision["verdict"] == "PASS":
            final_pdb_id = chosen
            break
        failed.add(chosen)

    return {
        "run_id": f"{seed_pdb_id.upper()}_run{run_index}",
        "final_pdb_id": final_pdb_id,
        "is_correct": bool(final_pdb_id and final_pdb_id.upper() in acceptable),
        "loop_count": len(verifier_decisions),
        "final_outcome": "success" if final_pdb_id else "no_pass",
        "tavily_queries": tavily_queries,
        "candidates_per_call": candidates_per_call,
        "verifier_decisions": verifier_decisions,
        "failed_pdb_ids": sorted(failed),
    }
