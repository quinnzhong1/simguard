"""Parsing of agent messages and rendering of verifier feedback."""
import json
import re as _re
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .metrics import pdb_id_from_path
from .prompts import FAIL_ONLY_RETRY_INSTRUCTION
from .tools.evidence import extract_path_from_content

def _summarize_tool_args(args: dict) -> dict:
    """Create a small summary of tool arguments for metrics."""
    summary = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 100:
            summary[k] = v[:100] + "..."
        else:
            summary[k] = v
    return summary


_SIM_LENGTH_PATTERN = _re.compile(
    r"(\d+(?:\.\d+)?)\s*(ps|picosecond|picoseconds|ns|nanosecond|nanoseconds)",
    _re.IGNORECASE,
)


_TEMPERATURE_PATTERN = _re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:K|kelvin)",
)


_N_SIMS_PATTERN = _re.compile(
    r"(\d+)\s*(?:simulation|simulations|run|runs)",
    _re.IGNORECASE,
)


_SIM_REQUESTED_PATTERN = _re.compile(
    r"\b(simulation|simulate|MD|molecular\s+dynamics)\b",
    _re.IGNORECASE,
)


def _parse_sim_params(query: str) -> dict:
    """Extract simulation length (ns), temperature (K) and number of runs from a query."""
    params: dict = {
        "sim_length_ns": 0.1,
        "temperature_K": 300.0,
        "n_sims": 1,
    }

    m = _SIM_LENGTH_PATTERN.search(query)
    if m:
        value = float(m.group(1))
        unit = m.group(2).lower()
        if unit in ("ps", "picosecond", "picoseconds"):
            params["sim_length_ns"] = round(value / 1000.0, 6)
        else:
            params["sim_length_ns"] = value

    m = _TEMPERATURE_PATTERN.search(query)
    if m:
        params["temperature_K"] = float(m.group(1))

    m = _N_SIMS_PATTERN.search(query)
    if m:
        params["n_sims"] = int(m.group(1))

    return params


def _is_sim_requested(query: str) -> bool:
    """Return True if the query asks for a molecular dynamics simulation."""
    return bool(_SIM_REQUESTED_PATTERN.search(query))


def extract_last_download(messages: list) -> tuple:
    """Extract the last download_structure call's PDB ID and file path from messages."""
    tool_calls: dict = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls[tc.get("id", "")] = {
                    "name": tc.get("name", ""),
                    "args": tc.get("args", {}),
                }

    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            continue
        info = tool_calls.get(getattr(msg, "tool_call_id", ""), {})
        if "download_structure" not in info.get("name", ""):
            continue
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        pdb_code = info["args"].get("pdb_code", "")
        if pdb_code and "error" not in content.lower() and "failed" not in content.lower():
            pdb_path = extract_path_from_content(content)
            return pdb_code.upper(), pdb_path
    return None, None


def extract_tavily_info(messages: list):
    """Extract last Tavily tool call query and result count from messages."""
    tool_calls: dict = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls[tc.get("id", "")] = {
                    "name": tc.get("name", ""),
                    "args": tc.get("args", {}),
                }

    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            continue
        info = tool_calls.get(getattr(msg, "tool_call_id", ""), {})
        name = info.get("name", "")
        if "tavily" in name.lower() or ("search" in name.lower() and "pdb" not in name.lower()):
            raw = msg.content if isinstance(msg.content, str) else str(msg.content)
            try:
                raw_results = json.loads(raw)
            except Exception:
                raw_results = []
            return {
                "query": info["args"].get("query", ""),
                "result_count": len(raw_results) if isinstance(raw_results, list) else 0,
            }
    return None


SIM_RESULT_RE = _re.compile(r"Result store in (.+)/output\.dcd")


FeedbackLevel = Literal["fail_only", "blacklist", "reason", "full"]


_LEVEL_RANK = {"fail_only": 0, "blacklist": 1, "reason": 2, "full": 3}


def render_fail_message(level: FeedbackLevel, feedback: Dict[str, Any]) -> str:
    """Return the FAIL message the judge writes into the shared ``messages``."""
    pdb_id = feedback.get("pdb_id")
    if level == "fail_only":
        return "Verifier: FAIL — try again."
    if pdb_id:
        text = f"Verifier: FAIL — {pdb_id} rejected."
        if _LEVEL_RANK[level] >= _LEVEL_RANK["reason"]:
            text += f"\nReason: {feedback.get('reason', '')}"
        if level == "full":
            text += f"\nSuggestion: {feedback.get('query_suggestion') or ''}"
        return text
    text = "Verifier: FAIL — No PDB downloaded."
    if _LEVEL_RANK[level] >= _LEVEL_RANK["reason"]:
        text += f"\nReason: {feedback.get('reason', '')}"
    if level == "full":
        text += f"\nSuggestion: {feedback.get('query_suggestion') or ''}"
    return text


def render_pass_message(level: FeedbackLevel, pdb_id: str, reasoning: str) -> str:
    """Return the PASS message written into ``messages``."""
    if level == "fail_only":
        return f"Verifier: PASS — {pdb_id} accepted."
    return f"Verifier: PASS — {pdb_id} matches the query.\nReasoning: {reasoning}"


def render_researcher_injection(
    level: FeedbackLevel,
    failed_pdb_ids: List[str],
    feedback_history: List[Dict[str, Any]],
    query_history: List[str],
) -> Optional[str]:
    """Return the message injected into the researcher on a retry, or ``None``."""
    if not feedback_history and not failed_pdb_ids:
        return None
    if level == "fail_only":
        return FAIL_ONLY_RETRY_INSTRUCTION if feedback_history else None

    context_parts: List[str] = []
    if failed_pdb_ids:
        context_parts.append(
            f"FAILED PDB IDs — do NOT attempt to download these: "
            f"{', '.join(failed_pdb_ids)}"
        )
    if feedback_history and level == "reason":
        last_fb = feedback_history[-1]
        context_parts.append(
            f"Last verifier failure:\n"
            f"  - PDB tried: {last_fb.get('pdb_id', 'unknown')}\n"
            f"  - Reason: {last_fb.get('reason', '')}"
        )
    if feedback_history and level == "full":
        last_fb = feedback_history[-1]
        context_parts.append(
            f"Last verifier failure:\n"
            f"  - PDB tried: {last_fb.get('pdb_id', 'unknown')}\n"
            f"  - Reason: {last_fb.get('reason', '')}\n"
            f"  - Suggested approach: "
            f"{last_fb.get('query_suggestion', '')}"
        )
    if query_history and level == "full":
        context_parts.append(
            f"Previously used Tavily queries — use DIFFERENT keywords: "
            f"{query_history}"
        )
    return "\n".join(context_parts) if context_parts else None


def dedup_ids(ids: Sequence[Optional[str]]) -> List[str]:
    """Order-preserving de-duplication, dropping empty entries."""
    seen: Dict[str, None] = {}
    for i in ids:
        if i:
            seen.setdefault(i, None)
    return list(seen)


def extract_tavily_queries(messages: Sequence[Any]) -> List[str]:
    """Every Tavily query issued in ``messages``, in call order."""
    queries: List[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if "tavily" in tc.get("name", "").lower():
                    q = (tc.get("args") or {}).get("query")
                    if q:
                        queries.append(q)
    return queries


def render_attempt_summary(attempt_no: int, queries: Sequence[str],
                           pdb_id: Optional[str], pdb_path: Optional[str]) -> str:
    """Return the one line a researcher attempt leaves in the shared history."""
    q = ", ".join(f'"{x}"' for x in queries) if queries else "none"
    got = f"downloaded {pdb_id} ({pdb_path})" if pdb_id else "downloaded nothing"
    return f"Researcher attempt {attempt_no}: Tavily queries: [{q}]; {got}"


def _tool_call_ids(messages: Sequence[Any]) -> set:
    ids = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            ids.update(tc.get("id") for tc in msg.tool_calls if tc.get("id"))
    return ids


def extract_simulate_pdb_ids(messages: Sequence[BaseMessage],
                             exclude_tool_call_ids: Optional[set] = None) -> List[str]:
    """PDB IDs of every ``simulate_structure`` tool call, in order."""
    exclude = exclude_tool_call_ids or set()
    ids: List[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc.get("id") in exclude:
                    continue
                if tc.get("name") == "simulate_structure":
                    pdb_id = pdb_id_from_path((tc.get("args") or {}).get("pdb_file"))
                    if pdb_id:
                        ids.append(pdb_id)
    return ids


def messages_after_last_human(messages: Sequence[Any]) -> List[BaseMessage]:
    """The researcher's own messages for this attempt."""
    msgs = list(messages)
    for i in range(len(msgs) - 1, -1, -1):
        if isinstance(msgs[i], HumanMessage):
            return msgs[i + 1:]
    return msgs


def _format_transcript(messages: Sequence[BaseMessage]) -> str:
    """Return a plain-text transcript of one researcher attempt for the self-check judge."""
    lines: List[str] = []
    for msg in messages:
        role = type(msg).__name__.replace("Message", "")
        content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            calls = "; ".join(f"{tc.get('name')}({json.dumps(tc.get('args', {}))})" for tc in msg.tool_calls)
            content = (content + "\n" if content else "") + f"[tool calls] {calls}"
        lines.append(f"[{role}] {content}")
    return "\n".join(lines)
