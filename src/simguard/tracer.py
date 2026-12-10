"""Callback that writes every LLM input and output and every tool call of a run to ``researcher_trace.jsonl``."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.callbacks.base import BaseCallbackHandler

def _safe_serialize(obj: Any, max_len: int = 0) -> Any:
    """Convert obj to a JSON-safe form, optionally truncating strings."""
    if isinstance(obj, str):
        if max_len and len(obj) > max_len:
            return obj[:max_len] + f"... ({len(obj)} chars total)"
        return obj
    if isinstance(obj, (int, float, bool, type(None))):
        return obj
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v, max_len) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(v, max_len) for v in obj]
    if hasattr(obj, "dict"):
        try:
            return _safe_serialize(obj.dict(), max_len)
        except Exception:
            pass
    return str(obj)


def _format_messages(messages: Sequence) -> List[Dict[str, Any]]:
    """Convert a list of LangChain messages to a readable dict form."""
    formatted = []
    for msg in messages:
        entry: Dict[str, Any] = {
            "type": msg.__class__.__name__,
        }
        content = getattr(msg, "content", "")
        if isinstance(content, str):
            entry["content"] = content
        else:
            entry["content"] = _safe_serialize(content)
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            entry["tool_calls"] = _safe_serialize(tool_calls)
        tc_id = getattr(msg, "tool_call_id", None)
        if tc_id:
            entry["tool_call_id"] = tc_id
        name = getattr(msg, "name", None)
        if name:
            entry["name"] = name
        formatted.append(entry)
    return formatted


class ResearcherTracer(BaseCallbackHandler):
    """Callback handler that traces LLM reasoning and tool I/O to a JSONL file."""

    def __init__(
        self,
        log_dir: str,
        filename: str = "researcher_trace.jsonl",
        console_print: bool = True,
        content_max_len: int = 0,
    ):
        """Open the JSONL trace file in ``log_dir``."""
        super().__init__()
        os.makedirs(log_dir, exist_ok=True)
        self._trace_path = os.path.join(log_dir, filename)
        self._trace_file = open(self._trace_path, "w", encoding="utf-8")
        self._console = console_print
        self._content_max_len = content_max_len

        self._llm_call_count = 0
        self._tool_call_count = 0
        self._call_start_times: Dict[str, float] = {}
        self._active_tools: Dict[str, str] = {}


    def _write(self, event_type: str, data: Dict[str, Any]):
        """Write a single event to the JSONL file and optionally to console."""
        entry = {
            "event": event_type,
            "timestamp": time.time(),
            **data,
        }
        self._trace_file.write(
            json.dumps(entry, default=str, ensure_ascii=False) + "\n"
        )
        self._trace_file.flush()

        if self._console:
            self._print_console(event_type, data)

    def _print_console(self, event_type: str, data: Dict[str, Any]):
        """Print a human-readable summary to stdout."""
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  [TRACE] {event_type}")
        print(sep)

        if event_type == "LLM_INPUT":
            print(f"  LLM call #{data.get('llm_call_index', '?')}")
            msgs = data.get("messages", [])
            for i, m in enumerate(msgs):
                role = m.get("type", "?")
                content = m.get("content", "")
                preview = content[:300] if isinstance(content, str) else str(content)[:300]
                tcs = m.get("tool_calls", None)
                print(f"    [{i}] {role}: {preview}")
                if tcs:
                    print(f"         tool_calls: {json.dumps(tcs, default=str)[:200]}")
            print()

        elif event_type == "LLM_OUTPUT":
            print(f"  LLM call #{data.get('llm_call_index', '?')}")
            content = data.get("content", "")
            if content:
                print(f"  Content: {content[:500]}")
            tcs = data.get("tool_calls", None)
            if tcs:
                for tc in tcs:
                    print(f"  -> Tool call: {tc.get('name', '?')}({json.dumps(tc.get('args', {}), default=str)[:200]})")
            print()

        elif event_type == "TOOL_INPUT":
            tool = data.get("tool_name", "?")
            inp = data.get("input", "")
            print(f"  Tool: {tool}")
            print(f"  Input: {str(inp)[:500]}")
            print()

        elif event_type == "TOOL_OUTPUT":
            tool = data.get("tool_name", "?")
            output = data.get("output", "")
            preview = str(output)[:800]
            print(f"  Tool: {tool}")
            print(f"  Output: {preview}")
            if len(str(output)) > 800:
                print(f"  ... ({len(str(output))} chars total)")
            print()


    def on_chat_model_start(
        self, serialized, messages, *, run_id, **kwargs
    ):
        """Fired when ChatOpenAI is called. Captures full input messages."""
        self._llm_call_count += 1
        self._call_start_times[str(run_id)] = time.time()

        all_msgs = []
        for msg_batch in messages:
            all_msgs.extend(_format_messages(msg_batch))

        self._write("LLM_INPUT", {
            "llm_call_index": self._llm_call_count,
            "messages": (
                _safe_serialize(all_msgs, self._content_max_len)
                if self._content_max_len
                else all_msgs
            ),
        })

    def on_llm_end(self, response, *, run_id, **kwargs):
        """Fired when LLM returns. Captures reasoning text + tool_calls."""
        rid = str(run_id)
        t0 = self._call_start_times.pop(rid, None)
        duration = (time.time() - t0) if t0 else None

        for gen_list in (response.generations or []):
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if not msg:
                    continue
                output: Dict[str, Any] = {
                    "llm_call_index": self._llm_call_count,
                }
                if duration is not None:
                    output["duration_s"] = round(duration, 4)
                if msg.content:
                    output["content"] = (
                        msg.content[:self._content_max_len] + "..."
                        if self._content_max_len and len(msg.content) > self._content_max_len
                        else msg.content
                    )
                else:
                    output["content"] = ""
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    output["tool_calls"] = _safe_serialize(tool_calls)
                self._write("LLM_OUTPUT", output)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._call_start_times.pop(str(run_id), None)
        self._write("LLM_ERROR", {"error": str(error)})


    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        """Fired when a tool is called. Captures tool name + input."""
        self._tool_call_count += 1
        tool_name = serialized.get("name", "unknown")
        self._active_tools[str(run_id)] = tool_name
        self._call_start_times[str(run_id)] = time.time()

        self._write("TOOL_INPUT", {
            "tool_call_index": self._tool_call_count,
            "tool_name": tool_name,
            "input": _safe_serialize(input_str, self._content_max_len),
        })

    def on_tool_end(self, output, *, run_id, **kwargs):
        """Fired when a tool returns. Captures raw output."""
        rid = str(run_id)
        tool_name = self._active_tools.pop(rid, "unknown")
        t0 = self._call_start_times.pop(rid, None)
        duration = (time.time() - t0) if t0 else None

        data: Dict[str, Any] = {
            "tool_call_index": self._tool_call_count,
            "tool_name": tool_name,
            "output": _safe_serialize(output, self._content_max_len),
        }
        if duration is not None:
            data["duration_s"] = round(duration, 4)
        self._write("TOOL_OUTPUT", data)

    def on_tool_error(self, error, *, run_id, **kwargs):
        rid = str(run_id)
        tool_name = self._active_tools.pop(rid, "unknown")
        self._call_start_times.pop(rid, None)
        self._write("TOOL_ERROR", {
            "tool_name": tool_name,
            "error": str(error),
        })


    def close(self):
        """Flush and close the trace file."""
        if self._trace_file and not self._trace_file.closed:
            self._trace_file.close()

    @property
    def trace_path(self) -> str:
        return self._trace_path
