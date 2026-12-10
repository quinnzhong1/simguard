"""Per-run metrics: node invocations, LLM calls and tokens, tool calls, Parsl tasks and MD runs."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.callbacks.base import BaseCallbackHandler

class TeeStream:
    """Write to both a file and the original stream."""

    def __init__(self, original_stream, log_file):
        self.original = original_stream
        self.log_file = log_file

    def write(self, data):
        self.original.write(data)
        self.log_file.write(data)
        self.log_file.flush()

    def flush(self):
        self.original.flush()
        self.log_file.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


class OutputLogger:
    """Context manager to tee stdout/stderr to a log file."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self._log_file = None
        self._orig_stdout = None
        self._orig_stderr = None

    def __enter__(self):
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = TeeStream(self._orig_stdout, self._log_file)
        sys.stderr = TeeStream(self._orig_stderr, self._log_file)
        return self

    def __exit__(self, *args):
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        if self._log_file:
            self._log_file.close()


@dataclass
class RunContext:
    """Paths and start time of one run."""
    run_id: str
    run_dir: str
    metrics_path: str
    log_path: str
    started_at: float
    output_logger: Optional[OutputLogger] = None


class NodeInvocationTracker:
    """Context manager that tracks a single node invocation."""

    def __init__(self, collector: "MetricsCollector", node_name: str, **extra):
        self.collector = collector
        self.node_name = node_name
        self.extra = extra
        self.start_time: Optional[float] = None
        self.invocation_data: Dict[str, Any] = {}
        self.tool_calls: List[Dict[str, Any]] = []
        self.llm_calls: List[Dict[str, Any]] = []
        self._tool_call_counter = 0
        self._llm_call_counter = 0
        self._inside_tool: Optional[str] = None

    def __enter__(self):
        self.start_time = time.time()
        self.invocation_data["timestamp"] = self.start_time
        self.collector._active_tracker = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - (self.start_time or time.time())
        self.invocation_data["duration_s"] = round(duration, 4)
        self.invocation_data["tool_calls"] = self.tool_calls
        self.invocation_data["llm_calls"] = self.llm_calls
        self.collector._record_invocation(self.node_name, self.invocation_data, self.extra)
        self.collector._active_tracker = None
        return False

    def set_data(self, **kwargs):
        """Set arbitrary key-value pairs on this invocation's data."""
        self.invocation_data.update(kwargs)

    def record_tool_call(self, tool_name: str, duration_s: float,
                         input_summary: Optional[Dict] = None,
                         output_summary: Optional[Dict] = None,
                         internal_llm: Optional[Dict] = None,
                         error: Optional[str] = None):
        """Record a tool call within this node invocation."""
        self._tool_call_counter += 1
        entry: Dict[str, Any] = {
            "tool_name": tool_name,
            "call_index": self._tool_call_counter,
            "timestamp": time.time(),
            "duration_s": round(duration_s, 4),
        }
        if input_summary is not None:
            entry["input_summary"] = input_summary
        if output_summary is not None:
            entry["output_summary"] = output_summary
        if internal_llm is not None:
            entry["internal_llm_call"] = internal_llm
        if error is not None:
            entry["error"] = error
        self.tool_calls.append(entry)

    def record_llm_call(self, duration_s: float, prompt_tokens: int = 0,
                        completion_tokens: int = 0, purpose: str = "auto"):
        """Record an LLM call within this node invocation."""
        self._llm_call_counter += 1
        total_tokens = prompt_tokens + completion_tokens
        if purpose == "auto":
            purpose = f"tool_internal_llm:{self._inside_tool}" if self._inside_tool else "agent_reasoning"
        self.llm_calls.append({
            "call_id": self._llm_call_counter,
            "timestamp": time.time(),
            "duration_s": round(duration_s, 4),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "purpose": purpose,
        })


class BaseMetricsCollector:
    """Thread-safe per-node metrics collector that writes ``metrics.json``."""

    def __init__(self):
        self._lock = threading.RLock()
        self.ctx: Optional[RunContext] = None
        self._active_tracker: Optional[NodeInvocationTracker] = None
        self._step_counter = 0
        self._invocation_counters: Dict[str, int] = {}

        self.data: Dict[str, Any] = {
            "meta": {},
            "workflow": {
                "traversal_path": [],
                "total_steps": 0,
                "node_visit_counts": {
                    "manager": 0,
                    "researcher": 0,
                    "critic": 0,
                    "simulator": 0,
                },
            },
            "nodes": {
                "manager": self._empty_node_data(),
                "researcher": self._empty_node_data(),
                "critic": self._empty_node_data_critic(),
                "simulator": self._empty_node_data(),
            },
            "aggregated": {},
            "parsl": {
                "total_tasks": 0,
                "completed_tasks": 0,
                "failed_tasks": 0,
                "task_execution_times": [],
                "queue_wait_times": [],
                "error_types": {},
                "worker_task_counts": {},
            },
            "md": {"runs": []},
            "events": [],
        }

    @staticmethod
    def _empty_node_data() -> Dict[str, Any]:
        return {
            "total_activations": 0,
            "total_time_s": 0.0,
            "total_llm_calls": 0,
            "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
            "total_tool_calls": 0,
            "invocations": [],
        }

    @staticmethod
    def _empty_node_data_critic() -> Dict[str, Any]:
        return {
            "total_activations": 0,
            "total_time_s": 0.0,
            "total_llm_calls": 0,
            "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
            "total_tool_calls": 0,
            "phase_1": {"activations": 0, "total_time_s": 0.0, "invocations": []},
            "phase_2": {"activations": 0, "total_time_s": 0.0, "invocations": []},
        }


    def start(self, base_dir: Optional[str] = None, run_id: Optional[str] = None) -> RunContext:
        with self._lock:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = run_id or f"run-{ts}-{uuid.uuid4()}"
            base_dir = base_dir or os.path.abspath("runs")
            os.makedirs(base_dir, exist_ok=True)
            run_dir = os.path.join(base_dir, run_id)
            os.makedirs(run_dir, exist_ok=True)

            os.environ["SIMGUARD_RUN_DIR"] = run_dir

            self.ctx = RunContext(
                run_id=run_id,
                run_dir=run_dir,
                metrics_path=os.path.join(run_dir, "metrics.json"),
                log_path=os.path.join(run_dir, "mas_output.txt"),
                started_at=time.time(),
            )
            self.data["meta"] = {
                "run_id": run_id,
                "run_dir": run_dir,
                "started_at": self.ctx.started_at,
            }
            return self.ctx

    def finalize(self):
        with self._lock:
            if not self.ctx:
                return
            self.data["meta"]["ended_at"] = time.time()
            self.data["meta"]["total_duration_s"] = round(
                self.data["meta"]["ended_at"] - self.data["meta"].get("started_at", self.data["meta"]["ended_at"]),
                4,
            )
            self.data["workflow"]["total_steps"] = self._step_counter
            self._compute_aggregated()
            self._flush()

    def set_meta(self, **kwargs):
        """Set metadata fields (original_query, llm_model, etc.)."""
        with self._lock:
            self.data["meta"].update(kwargs)


    def track_node(self, node_name: str, **extra) -> NodeInvocationTracker:
        """Return a context manager that tracks a single node invocation."""
        return NodeInvocationTracker(self, node_name, **extra)

    def _record_invocation(self, node_name: str, invocation_data: Dict[str, Any], extra: Dict[str, Any]):
        """Called by NodeInvocationTracker.__exit__ to store invocation data."""
        with self._lock:
            self._step_counter += 1
            self._invocation_counters[node_name] = self._invocation_counters.get(node_name, 0) + 1
            inv_id = self._invocation_counters[node_name]
            invocation_data["invocation_id"] = inv_id

            traversal_entry: Dict[str, Any] = {
                "step": self._step_counter,
                "node": node_name,
                "timestamp": invocation_data.get("timestamp", time.time()),
                "duration_s": invocation_data.get("duration_s", 0.0),
            }
            if "routing_decision" in invocation_data:
                traversal_entry["routing_decision"] = invocation_data["routing_decision"]
            if "workflow_phase" in invocation_data:
                traversal_entry["workflow_phase"] = invocation_data["workflow_phase"]
            if extra.get("critic_phase"):
                traversal_entry["critic_phase"] = extra["critic_phase"]

            self.data["workflow"]["traversal_path"].append(traversal_entry)
            self.data["workflow"]["node_visit_counts"][node_name] = (
                self.data["workflow"]["node_visit_counts"].get(node_name, 0) + 1
            )

            inv_llm_calls = invocation_data.get("llm_calls", [])
            inv_tool_calls = invocation_data.get("tool_calls", [])
            inv_prompt_tokens = sum(c.get("prompt_tokens", 0) for c in inv_llm_calls)
            inv_completion_tokens = sum(c.get("completion_tokens", 0) for c in inv_llm_calls)
            inv_total_tokens = inv_prompt_tokens + inv_completion_tokens

            if node_name == "critic" and extra.get("critic_phase"):
                phase_key = extra["critic_phase"]
                critic_data = self.data["nodes"]["critic"]
                critic_data["total_activations"] += 1
                critic_data["total_time_s"] = round(critic_data["total_time_s"] + invocation_data.get("duration_s", 0), 4)
                critic_data["total_llm_calls"] += len(inv_llm_calls)
                critic_data["total_tokens"]["prompt"] += inv_prompt_tokens
                critic_data["total_tokens"]["completion"] += inv_completion_tokens
                critic_data["total_tokens"]["total"] += inv_total_tokens
                critic_data["total_tool_calls"] += len(inv_tool_calls)

                phase_data = critic_data.get(phase_key, {"activations": 0, "total_time_s": 0.0, "invocations": []})
                phase_data["activations"] += 1
                phase_data["total_time_s"] = round(phase_data["total_time_s"] + invocation_data.get("duration_s", 0), 4)
                phase_data["invocations"].append(invocation_data)
            else:
                node_data = self.data["nodes"].setdefault(node_name, self._empty_node_data())
                node_data["total_activations"] += 1
                node_data["total_time_s"] = round(node_data["total_time_s"] + invocation_data.get("duration_s", 0), 4)
                node_data["total_llm_calls"] += len(inv_llm_calls)
                node_data["total_tokens"]["prompt"] += inv_prompt_tokens
                node_data["total_tokens"]["completion"] += inv_completion_tokens
                node_data["total_tokens"]["total"] += inv_total_tokens
                node_data["total_tool_calls"] += len(inv_tool_calls)
                node_data["invocations"].append(invocation_data)

            self.data["events"].append({
                "t": invocation_data.get("timestamp", time.time()),
                "kind": "node_start",
                "node": node_name,
                "step": self._step_counter,
            })
            end_t = invocation_data.get("timestamp", time.time()) + invocation_data.get("duration_s", 0)
            event_end: Dict[str, Any] = {
                "t": end_t,
                "kind": "node_end",
                "node": node_name,
                "step": self._step_counter,
            }
            if "routing_decision" in invocation_data:
                event_end["routing"] = invocation_data["routing_decision"]
            self.data["events"].append(event_end)

            for tc in inv_tool_calls:
                self.data["events"].append({
                    "t": tc.get("timestamp", time.time()),
                    "kind": "tool_call",
                    "node": node_name,
                    "tool": tc.get("tool_name", "unknown"),
                })

            self._flush()


    def _record_global_llm_call(self, duration_s: float, prompt_tokens: int, completion_tokens: int):
        """Record an LLM call at the global level (also recorded per-node by tracker)."""
        pass


    def parsl_task_submitted(self, tool: str, executor_label: Optional[str]):
        with self._lock:
            self.data["parsl"]["total_tasks"] += 1
            if executor_label:
                self.data["parsl"]["worker_task_counts"].setdefault(executor_label, 0)
                self.data["parsl"]["worker_task_counts"][executor_label] += 1
            self.data["events"].append({"t": time.time(), "kind": "parsl_task_submitted", "tool": tool, "executor": executor_label})
            self._flush()

    def parsl_task_finished(self, ok: bool, duration_s: float, err_type: Optional[str] = None, queue_wait_s: float = 0.0):
        with self._lock:
            if ok:
                self.data["parsl"]["completed_tasks"] += 1
            else:
                self.data["parsl"]["failed_tasks"] += 1
                if err_type:
                    et = self.data["parsl"]["error_types"]
                    et[err_type] = et.get(err_type, 0) + 1
            self.data["parsl"]["task_execution_times"].append(duration_s)
            if queue_wait_s is not None:
                self.data["parsl"]["queue_wait_times"].append(queue_wait_s)
            self._flush()


    def md_run(self, work_dir: str, params: Dict[str, Any], success: bool, duration_s: float,
               output_files: Dict[str, Any], last_log: Optional[str]):
        with self._lock:
            self.data["md"]["runs"].append({
                "work_dir": work_dir,
                "params": params,
                "success": success,
                "duration_s": duration_s,
                "output_files": output_files,
                "last_log": last_log,
            })
            self._flush()


    def agent_activate(self, agent_name: str):
        """No-op shim for backward compatibility. Node activation is tracked via track_node()."""
        pass

    def agent_llm_call(self, duration_s: float, prompt_tokens: Optional[int], completion_tokens: Optional[int]):
        """No-op shim. LLM calls are tracked via WorkflowMetricsCallback + NodeInvocationTracker."""
        pass

    def agent_tool_call(self, name: str, args: Dict[str, Any], started_at: float, duration_s: float):
        """No-op shim. Tool calls are tracked via NodeInvocationTracker.record_tool_call()."""
        pass

    def add_event(self, kind: str, payload: Dict[str, Any]):
        with self._lock:
            self.data["events"].append({"t": time.time(), "kind": kind, **payload})
            self._flush()

    def query_analysis(self, query: str, result: Dict[str, Any], duration_s: float):
        """No-op shim. Query analysis tracked via tool call recording."""
        pass


    def _compute_aggregated(self):
        """Compute aggregated metrics across all nodes."""
        total_llm_calls = 0
        total_prompt = 0
        total_completion = 0
        total_tool_calls = 0
        total_tool_time = 0.0
        total_node_time = 0.0
        llm_calls_by_node: Dict[str, int] = {}
        tokens_by_node: Dict[str, Dict[str, int]] = {}
        tool_calls_by_node: Dict[str, int] = {}
        time_by_node: Dict[str, float] = {}

        for node_name, node_data in self.data["nodes"].items():
            n_llm = node_data.get("total_llm_calls", 0)
            n_tools = node_data.get("total_tool_calls", 0)
            tok = node_data.get("total_tokens", {})
            t_s = node_data.get("total_time_s", 0.0)

            total_llm_calls += n_llm
            total_prompt += tok.get("prompt", 0)
            total_completion += tok.get("completion", 0)
            total_tool_calls += n_tools
            total_node_time += t_s

            llm_calls_by_node[node_name] = n_llm
            tokens_by_node[node_name] = {
                "prompt": tok.get("prompt", 0),
                "completion": tok.get("completion", 0),
                "total": tok.get("total", 0),
            }
            tool_calls_by_node[node_name] = n_tools
            time_by_node[node_name] = round(t_s, 4)

            if node_name == "critic":
                for phase_key in ("phase_1", "phase_2"):
                    phase_data = node_data.get(phase_key, {})
                    for inv in phase_data.get("invocations", []):
                        for tc in inv.get("tool_calls", []):
                            total_tool_time += tc.get("duration_s", 0.0)
            else:
                for inv in node_data.get("invocations", []):
                    for tc in inv.get("tool_calls", []):
                        total_tool_time += tc.get("duration_s", 0.0)

        self.data["aggregated"] = {
            "total_llm_calls": total_llm_calls,
            "total_tokens": {
                "prompt": total_prompt,
                "completion": total_completion,
                "total": total_prompt + total_completion,
            },
            "total_tool_calls": total_tool_calls,
            "total_tool_time_s": round(total_tool_time, 4),
            "total_node_time_s": round(total_node_time, 4),
            "llm_calls_by_node": llm_calls_by_node,
            "tokens_by_node": tokens_by_node,
            "tool_calls_by_node": tool_calls_by_node,
            "time_by_node": time_by_node,
        }


    def _flush(self):
        if not self.ctx:
            return
        try:
            with open(self.ctx.metrics_path, "w") as f:
                json.dump(self.data, f, indent=2, default=str)
        except Exception:
            pass


class BaseMetricsCallback(BaseCallbackHandler):
    """LLM callback that attributes calls and tokens to the active node."""

    def __init__(self, collector: Optional[BaseMetricsCollector] = None):
        super().__init__()
        self.collector = collector
        self._call_start_times: Dict[str, float] = {}

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._call_start_times[str(run_id)] = time.time()

    def on_llm_end(self, response, *, run_id, **kwargs):
        t0 = self._call_start_times.pop(str(run_id), time.time())
        duration = time.time() - t0

        pt, ct = 0, 0

        if hasattr(response, "llm_output") and response.llm_output:
            token_usage = response.llm_output.get("token_usage", {})
            pt = token_usage.get("prompt_tokens", 0) or 0
            ct = token_usage.get("completion_tokens", 0) or 0

        if pt == 0 and ct == 0:
            for gen_list in (response.generations or []):
                for gen in gen_list:
                    info = getattr(gen, "generation_info", None) or {}
                    pt = pt or info.get("prompt_tokens", 0) or 0
                    ct = ct or info.get("completion_tokens", 0) or 0
                    usage = info.get("usage", {})
                    pt = pt or usage.get("prompt_tokens", 0) or 0
                    ct = ct or usage.get("completion_tokens", 0) or 0

        if pt == 0 and ct == 0:
            for gen_list in (response.generations or []):
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    if msg:
                        meta = getattr(msg, "response_metadata", {}) or {}
                        usage = meta.get("token_usage", {})
                        pt = pt or usage.get("prompt_tokens", 0) or 0
                        ct = ct or usage.get("completion_tokens", 0) or 0

        tracker = self.collector._active_tracker
        if tracker:
            tracker.record_llm_call(duration, pt, ct)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._call_start_times.pop(str(run_id), None)


_PDB_ID_IN_PATH_RE = re.compile(r"([0-9][A-Za-z0-9]{3})\.pdb$", re.IGNORECASE)


def pdb_id_from_path(pdb_file: Optional[str]) -> Optional[str]:
    """Return the upper-cased 4-character PDB ID encoded in a ``.pdb`` path."""
    if not pdb_file:
        return None
    base = os.path.basename(str(pdb_file).strip().strip("'\""))
    m = _PDB_ID_IN_PATH_RE.search(base)
    if m:
        return m.group(1).upper()
    stem = os.path.splitext(base)[0]
    return stem.upper() or None


class MetricsCollector(BaseMetricsCollector):
    """Metrics collector for the manager, researcher, verifier and simulator nodes."""

    def __init__(self) -> None:
        super().__init__()
        self.data["workflow"]["node_visit_counts"] = {
            "manager": 0,
            "researcher": 0,
            "verifier": 0,
            "simulator": 0,
        }
        self.data["nodes"] = {
            "manager": self._empty_node_data(),
            "researcher": self._empty_node_data(),
            "verifier": self._empty_node_data(),
            "simulator": self._empty_node_data(),
        }
        self.anthropic_cache_tokens: Dict[str, Dict[str, int]] = {}

    def record_cache_tokens(self, node: str, cache_read: int, cache_creation: int) -> None:
        """Accumulate Anthropic prompt-cache token counts for ``node``."""
        if not (cache_read or cache_creation):
            return
        with self._lock:
            d = self.anthropic_cache_tokens.setdefault(node, {"cache_read": 0, "cache_creation": 0})
            d["cache_read"] += int(cache_read)
            d["cache_creation"] += int(cache_creation)

    def _compute_aggregated(self) -> None:
        """Compute run-level aggregates: tokens, searches, downloads, verdicts and committed structure."""
        super()._compute_aggregated()
        if self.anthropic_cache_tokens:
            self.data["aggregated"]["anthropic_cache_tokens_by_node"] = {
                k: dict(v) for k, v in self.anthropic_cache_tokens.items()
            }

        sim_length_ps: Optional[float] = None
        verification_loop_count = 0
        max_loops_reached = False
        for inv in self.data["nodes"].get("manager", {}).get("invocations", []):
            if inv.get("sim_length_ps") is not None:
                sim_length_ps = float(inv["sim_length_ps"])
            lc = inv.get("loop_count", 0)
            if lc:
                verification_loop_count = max(verification_loop_count, int(lc))
            if inv.get("reason") == "max_loops_reached":
                max_loops_reached = True

        tavily_call_count = 0
        tavily_searches: List[str] = []
        download_attempt_pdb_ids: List[str] = []
        download_success_count = 0
        final_pdb_id: Optional[str] = None
        for inv in self.data["nodes"].get("researcher", {}).get("invocations", []):
            for tc in inv.get("tool_calls", []):
                tool_name = tc.get("tool_name", "")
                in_s = tc.get("input_summary") or {}
                out_s = tc.get("output_summary") or {}
                if "tavily" in tool_name.lower() or "search" in tool_name.lower():
                    tavily_call_count += 1
                    if in_s.get("query"):
                        tavily_searches.append(in_s["query"])
                if "download_structure" in tool_name:
                    pdb_id = in_s.get("pdb_id") or in_s.get("pdb_code", "")
                    if pdb_id:
                        download_attempt_pdb_ids.append(str(pdb_id).upper())
                        final_pdb_id = str(pdb_id).upper()
                    if out_s.get("success"):
                        download_success_count += 1

        verifier_verdicts: List[Dict[str, Any]] = []
        verified_pdb_id: Optional[str] = None
        for inv in self.data["nodes"].get("verifier", {}).get("invocations", []):
            verdict = inv.get("verdict", "")
            pdb_id_v = inv.get("pdb_id", "")
            if verdict == "PASS":
                verified_pdb_id = pdb_id_v or verified_pdb_id
            verifier_verdicts.append({
                "pdb_id": pdb_id_v,
                "verdict": verdict,
                "judge": inv.get("judge"),
                "reason": inv.get("reason", ""),
            })

        simulate_pdb_ids: List[str] = []
        for inv in self.data["nodes"].get("simulator", {}).get("invocations", []):
            simulate_pdb_ids.extend(inv.get("simulate_pdb_ids") or [])

        agg = self.data["aggregated"]
        agg["verification_loop_count"] = verification_loop_count
        agg["max_loops_reached"] = max_loops_reached
        agg["tavily_call_count"] = tavily_call_count
        agg["tavily_searches"] = tavily_searches
        agg["download_attempt_count"] = len(download_attempt_pdb_ids)
        agg["download_attempt_pdb_ids"] = download_attempt_pdb_ids
        agg["download_success_count"] = download_success_count
        agg["final_pdb_id"] = final_pdb_id
        agg["verifier_call_count"] = len(verifier_verdicts)
        agg["verification_pass_count"] = sum(v["verdict"] == "PASS" for v in verifier_verdicts)
        agg["verification_fail_count"] = sum(v["verdict"] == "FAIL" for v in verifier_verdicts)
        agg["verifier_verdicts"] = verifier_verdicts
        agg["attempts"] = [
            {"pdb_id": v["pdb_id"], "verdict": v["verdict"], "judge": v["judge"]}
            for v in verifier_verdicts
        ]
        agg["verified_pdb_id"] = verified_pdb_id
        agg["simulate_pdb_ids"] = simulate_pdb_ids
        agg["committed_pdb_id"] = simulate_pdb_ids[0] if simulate_pdb_ids else None
        if sim_length_ps is not None:
            agg["sim_length_ps"] = sim_length_ps

        nodes = self.data["nodes"]
        if "reranker" in nodes or "candidate_pool" in nodes:
            pool_invs = nodes.get("candidate_pool", {}).get("invocations", [])
            rr_invs = nodes.get("reranker", {}).get("invocations", [])
            pool = pool_invs[-1] if pool_invs else {}
            rr = rr_invs[-1] if rr_invs else {}
            agg["rerank"] = {
                "candidates": pool.get("candidates", []),
                "n_candidates": pool.get("n_candidates", 0),
                "n_downloaded": pool.get("n_downloaded", 0),
                "n_surfaced": pool.get("n_surfaced", 0),
                "pool_drops": pool.get("pool_drops", []),
                "chosen_pdb_id": rr.get("chosen_pdb_id"),
                "chosen_rank": rr.get("chosen_rank"),
                "proposed_pdb_id": rr.get("proposed_pdb_id"),
                "rerank_fallback": rr.get("rerank_fallback"),
                "reason": rr.get("reason", ""),
            }
            agg["reroute_blocked_count"] = sum(
                bool(inv.get("reroute_blocked"))
                for inv in nodes.get("manager", {}).get("invocations", [])
            )

        r_invs = nodes.get("researcher", {}).get("invocations", [])
        if any("attempt_summary" in inv for inv in r_invs):
            v_invs = nodes.get("verifier", {}).get("invocations", [])
            records = []
            for i, inv in enumerate(v_invs, start=1):
                rec = {
                    "attempt": inv.get("attempt_no", i),
                    "pdb_id": inv.get("pdb_id"),
                    "verdict": inv.get("verdict"),
                    "reason": inv.get("reason", ""),
                }
                for key in ("missing_conditions", "search_terms", "conditions_fallback", "conditions_error"):
                    if key in inv:
                        rec[key] = inv[key]
                records.append(rec)
            agg["compact"] = {
                "feedback_style": next((inv.get("feedback_style") for inv in v_invs
                                        if inv.get("feedback_style")), None),
                "records": records,
                "attempt_summaries": [inv.get("attempt_summary") for inv in r_invs],
                "no_download_count": sum(inv.get("reason") == "no_download" for inv in v_invs),
                "conditions_fallback_count": sum(bool(inv.get("conditions_fallback")) for inv in v_invs),
                "researcher_max_prompt_tokens": max(
                    (c.get("prompt_tokens", 0) for inv in r_invs for c in inv.get("llm_calls", [])),
                    default=0,
                ),
            }


METRICS: MetricsCollector = MetricsCollector()


def extract_token_usage(response: Any) -> Tuple[int, int]:
    """Return ``(prompt_tokens, completion_tokens)`` reported by an OpenAI or Anthropic result."""
    pt, ct = 0, 0
    llm_output = getattr(response, "llm_output", None) or {}
    token_usage = llm_output.get("token_usage", {}) or {}
    pt = token_usage.get("prompt_tokens", 0) or 0
    ct = token_usage.get("completion_tokens", 0) or 0

    generations = [g for gl in (getattr(response, "generations", None) or []) for g in gl]
    if pt == 0 and ct == 0:
        for gen in generations:
            info = getattr(gen, "generation_info", None) or {}
            pt = pt or info.get("prompt_tokens", 0) or 0
            ct = ct or info.get("completion_tokens", 0) or 0
            usage = info.get("usage", {}) or {}
            pt = pt or usage.get("prompt_tokens", 0) or 0
            ct = ct or usage.get("completion_tokens", 0) or 0
    if pt == 0 and ct == 0:
        for gen in generations:
            meta = getattr(getattr(gen, "message", None), "response_metadata", None) or {}
            usage = meta.get("token_usage", {}) or {}
            pt = pt or usage.get("prompt_tokens", 0) or 0
            ct = ct or usage.get("completion_tokens", 0) or 0
    if pt == 0 and ct == 0:
        for gen in generations:
            usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
            pt = pt or usage.get("input_tokens", 0) or 0
            ct = ct or usage.get("output_tokens", 0) or 0
    if pt == 0 and ct == 0:
        usage = llm_output.get("usage", {}) or {}
        if isinstance(usage, dict):
            pt = usage.get("input_tokens", 0) or 0
            ct = usage.get("output_tokens", 0) or 0
    return int(pt), int(ct)


def extract_cache_tokens(response: Any) -> Tuple[int, int]:
    """Return the Anthropic prompt-cache ``(cache_read, cache_creation)`` tokens of one call."""
    read, creation = 0, 0
    for gl in getattr(response, "generations", None) or []:
        for gen in gl:
            usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
            details = usage.get("input_token_details", {}) or {}
            read += int(details.get("cache_read", 0) or 0)
            creation += int(details.get("cache_creation", 0) or 0)
    return read, creation


class MetricsCallback(BaseMetricsCallback):
    """LLM callback that records calls and tokens under the active node."""

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        """Record one LLM call under the active node tracker."""
        t0 = self._call_start_times.pop(str(run_id), time.time())
        duration = time.time() - t0
        pt, ct = extract_token_usage(response)
        tracker = self.collector._active_tracker
        if tracker:
            tracker.record_llm_call(duration, pt, ct)
            read, creation = extract_cache_tokens(response)
            if (read or creation) and hasattr(self.collector, "record_cache_tokens"):
                self.collector.record_cache_tokens(tracker.node_name, read, creation)


def start_run(base_runs_dir: Optional[str] = None, run_id: Optional[str] = None) -> RunContext:
    """Start a run and tee stdout and stderr to ``mas_output.txt``."""
    ctx = METRICS.start(base_runs_dir, run_id)
    ctx.output_logger = OutputLogger(ctx.log_path)
    ctx.output_logger.__enter__()
    return ctx


def finalize_run() -> None:
    """Finalize metrics, write ``metrics.json`` and restore stdout/stderr."""
    METRICS.finalize()
    ctx = METRICS.ctx
    if ctx and ctx.output_logger:
        ctx.output_logger.__exit__(None, None, None)
        ctx.output_logger = None


class ToolMetrics:
    """In-process counters written by the simulation tools and the Parsl tool node."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = {
            "parsl": {
                "total_tasks": 0,
                "completed_tasks": 0,
                "failed_tasks": 0,
                "task_execution_times": [],
                "queue_wait_times": [],
                "retry_counts": 0,
                "error_types": {},
                "worker_task_counts": {},
            },
            "agent": {
                "api_calls": 0,
                "tool_call_counts": 0,
                "response_times": [],
                "total_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tool_calls": [],
                "agent_activations": {},
            },
            "md": {"runs": []},
            "events": [],
        }

    def parsl_task_submitted(self, tool: str, executor_label: Optional[str]) -> None:
        """Count one submitted Parsl task."""
        with self._lock:
            self.data["parsl"]["total_tasks"] += 1
            if executor_label:
                self.data["parsl"]["worker_task_counts"].setdefault(executor_label, 0)
                self.data["parsl"]["worker_task_counts"][executor_label] += 1
            self.data["events"].append({"t": time.time(), "kind": "parsl_task_submitted",
                                        "tool": tool, "executor": executor_label})

    def parsl_task_finished(self, ok: bool, duration_s: float, err_type: Optional[str] = None,
                            queue_wait_s: float = 0.0) -> None:
        """Record the outcome and execution time of one Parsl task."""
        with self._lock:
            if ok:
                self.data["parsl"]["completed_tasks"] += 1
            else:
                self.data["parsl"]["failed_tasks"] += 1
                if err_type:
                    et = self.data["parsl"]["error_types"]
                    et[err_type] = et.get(err_type, 0) + 1
            self.data["parsl"]["task_execution_times"].append(duration_s)
            if queue_wait_s is not None:
                self.data["parsl"]["queue_wait_times"].append(queue_wait_s)

    def agent_llm_call(self, duration_s: float, prompt_tokens: Optional[int],
                       completion_tokens: Optional[int]) -> None:
        """Count one simulator-agent LLM call."""
        with self._lock:
            self.data["agent"]["api_calls"] += 1
            self.data["agent"]["response_times"].append(duration_s)
            if prompt_tokens:
                self.data["agent"]["prompt_tokens"] += prompt_tokens
                self.data["agent"]["total_tokens"] += prompt_tokens
            if completion_tokens:
                self.data["agent"]["completion_tokens"] += completion_tokens
                self.data["agent"]["total_tokens"] += completion_tokens

    def agent_tool_call(self, name: str, args: Dict[str, Any], started_at: float, duration_s: float) -> None:
        """Record one simulator-agent tool call."""
        with self._lock:
            self.data["agent"]["tool_call_counts"] += 1
            self.data["agent"]["tool_calls"].append(
                {"name": name, "args": args, "started_at": started_at, "duration_s": duration_s})

    def agent_activate(self, agent_name: str) -> None:
        """Count one activation of a simulator agent."""
        with self._lock:
            d = self.data["agent"]["agent_activations"]
            d[agent_name] = d.get(agent_name, 0) + 1

    def md_run(self, work_dir: str, params: Dict[str, Any], success: bool, duration_s: float,
               output_files: Dict[str, Any], last_log: Optional[str]) -> None:
        """Record one MD run."""
        with self._lock:
            self.data["md"]["runs"].append({
                "work_dir": work_dir, "params": params, "success": success,
                "duration_s": duration_s, "output_files": output_files, "last_log": last_log,
            })


TOOL_METRICS = ToolMetrics()


class ToolMetricsCallback(BaseCallbackHandler):
    """Callback of the simulator agent's OpenAI model; counts calls in ``TOOL_METRICS``."""

    def __init__(self) -> None:
        self._t0 = None

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        """Start the call timer."""
        self._t0 = time.time()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        """Record the call duration and the token counts the response reports."""
        t1 = time.time()
        usage = getattr(response, "response_metadata", {}) or {}
        pt = usage.get("token_usage", {}).get("prompt_tokens") or usage.get("prompt_tokens")
        ct = usage.get("token_usage", {}).get("completion_tokens") or usage.get("completion_tokens")
        TOOL_METRICS.agent_llm_call(duration_s=t1 - (self._t0 or t1), prompt_tokens=pt, completion_tokens=ct)
