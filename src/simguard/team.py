"""SimGuard and its comparison systems as one configurable LangGraph team."""
import json
import operator
import os
import shutil
import threading
import time
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Sequence

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from .feedback import (
    FeedbackLevel,
    _format_transcript,
    _is_sim_requested,
    _parse_sim_params,
    _summarize_tool_args,
    _tool_call_ids,
    dedup_ids,
    extract_last_download,
    extract_simulate_pdb_ids,
    extract_tavily_info,
    extract_tavily_queries,
    messages_after_last_human,
    render_attempt_summary,
    render_fail_message,
    render_pass_message,
    render_researcher_injection,
)
from .llm import get_llm, llm_provider
from .metrics import METRICS
from .prompts import (
    BASELINE_SUPERVISOR_PROMPT,
    GATE_SUPERVISOR_PROMPT,
    REFUSAL_TEMPLATE,
    RERANK_SUPERVISOR_PROMPT,
    RERANK_SYSTEM,
    RUNTIME_VERIFIER_SYSTEM,
    SELF_JUDGE_SYSTEM,
    SINGLE_DOWNLOAD_DESCRIPTION,
    RerankOutput,
    rerank_researcher_instruction,
)
from .rerank import build_candidate_pool, extract_successful_downloads, render_rerank_prompt, rerank_route, resolve_rerank_choice
from .simulator import BaseSimulatorTeam, SimulatorTeam, _forward_parsl_and_md, _parsl_snapshot
from .supervisor import create_supervisor
from .tools import download_structure
from .tools.evidence import VerifierOutput, format_headers, get_rcsb_metadata, read_pdb_headers

class ResearchSimTeam(BaseSimulatorTeam):
    """Shared fields of the research-and-simulation teams."""

    n_search_results: int = 5


SEQUENTIAL_TOOLS_CONFIG: Dict[str, Any] = {"max_concurrency": 1}


def recursion_limit_for(max_verification_loops: int) -> int:
    """Return the graph step budget for K attempts."""
    return 3 * max_verification_loops + 10


def is_successful_download(content: str) -> bool:
    """Return True if a download tool result reports success."""
    low = content.lower()
    return "error" not in low and "failed" not in low


class SingleDownloadGuard:
    """Per-attempt state of the guarded ``download_structure`` tool."""

    def __init__(self, base_tool: BaseTool = download_structure) -> None:
        self.base_tool = base_tool
        self.kept_id: Optional[str] = None
        self.kept_content: Optional[str] = None
        self.refused_ids: List[str] = []
        self._lock = threading.Lock()

    def call(self, pdb_code: str) -> str:
        """Download the first successful ID; refuse every later different ID."""
        with self._lock:
            return self._call(pdb_code)

    def _call(self, pdb_code: str) -> str:
        code = (pdb_code or "").strip().upper()
        if self.kept_id is None:
            func = getattr(self.base_tool, "func", None)
            out = str(func(pdb_code) if func is not None else self.base_tool.invoke({"pdb_code": pdb_code}))
            if is_successful_download(out):
                self.kept_id, self.kept_content = code, out
            return out
        if code == self.kept_id:
            return self.kept_content or ""
        self.refused_ids.append(code)
        return REFUSAL_TEMPLATE.format(kept=self.kept_id)

    def as_tool(self) -> BaseTool:
        """The guard as a LangChain tool named ``download_structure``."""

        @tool("download_structure", description=SINGLE_DOWNLOAD_DESCRIPTION)
        def guarded_download_structure(pdb_code: Annotated[str, "PDB code for the protein"]) -> str:
            return self.call(pdb_code)

        return guarded_download_structure


class SimGuardConfig(BaseModel):
    """Configuration of one system or variant (see ``simguard.variants``)."""

    variant_id: str
    graph: Literal["baseline", "gate", "rerank"]
    simulator: Literal["real", "stub"]
    judge: Optional[Literal["verifier", "self", "null_k", "rule"]] = None
    feedback_level: Optional[FeedbackLevel] = None
    manager_model: str = "gpt-4o-mini"
    researcher_model: str = "gpt-4o-mini"
    judge_model: Optional[str] = None
    sim_agent_model: str = "gpt-4o-mini"
    researcher_instruction: Optional[str] = Field(
        default=None,
        description="Baseline family only: HumanMessage appended before the first researcher call.",
    )
    max_verification_loops: int = 10
    single_download: bool = Field(
        default=True, description="Allow one successful download per researcher attempt.")
    researcher_context_limit: Optional[int] = None
    researcher_prompt_cache: bool = False
    rerank_k: int = Field(default=5, description="Rerank family only: candidate pool size.")
    description: str = ""

    def validate_consistency(self) -> None:
        """Raise ``ValueError`` if the switches do not form a valid variant."""
        if (self.researcher_context_limit is not None or self.researcher_prompt_cache) \
                and llm_provider(self.researcher_model) != "anthropic":
            raise ValueError(f"{self.variant_id}: context cap / prompt cache need an Anthropic researcher")
        if self.graph == "gate":
            if self.judge is None or self.feedback_level is None:
                raise ValueError(f"{self.variant_id}: gate family needs judge and feedback_level")
            if self.judge in ("verifier", "self") and not self.judge_model:
                raise ValueError(f"{self.variant_id}: judge={self.judge} needs judge_model")
            if self.judge in ("null_k", "rule") and self.judge_model:
                raise ValueError(f"{self.variant_id}: judge={self.judge} uses no LLM; drop judge_model")
            if self.researcher_instruction:
                raise ValueError(f"{self.variant_id}: researcher_instruction is baseline-only")
        elif self.graph == "rerank":
            if self.judge is not None or self.feedback_level is not None:
                raise ValueError(f"{self.variant_id}: rerank family has no judge/feedback")
            if not self.judge_model:
                raise ValueError(f"{self.variant_id}: rerank family needs judge_model (the reranker)")
            if self.single_download:
                raise ValueError(f"{self.variant_id}: rerank collects k candidates; set single_download=False")
            if self.researcher_instruction:
                raise ValueError(f"{self.variant_id}: researcher_instruction is baseline-only")
        else:
            if self.judge is not None or self.feedback_level is not None or self.judge_model:
                raise ValueError(f"{self.variant_id}: baseline family has no judge/feedback")


class BaselineState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    researcher_calls: int


class GateState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    original_query: Optional[str]
    sim_params: Optional[Dict]
    sim_requested: Optional[bool]
    search_query_history: List[str]
    current_pdb_attempt: Optional[str]
    current_pdb_path: Optional[str]
    current_attempt_transcript: Optional[str]
    researcher_calls: int
    verified_pdb_id: Optional[str]
    verified_pdb_path: Optional[str]
    failed_pdb_ids: Annotated[List[str], operator.add]
    verifier_feedback_history: Annotated[List[Dict], operator.add]
    verification_loop_count: int


def render_injection(level: FeedbackLevel, failed_pdb_ids: List[str],
                        feedback_history: List[Dict[str, Any]],
                        query_history: List[str]) -> Optional[str]:
    """Return the retry message at ``level`` with a de-duplicated rejected-ID list."""
    return render_researcher_injection(level, dedup_ids(failed_pdb_ids), feedback_history, query_history)


class RerankState(TypedDict, total=False):
    """Graph state of the rerank variant."""

    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    original_query: Optional[str]
    sim_params: Optional[Dict]
    sim_requested: Optional[bool]
    researcher_calls: int
    simulator_calls: int
    current_attempt_messages: List[Any]
    last_download_pdb_id: Optional[str]
    candidates: List[Dict[str, Any]]
    verified_pdb_id: Optional[str]
    verified_pdb_path: Optional[str]


class SimGuardTeam(ResearchSimTeam):
    """Baseline, SimGuard and the variants on one shared researcher."""

    variant: SimGuardConfig
    null_k: Optional[int] = None
    rule_judge: Optional[Callable[[str], Dict[str, Any]]] = None

    @property
    def llm(self):
        return get_llm(self.variant.manager_model)

    def build_graph(self, checkpointer: Any = None):
        """Compile the variant's graph."""
        v = self.variant
        v.validate_consistency()
        if (v.simulator == "real") != bool(self.parsl_run):
            raise ValueError(f"{v.variant_id}: parsl_run must be True iff simulator='real'")
        if v.judge == "null_k" and not (self.null_k and self.null_k >= 1):
            raise ValueError(f"{v.variant_id}: null_k judge needs null_k >= 1")
        if (v.judge == "rule") != (self.rule_judge is not None):
            raise ValueError(f"{v.variant_id}: rule_judge must be given iff judge='rule'")
        if v.graph == "baseline":
            return self._build_baseline_graph(checkpointer)
        if v.graph == "rerank":
            return self._build_rerank_graph(checkpointer)
        return self._build_gate_graph(checkpointer)

    def _build_rerank_graph(self, checkpointer: Any = None):
        """Compile the top-k plus rerank graph: one researcher pass, one reranker choice."""
        v = self.variant
        k = v.rerank_k
        instruction = rerank_researcher_instruction(k)

        researcher_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            MessagesPlaceholder("messages"),
        ])
        researcher_agent = create_react_agent(
            self._researcher_llm(),
            [self._tavily_tool(), download_structure],
            state_modifier=researcher_prompt,
        )
        sim_agent = self._sim_agent()
        supervisor_agent = create_supervisor(
            get_llm(v.manager_model),
            RERANK_SUPERVISOR_PROMPT,
            ["researcher", "simulator"],
        )
        reranker_llm = get_llm(v.judge_model).with_structured_output(RerankOutput)

        workflow = StateGraph(RerankState)

        def manager_node(state: RerankState):
            with METRICS.track_node("manager") as tracker:
                original_query = state.get("original_query", "")
                result: dict = {}

                if not original_query:
                    for msg in state.get("messages", []):
                        if isinstance(msg, HumanMessage):
                            original_query = msg.content
                            break
                        elif isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "human":
                            original_query = msg[1]
                            break
                    if original_query:
                        result["original_query"] = original_query

                if state.get("sim_params") is None:
                    result["sim_params"] = _parse_sim_params(original_query)
                    result["sim_requested"] = _is_sim_requested(original_query)

                sim_requested = state.get("sim_requested", result.get("sim_requested", False))

                supervisor_out = supervisor_agent.invoke(state)
                proposed = getattr(supervisor_out, "next", "researcher")
                routing, blocked = rerank_route(
                    proposed,
                    researcher_calls=state.get("researcher_calls", 0),
                    selected=bool(state.get("verified_pdb_id")),
                    simulator_calls=state.get("simulator_calls", 0),
                    sim_requested=bool(sim_requested),
                )

                tracker_data: dict = {"routing_decision": routing, "proposed_routing": proposed,
                                      "reroute_blocked": blocked}
                sim_params_extracted = result.get("sim_params") or state.get("sim_params")
                if sim_params_extracted:
                    tracker_data["sim_length_ps"] = round(
                        sim_params_extracted.get("sim_length_ns", 0.1) * 1000, 3
                    )
                tracker.set_data(**tracker_data)

                result["next"] = routing
                return result

        def researcher_node(state: RerankState):
            with METRICS.track_node("researcher") as tracker:
                injected_messages = list(state.get("messages", [])) + [HumanMessage(content=instruction)]
                tracker.set_data(injected_feedback=instruction)

                result = researcher_agent.invoke({**state, "messages": injected_messages})
                new_msgs = result.get("messages", [])
                attempt_msgs = messages_after_last_human(new_msgs)

                last_pdb_id, last_pdb_path = extract_last_download(new_msgs)
                tavily_info = extract_tavily_info(new_msgs)
                downloads = extract_successful_downloads(attempt_msgs)

                tracker.set_data(
                    downloaded_pdb_id=last_pdb_id,
                    downloaded_pdb_ids=[d[0] for d in downloads],
                    tavily_called=bool(tavily_info),
                    tavily_query=tavily_info.get("query") if tavily_info else None,
                )
                if tavily_info:
                    tracker.record_tool_call(
                        "tavily_search_results_json",
                        duration_s=0,
                        input_summary={"query": tavily_info.get("query", "")},
                        output_summary={"result_count": tavily_info.get("result_count", 0)},
                    )
                for pdb_id, path in downloads:
                    tracker.record_tool_call(
                        "download_structure",
                        duration_s=0,
                        input_summary={"pdb_id": pdb_id},
                        output_summary={"success": True, "path": path},
                    )

                return {
                    "messages": new_msgs,
                    "researcher_calls": state.get("researcher_calls", 0) + 1,
                    "current_attempt_messages": attempt_msgs,
                    "last_download_pdb_id": last_pdb_id,
                }

        def candidate_pool_node(state: RerankState):
            with METRICS.track_node("candidate_pool") as tracker:
                candidates, drops = build_candidate_pool(state.get("current_attempt_messages") or [], k)
                tracker.set_data(
                    candidates=[{kk: c[kk] for kk in ("pdb_id", "source", "rank")} for c in candidates],
                    n_candidates=len(candidates),
                    n_downloaded=sum(c["source"] == "downloaded" for c in candidates),
                    n_surfaced=sum(c["source"] == "tavily_surfaced" for c in candidates),
                    pool_drops=drops,
                )
                return {"candidates": candidates}

        def reranker_node(state: RerankState):
            with METRICS.track_node("reranker") as tracker:
                candidates = list(state.get("candidates") or [])
                query = state.get("original_query", "")
                if not candidates:
                    tracker.set_data(chosen_pdb_id=None, chosen_rank=None, rerank_fallback=False,
                                     n_candidates=0, reason="empty_pool")
                    return {"messages": [AIMessage(content="Reranker: no candidate structures found.")]}

                t0 = time.time()
                try:
                    output: RerankOutput = reranker_llm.invoke([
                        SystemMessage(content=RERANK_SYSTEM),
                        HumanMessage(content=render_rerank_prompt(query, candidates)),
                    ])
                    proposed = (output.chosen_pdb_id or "").strip().upper()
                    reason = output.reason
                except Exception as exc:
                    proposed = ""
                    reason = f"Reranker LLM parse error: {exc}"
                duration = time.time() - t0

                chosen, fallback = resolve_rerank_choice(
                    candidates, proposed, state.get("last_download_pdb_id"))

                tracker.record_tool_call(
                    "reranker_llm",
                    duration_s=duration,
                    input_summary={"n_candidates": len(candidates), "query_len": len(query)},
                    output_summary={"proposed": proposed, "chosen": chosen["pdb_id"]},
                )
                tracker.set_data(chosen_pdb_id=chosen["pdb_id"], chosen_rank=chosen["rank"],
                                 proposed_pdb_id=proposed or None, rerank_fallback=fallback,
                                 n_candidates=len(candidates), reason=reason)

                verified_dir = os.path.dirname(chosen["path"])
                run_dir = os.path.dirname(verified_dir)
                if run_dir and os.path.isdir(run_dir):
                    for entry in os.scandir(run_dir):
                        if entry.name.startswith("pdb-") and entry.path != verified_dir:
                            shutil.rmtree(entry.path, ignore_errors=True)
                text = f"Reranker: selected {chosen['pdb_id']} from {len(candidates)} candidates."
                if not reason.startswith("Reranker LLM parse error"):
                    text += f"\nReason: {reason}"
                return {
                    "messages": [AIMessage(content=text)],
                    "verified_pdb_id": chosen["pdb_id"],
                    "verified_pdb_path": chosen["path"],
                }

        def simulator_node(state: RerankState):
            with METRICS.track_node("simulator") as tracker:
                verified_pdb_id = state.get("verified_pdb_id", "")
                verified_pdb_path = state.get("verified_pdb_path", "")
                tracker.set_data(input_context={
                    "verified_pdb_id": verified_pdb_id,
                    "verified_pdb_path": verified_pdb_path,
                })
                sim_params = state.get("sim_params") or {}
                sim_length_ns = sim_params.get("sim_length_ns", 0.1)
                temperature_k = sim_params.get("temperature_K", 300.0)
                n_sims = sim_params.get("n_sims", 1)
                context_parts = [
                    "Run molecular dynamics simulation on the verified PDB structure.",
                    f"PDB ID: {verified_pdb_id}",
                    f"PDB file path: {verified_pdb_path}",
                    f"Temperature: {temperature_k} K",
                    f"Simulation length: {sim_length_ns} ns",
                    f"Number of simulations: {n_sims}",
                ]
                before = _parsl_snapshot()
                result = sim_agent.invoke(
                    {"messages": [HumanMessage(content="\n".join(context_parts))]}
                )
                tracker.set_data(
                    simulate_pdb_ids=extract_simulate_pdb_ids(result.get("messages", [])),
                    simulator=v.simulator,
                )
                if v.simulator == "real":
                    _forward_parsl_and_md(
                        before, result, tracker,
                        {"temperature_K": temperature_k, "sim_length_ns": sim_length_ns, "n_sims": n_sims},
                        verified_pdb_path,
                    )
                return {**result, "simulator_calls": state.get("simulator_calls", 0) + 1}

        workflow.add_node("manager", manager_node)
        workflow.add_node("researcher", researcher_node)
        workflow.add_node("candidate_pool", candidate_pool_node)
        workflow.add_node("reranker", reranker_node)
        workflow.add_node("simulator", simulator_node)
        workflow.add_edge(START, "manager")
        workflow.add_edge("researcher", "candidate_pool")
        workflow.add_edge("candidate_pool", "reranker")
        workflow.add_edge("reranker", "manager")
        workflow.add_edge("simulator", "manager")
        workflow.add_conditional_edges(
            "manager",
            lambda x: x["next"],
            {"researcher": "researcher", "simulator": "simulator", "FINISH": END},
        )
        return workflow.compile()

    def _researcher_llm(self):
        v = self.variant
        if v.researcher_context_limit is None and not v.researcher_prompt_cache:
            return get_llm(v.researcher_model)
        return get_llm(v.researcher_model, prompt_cache=v.researcher_prompt_cache,
                                context_limit=v.researcher_context_limit)

    def _tavily_tool(self):
        """Return the Tavily search tool."""
        return TavilySearchResults(max_results=self.n_search_results)

    def _sim_agent(self):
        return SimulatorTeam(
            llm_model=self.variant.sim_agent_model,
            parsl_run=self.parsl_run,
            stub=self.variant.simulator == "stub",
        ).build_graph()

    def _new_researcher(self, researcher_llm, tavily_tool):
        """A fresh researcher for one attempt, with its own download guard."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            MessagesPlaceholder("messages"),
        ])
        guard = SingleDownloadGuard() if self.variant.single_download else None
        dl_tool = guard.as_tool() if guard else download_structure
        agent = create_react_agent(researcher_llm, [tavily_tool, dl_tool], state_modifier=prompt)
        return agent, guard

    def _build_baseline_graph(self, checkpointer: Any = None):
        v = self.variant
        researcher_llm = self._researcher_llm()
        tavily_tool = self._tavily_tool()
        sim_agent = self._sim_agent()
        supervisor_agent = create_supervisor(
            get_llm(v.manager_model), BASELINE_SUPERVISOR_PROMPT, ["researcher", "simulator"])

        workflow = StateGraph(BaselineState)

        def manager_node(state: BaselineState):
            with METRICS.track_node("manager") as tracker:
                result = supervisor_agent.invoke(state)
                tracker.set_data(routing_decision=getattr(result, "next", "unknown"))
                return result

        def researcher_node(state: BaselineState):
            with METRICS.track_node("researcher") as tracker:
                n_calls = state.get("researcher_calls", 0)
                agent_input = state
                if v.researcher_instruction and n_calls == 0:
                    agent_input = {**state, "messages": list(state.get("messages", []))
                                   + [HumanMessage(content=v.researcher_instruction)]}
                    tracker.set_data(researcher_instruction_injected=True)
                agent, guard = self._new_researcher(researcher_llm, tavily_tool)
                result = agent.invoke(agent_input, config=SEQUENTIAL_TOOLS_CONFIG)
                pending: Dict[str, Dict[str, Any]] = {}
                for msg in result.get("messages", []):
                    if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            pending[tc.get("id", "")] = {"name": tc.get("name", "unknown"),
                                                         "args": tc.get("args", {})}
                tool_sequence = []
                for msg in result.get("messages", []):
                    if isinstance(msg, ToolMessage):
                        info = pending.get(getattr(msg, "tool_call_id", ""), {})
                        tool_sequence.append(info.get("name", "unknown"))
                        tracker.record_tool_call(info.get("name", "unknown"), duration_s=0,
                                                 input_summary=_summarize_tool_args(info.get("args", {})))
                tracker.set_data(tool_call_sequence=tool_sequence,
                                 refused_download_ids=guard.refused_ids if guard else [])
                return {**result, "researcher_calls": n_calls + 1}

        def simulator_node(state: BaselineState):
            with METRICS.track_node("simulator") as tracker:
                before = _parsl_snapshot()
                seen = _tool_call_ids(state.get("messages", []))
                result = sim_agent.invoke(state)
                tracker.set_data(simulate_pdb_ids=extract_simulate_pdb_ids(result.get("messages", []), seen),
                                 simulator=v.simulator)
                if v.simulator == "real":
                    _forward_parsl_and_md(before, result, tracker, {}, "")
                return result

        workflow.add_node("manager", manager_node)
        workflow.add_node("researcher", researcher_node)
        workflow.add_node("simulator", simulator_node)
        workflow.add_edge(START, "manager")
        workflow.add_edge("researcher", "manager")
        workflow.add_edge("simulator", "manager")
        workflow.add_conditional_edges("manager", lambda x: x["next"],
                                       {"simulator": "simulator", "researcher": "researcher", "FINISH": END})
        return workflow.compile(checkpointer=checkpointer)

    def _build_gate_graph(self, checkpointer: Any = None):
        v = self.variant
        level: FeedbackLevel = v.feedback_level
        max_loops = v.max_verification_loops
        null_k = self.null_k
        researcher_llm = self._researcher_llm()
        tavily_tool = self._tavily_tool()
        sim_agent = self._sim_agent()
        supervisor_agent = create_supervisor(
            get_llm(v.manager_model), GATE_SUPERVISOR_PROMPT, ["researcher", "simulator"])
        judge_llm = (get_llm(v.judge_model).with_structured_output(VerifierOutput)
                     if v.judge in ("verifier", "self") else None)

        workflow = StateGraph(GateState)

        def manager_node(state: GateState):
            with METRICS.track_node("manager") as tracker:
                original_query = state.get("original_query", "")
                result: dict = {}
                if not original_query:
                    for msg in state.get("messages", []):
                        if isinstance(msg, HumanMessage):
                            original_query = msg.content
                            break
                        if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "human":
                            original_query = msg[1]
                            break
                    if original_query:
                        result["original_query"] = original_query
                if state.get("sim_params") is None:
                    result["sim_params"] = _parse_sim_params(original_query)
                    result["sim_requested"] = _is_sim_requested(original_query)
                sim_requested = state.get("sim_requested", result.get("sim_requested", False))

                loop_count = state.get("verification_loop_count", 0)
                if loop_count >= max_loops:
                    msg_text = (f"Manager: Research exhausted after {max_loops} attempts. "
                                f"Failed PDB IDs: {dedup_ids(state.get('failed_pdb_ids', []))}. "
                                "Unable to find a verified structure.")
                    result.update({"next": "FINISH", "messages": [AIMessage(content=msg_text)]})
                    tracker.set_data(routing_decision="FINISH", reason="max_loops_reached", loop_count=loop_count)
                    return result

                routing = getattr(supervisor_agent.invoke(state), "next", "researcher")
                if routing == "simulator" and not sim_requested:
                    routing = "FINISH"
                new_loop_count = loop_count + (1 if routing == "researcher" else 0)
                data: dict = {"routing_decision": routing, "loop_count": new_loop_count}
                sp = result.get("sim_params") or state.get("sim_params")
                if sp:
                    data["sim_length_ps"] = round(sp.get("sim_length_ns", 0.1) * 1000, 3)
                tracker.set_data(**data)
                result.update({"next": routing, "verification_loop_count": new_loop_count})
                return result

        def researcher_node(state: GateState):
            with METRICS.track_node("researcher") as tracker:
                attempt_no = state.get("researcher_calls", 0) + 1
                injection = render_injection(
                    level, list(state.get("failed_pdb_ids") or []),
                    list(state.get("verifier_feedback_history") or []),
                    list(state.get("search_query_history") or []))
                injected = list(state.get("messages", []))
                if injection:
                    injected.append(HumanMessage(content=injection))

                agent, guard = self._new_researcher(researcher_llm, tavily_tool)
                result = agent.invoke({**state, "messages": injected}, config=SEQUENTIAL_TOOLS_CONFIG)
                attempt_msgs = messages_after_last_human(result.get("messages", []))

                last_pdb_id, last_pdb_path = extract_last_download(attempt_msgs)
                tavily_info = extract_tavily_info(attempt_msgs)
                queries = extract_tavily_queries(attempt_msgs)
                summary = render_attempt_summary(attempt_no, queries, last_pdb_id, last_pdb_path)

                tracker.set_data(
                    injected_feedback=injection, attempt_no=attempt_no, attempt_summary=summary,
                    downloaded_pdb_id=last_pdb_id, tavily_called=bool(tavily_info),
                    tavily_query=tavily_info.get("query") if tavily_info else None,
                    tavily_queries=queries,
                    refused_download_ids=guard.refused_ids if guard else [],
                )
                if tavily_info:
                    tracker.record_tool_call("tavily_search_results_json", duration_s=0,
                                             input_summary={"query": tavily_info.get("query", "")},
                                             output_summary={"result_count": tavily_info.get("result_count", 0)})
                if last_pdb_id:
                    tracker.record_tool_call("download_structure", duration_s=0,
                                             input_summary={"pdb_id": last_pdb_id},
                                             output_summary={"success": last_pdb_path is not None,
                                                             "path": last_pdb_path})

                updates: dict = {
                    "messages": [AIMessage(content=summary)],
                    "researcher_calls": attempt_no,
                    "current_pdb_attempt": last_pdb_id,
                    "current_pdb_path": last_pdb_path,
                }
                if v.judge == "self":
                    updates["current_attempt_transcript"] = _format_transcript(attempt_msgs)
                if tavily_info and tavily_info.get("query"):
                    hist = list(state.get("search_query_history") or [])
                    if tavily_info["query"] not in hist:
                        hist.append(tavily_info["query"])
                    updates["search_query_history"] = hist
                return updates

        def _judge(state: GateState, pdb_id: str, pdb_path: Optional[str], attempt_no: int):
            query = state.get("original_query", "")
            if v.judge == "null_k":
                verdict = "PASS" if attempt_no >= (null_k or 1) else "FAIL"
                return verdict, f"null_k gate: attempt {attempt_no} of K={null_k}", "", None, "null_k_gate"
            if v.judge == "rule":
                try:
                    out = self.rule_judge(pdb_id)
                    return (out["verdict"], out["reason"], out.get("reasoning", ""),
                            out.get("query_suggestion"), "rule_verifier")
                except Exception as exc:
                    return ("FAIL", f"Rule verifier error: {exc}", "",
                            "Retry with a different PDB or search query", "rule_verifier")
            if v.judge == "verifier":
                headers = read_pdb_headers(pdb_path)
                metadata = get_rcsb_metadata(pdb_id)
                system_prompt = RUNTIME_VERIFIER_SYSTEM
                content = (f"User query: {query}\n\nPDB ID: {pdb_id}\n"
                           f"PDB Headers:\n{format_headers(headers)}\n\n"
                           f"RCSB Metadata:\n{json.dumps(metadata, indent=2)}")
            else:
                system_prompt = SELF_JUDGE_SYSTEM
                content = (f"User query: {query}\n\nPDB ID: {pdb_id}\n"
                           f"Researcher transcript for this attempt:\n"
                           f"{state.get('current_attempt_transcript') or ''}")
            try:
                out: VerifierOutput = judge_llm.invoke([SystemMessage(content=system_prompt),
                                                        HumanMessage(content=content)])
                return out.verdict, out.reason, out.reasoning, out.query_suggestion, "verifier_llm_cot"
            except Exception as exc:
                return ("FAIL", f"Verifier LLM parse error: {exc}", "",
                        "Retry with a different PDB or search query", "verifier_llm_cot")

        def verifier_node(state: GateState):
            with METRICS.track_node("verifier") as tracker:
                pdb_id = state.get("current_pdb_attempt")
                pdb_path = state.get("current_pdb_path")
                attempt_no = len(state.get("verifier_feedback_history") or []) + 1

                if not pdb_id:
                    feedback = {"pdb_id": None, "verdict": "FAIL",
                                "reason": "Researcher did not download any PDB file", "reasoning": "",
                                "query_suggestion": "Try a Tavily search with RCSB-specific keywords"}
                    tracker.set_data(verdict="FAIL", reason="no_download", judge=v.judge, attempt_no=attempt_no)
                    return {"messages": [AIMessage(content=render_fail_message(level, feedback))],
                            "verifier_feedback_history": [feedback]}

                t0 = time.time()
                verdict, reason, reasoning, suggestion, tool_name = _judge(state, pdb_id, pdb_path, attempt_no)
                feedback = {"pdb_id": pdb_id, "verdict": verdict, "reason": reason,
                            "reasoning": reasoning, "query_suggestion": suggestion}
                tracker.record_tool_call(tool_name, duration_s=time.time() - t0,
                                         input_summary={"pdb_id": pdb_id,
                                                        "query_len": len(state.get("original_query", ""))},
                                         output_summary={"verdict": verdict, "reason": reason})
                tracker.set_data(verdict=verdict, pdb_id=pdb_id, judge=v.judge, reason=reason, attempt_no=attempt_no)

                if verdict == "PASS":
                    verified_dir = os.path.dirname(pdb_path) if pdb_path else None
                    run_dir = os.path.dirname(verified_dir) if verified_dir else None
                    if run_dir and os.path.isdir(run_dir):
                        for entry in os.scandir(run_dir):
                            if entry.name.startswith("pdb-") and entry.path != verified_dir:
                                shutil.rmtree(entry.path, ignore_errors=True)
                    return {"messages": [AIMessage(content=render_pass_message(level, pdb_id, reasoning))],
                            "verified_pdb_id": pdb_id, "verified_pdb_path": pdb_path,
                            "verifier_feedback_history": [feedback]}
                if pdb_path and os.path.isdir(os.path.dirname(pdb_path)):
                    shutil.rmtree(os.path.dirname(pdb_path), ignore_errors=True)
                return {"messages": [AIMessage(content=render_fail_message(level, feedback))],
                        "failed_pdb_ids": [pdb_id], "verifier_feedback_history": [feedback]}

        def simulator_node(state: GateState):
            with METRICS.track_node("simulator") as tracker:
                vid, vpath = state.get("verified_pdb_id", ""), state.get("verified_pdb_path", "")
                tracker.set_data(input_context={"verified_pdb_id": vid, "verified_pdb_path": vpath})
                sp = state.get("sim_params") or {}
                sim_length_ns = sp.get("sim_length_ns", 0.1)
                temperature_k = sp.get("temperature_K", 300.0)
                n_sims = sp.get("n_sims", 1)
                text = "\n".join([
                    "Run molecular dynamics simulation on the verified PDB structure.",
                    f"PDB ID: {vid}", f"PDB file path: {vpath}", f"Temperature: {temperature_k} K",
                    f"Simulation length: {sim_length_ns} ns", f"Number of simulations: {n_sims}",
                ])
                before = _parsl_snapshot()
                result = sim_agent.invoke({"messages": [HumanMessage(content=text)]})
                tracker.set_data(simulate_pdb_ids=extract_simulate_pdb_ids(result.get("messages", [])),
                                 simulator=v.simulator)
                if v.simulator == "real":
                    _forward_parsl_and_md(before, result, tracker,
                                          {"temperature_K": temperature_k, "sim_length_ns": sim_length_ns,
                                           "n_sims": n_sims}, vpath)
                return result

        workflow.add_node("manager", manager_node)
        workflow.add_node("researcher", researcher_node)
        workflow.add_node("verifier", verifier_node)
        workflow.add_node("simulator", simulator_node)
        workflow.add_edge(START, "manager")
        workflow.add_edge("researcher", "verifier")
        workflow.add_edge("verifier", "manager")
        workflow.add_edge("simulator", "manager")
        workflow.add_conditional_edges("manager", lambda x: x["next"],
                                       {"researcher": "researcher", "simulator": "simulator", "FINISH": END})
        return workflow.compile(checkpointer=checkpointer)


STREAM_MODES = ["values", "updates", "debug"]


def run_graph(team: SimGuardTeam, query: str, callbacks: Sequence[Any] = (),
              on_values: Optional[Callable[[Dict[str, Any]], None]] = None) -> Optional[Dict[str, Any]]:
    """Build and stream one run and return the last ``values`` chunk."""
    config: Dict[str, Any] = {
        "callbacks": list(callbacks),
        "recursion_limit": recursion_limit_for(team.variant.max_verification_loops),
    }
    graph = team.build_graph()
    last: Optional[Dict[str, Any]] = None
    for mode, chunk in graph.stream({"messages": [("human", query)]}, config=config,
                                    stream_mode=STREAM_MODES):
        if mode == "values":
            last = chunk
            if on_values is not None:
                on_values(chunk)
    return last
