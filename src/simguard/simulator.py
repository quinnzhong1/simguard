"""Simulator agent: a tool-calling loop over download, folding and simulation tools."""
import os
import time
from typing import Any, Dict, Optional

from langchain_core.messages import ToolMessage
from langchain_core.runnables.base import RunnableConfig
from langchain_core.runnables.utils import Input
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from parsl.app.app import python_app
from pydantic import BaseModel, Field

from .feedback import SIM_RESULT_RE
from .llm import get_llm, get_sim_llm, llm_provider
from .metrics import METRICS, TOOL_METRICS
from .tools import download_structure, fold_sequence, simulate_structure, stub_simulate_structure

@python_app
def _exec_callable(func, kwargs: dict):
    t0 = time.time()
    res = func(**kwargs)
    return {"result": res, "exec_time": time.time() - t0}


class ParslToolNode(ToolNode):
    def invoke(self, input: Any, config: Optional[RunnableConfig] = None, **kwargs: Any) -> Any:
        result = input["messages"]
        if self.func is None:
            raise TypeError(
                f'No synchronous function provided to "{self.name}".'
                "\nEither initialize with a synchronous function or invoke"
                " via the async API (ainvoke, astream, etc.)"
            )


        futures = []
        for tool_call in input["messages"][-1].tool_calls:
            tool_name = tool_call["name"]
            tool_fn = self.tools_by_name[tool_name].func

            t_submit = time.time()
            TOOL_METRICS.parsl_task_submitted(tool=tool_name, executor_label=getattr(self, "name", None))

            try:
                fut = _exec_callable(tool_fn, tool_call["args"])
                futures.append((fut, tool_call["id"], tool_name, t_submit))
            except Exception as e:
                TOOL_METRICS.parsl_task_finished(ok=False, duration_s=0.0, err_type=type(e).__name__, queue_wait_s=0.0)
                raise

        for fut, tool_id, tool_name, t_submit in futures:
            try:
                payload = fut.result()
                total_elapsed = time.time() - t_submit
                exec_time = float(payload.get("exec_time", 0.0))
                queue_wait = max(0.0, total_elapsed - exec_time)
                TOOL_METRICS.parsl_task_finished(ok=True, duration_s=exec_time, queue_wait_s=queue_wait)
                observation = payload.get("result", "")
            except Exception as e:
                total_elapsed = time.time() - t_submit
                TOOL_METRICS.parsl_task_finished(ok=False, duration_s=0.0, queue_wait_s=total_elapsed, err_type=type(e).__name__)
                observation = f"[Tool {tool_name} error] {e}"
            result.append(ToolMessage(content=observation, tool_call_id=tool_id))
        return {"messages": result}


    async def ainvoke(
        self,
        input: Input,
        config: Optional[RunnableConfig] = None,
        **kwargs: Optional[Any],
    ) -> Any:
        pass


class BaseTeam(BaseModel):
    llm_model: str = Field(default="gpt-4o-mini", description="the LLM model name")
    human_in_loop: bool = Field(default=False, description="human approval at the end of the workflow")

    @property
    def llm(self):
        return get_sim_llm(self.llm_model)

    def build_graph(self) -> Any:
        pass


class BaseSimulatorTeam(BaseTeam):
    parsl_run: bool = Field(default=False, description="Whether to implement parsl for the tool node")

    def build_graph(self):
        tools = [download_structure, fold_sequence, simulate_structure]
        if self.parsl_run:
            tool_node = ParslToolNode(tools)
            tool_node.name = "parsl_tool_node"
        else:
            tool_node = ToolNode(tools)
            tool_node.name = "local_tool_node"
        model = self.llm.bind_tools(tools)

        def should_continue(state: MessagesState):
            messages = state["messages"]
            last_message = messages[-1]
            if last_message.tool_calls:
                return "tools"
            return END

        def call_model(state: MessagesState):
            TOOL_METRICS.agent_activate("sim_agent")

            messages = state["messages"]
            response = model.invoke(messages)

            if response.tool_calls:
                for tc in response.tool_calls:
                    TOOL_METRICS.agent_tool_call(
                        name=tc["name"], args=tc.get("args", {}), started_at=time.time(), duration_s=0.0
                    )

            return {"messages": [response]}

        workflow = StateGraph(MessagesState)

        workflow.add_node("agent", call_model)
        workflow.add_node("tools", tool_node)

        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", should_continue, ["tools", END])
        workflow.add_edge("tools", "agent")

        app = workflow.compile()
        return app


class SimulatorTeam(BaseSimulatorTeam):
    """Simulator agent team with an optional retrieval-only ``simulate_structure`` stub."""

    stub: bool = False

    @property
    def llm(self):
        if llm_provider(self.llm_model) == "openai":
            return get_sim_llm(self.llm_model)
        return get_llm(self.llm_model, temperature=None)

    def build_graph(self):
        if not self.stub:
            return super().build_graph()

        tools = [download_structure, fold_sequence, stub_simulate_structure]
        tool_node = ToolNode(tools)
        tool_node.name = "local_tool_node"
        model = self.llm.bind_tools(tools)

        def should_continue(state: MessagesState):
            messages = state["messages"]
            last_message = messages[-1]
            if last_message.tool_calls:
                return "tools"
            return END

        def call_model(state: MessagesState):
            TOOL_METRICS.agent_activate("sim_agent")

            messages = state["messages"]
            response = model.invoke(messages)

            if response.tool_calls:
                for tc in response.tool_calls:
                    TOOL_METRICS.agent_tool_call(
                        name=tc["name"], args=tc.get("args", {}), started_at=time.time(), duration_s=0.0
                    )

            return {"messages": [response]}

        workflow = StateGraph(MessagesState)
        workflow.add_node("agent", call_model)
        workflow.add_node("tools", tool_node)
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", should_continue, ["tools", END])
        workflow.add_edge("tools", "agent")
        return workflow.compile()


def _forward_parsl_and_md(before: Dict[str, Any], result: Dict[str, Any], tracker: Any,
                          sim_params: Dict[str, Any], pdb_path: str) -> None:
    """Copy new Parsl task counts and MD run records into the run metrics."""
    _p_after = TOOL_METRICS.data.get("parsl", {})
    new_total = _p_after.get("total_tasks", 0) - before["total"]
    new_completed = _p_after.get("completed_tasks", 0) - before["completed"]
    new_times = _p_after.get("task_execution_times", [])[before["times_idx"]:]
    for _ in range(new_total):
        METRICS.parsl_task_submitted(tool="simulate_structure", executor_label="gpu_htex")
    ok_left = new_completed
    for exec_time in new_times:
        ok = ok_left > 0
        if ok:
            ok_left -= 1
        METRICS.parsl_task_finished(ok=ok, duration_s=exec_time)

    exec_times_iter = iter(sorted((t for t in new_times if t > 0.0), reverse=True))
    for msg in result.get("messages", []):
        if not isinstance(msg, ToolMessage):
            continue
        m = SIM_RESULT_RE.search(str(getattr(msg, "content", "")))
        if not m:
            continue
        sim_work_dir = m.group(1).strip()
        output_files: Dict[str, Any] = {}
        for fn in ["output.dcd", "output.log", "system.xml"]:
            fp = os.path.join(sim_work_dir, fn)
            if os.path.exists(fp):
                output_files[fn] = os.path.getsize(fp)
        last_log: Optional[str] = None
        try:
            with open(os.path.join(sim_work_dir, "output.log")) as _f:
                _lines = _f.read().strip().splitlines()
                last_log = _lines[-1] if _lines else None
        except Exception:
            pass
        success = "output.dcd" in output_files
        exec_time = next(exec_times_iter, 0.0)
        METRICS.md_run(
            work_dir=sim_work_dir,
            params={
                "temperature_K": sim_params.get("temperature_K"),
                "sim_length_ns": sim_params.get("sim_length_ns"),
                "n_sims": sim_params.get("n_sims"),
            },
            success=success,
            duration_s=exec_time,
            output_files=output_files,
            last_log=last_log,
        )
        tracker.record_tool_call(
            tool_name="simulate_structure",
            duration_s=exec_time,
            input_summary={"pdb_file": pdb_path},
            output_summary={"success": success, "work_dir": sim_work_dir, "last_log": last_log},
        )


def _parsl_snapshot() -> Dict[str, int]:
    _p = TOOL_METRICS.data.get("parsl", {})
    return {
        "total": _p.get("total_tasks", 0),
        "completed": _p.get("completed_tasks", 0),
        "times_idx": len(_p.get("task_execution_times", [])),
    }
