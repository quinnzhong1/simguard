"""Offline stand-ins for the chat models, web search, PDB download and RCSB metadata."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "protbench"))
for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY", "LLAMA_API_KEY"):
    os.environ.setdefault(key, "test")
os.environ.setdefault("LLAMA_BASE_URL", "http://localhost:1")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

PASSING = ("3ABC",)


def _last_human(msgs: List[Any]) -> int:
    idx = -1
    for i, m in enumerate(msgs):
        if isinstance(m, HumanMessage):
            idx = i
    return idx


class FakeModel(BaseChatModel):
    """Scripted chat model: the researcher downloads 1ABC, then 2ABC, 3ABC, ...; the verifier passes 3ABC."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        return self

    def get_num_tokens_from_messages(self, messages: List[Any], tools: Any = None) -> int:
        return sum(len(str(m.content)) // 4 + 4 for m in messages)

    def with_structured_output(self, schema: Any, **kwargs: Any):
        name = schema.__name__

        def route(inp: Any) -> Any:
            msgs = inp.to_messages() if hasattr(inp, "to_messages") else inp
            text = "\n".join(str(m.content) for m in msgs)
            if name == "Superviser_state":
                body = [m for m in msgs if not isinstance(m, SystemMessage)]
                last = str(body[-1].content) if body else ""
                if "simulation finished" in last.lower():
                    return schema(next="FINISH")
                if "Verifier: PASS" in last or "Reranker: selected" in last:
                    return schema(next="simulator")
                if any("Successfully retrieved" in str(m.content) for m in body[-3:]) and "Verifier" not in text:
                    return schema(next="simulator")
                if "Researcher attempt" in last and "Verifier" not in last:
                    return schema(next="simulator")
                return schema(next="researcher")
            if name == "VerifierOutput":
                m = re.search(r"PDB ID: (\w{4})", text)
                pid = m.group(1) if m else ""
                ok = pid in PASSING
                return schema(verdict="PASS" if ok else "FAIL", reasoning=f"checked {pid}",
                              reason=f"{pid} {'matches' if ok else 'is a different protein'}",
                              query_suggestion=None if ok else "search again")
            if name == "RerankOutput":
                ids = re.findall(r"PDB ID: (\w{4})", text)
                return schema(chosen_pdb_id=ids[-1] if ids else "", reason="best match")
            raise KeyError(name)

        return RunnableLambda(route)

    def _generate(self, messages: List[Any], stop: Optional[List[str]] = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        msgs = list(messages)
        sys_text = " ".join(str(m.content) for m in msgs if isinstance(m, SystemMessage))
        h = _last_human(msgs)
        n_tools = sum(isinstance(m, ToolMessage) for m in msgs[h + 1:])

        def reply(msg: AIMessage) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=msg)])

        def call(name: str, args: dict) -> ChatResult:
            FakeModel.calls += 1
            return reply(AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{FakeModel.calls}"}]))

        if "helpful assistant" in sys_text:
            fails = sum("FAIL" in str(m.content) or "rejected" in str(m.content) for m in msgs)
            if n_tools == 0:
                return call("tavily_search_results_json", {"query": f"structure attempt {fails}"})
            if n_tools == 1:
                return call("download_structure", {"pdb_code": ["1ABC", "2ABC", "3ABC", "4ABC"][min(fails, 3)]})
            return reply(AIMessage(content="Downloaded the structure."))
        if not (isinstance(msgs[-1], ToolMessage) and msgs[-1].name == "simulate_structure"):
            m = re.search(r"(\S+\.pdb)", "\n".join(str(x.content) for x in msgs))
            return call("simulate_structure", {"pdb_file": m.group(1) if m else "x.pdb", "temperature": 313})
        return reply(AIMessage(content="The simulation finished."))


FakeModel.calls = 0


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Patch every external dependency of a run and work in a temporary directory."""
    import simguard.rerank as rerank
    import simguard.simulator as simulator
    import simguard.team as team
    import simguard.tools as tools
    from langchain_community.tools.tavily_search import TavilySearchResults
    from simguard.tools.utils import get_work_dir

    def fake_llm(*args: Any, **kwargs: Any) -> FakeModel:
        return FakeModel()

    def fake_download(pdb_code: str) -> str:
        wd = get_work_dir(tag="pdb")
        Path(wd, f"{pdb_code}.pdb").write_text(f"HEADER    PROTEIN {pdb_code}\nATOM\n")
        return f"Successfully retrieved {wd}/{pdb_code}.pdb."

    def fake_meta(pdb_id: str) -> dict:
        return {"pdb_id": pdb_id.upper(), "title": f"Structure {pdb_id.upper()}"}

    def fake_search(self: Any, query: str, run_manager: Any = None) -> Any:
        hits = [{"url": "https://example.org", "content": f"Entries 2ABC and 5ABC match {query}."}]
        return hits, {"query": query, "results": hits}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(TavilySearchResults, "_run", fake_search)
    for mod, attr in ((team, "get_llm"), (simulator, "get_llm"), (simulator, "get_sim_llm")):
        monkeypatch.setattr(mod, attr, fake_llm)
    monkeypatch.setattr(tools.download_structure, "func", fake_download)
    monkeypatch.setattr(team, "get_rcsb_metadata", fake_meta)
    monkeypatch.setattr(rerank, "get_rcsb_metadata", fake_meta)
    monkeypatch.setattr(rerank.build_candidate_pool, "__defaults__",
                        (fake_meta,) + rerank.build_candidate_pool.__defaults__[1:])
    FakeModel.calls = 0
    return tmp_path
