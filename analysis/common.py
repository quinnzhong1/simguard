"""Shared loading, scoring and output helpers for the analysis scripts."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
PROTBENCH = REPO / "protbench" / "protbench.json"

BASELINE = "baseline"
SIMGUARD = "simguard"
MINI = "simguard_gpt4omini"
LLAMA = "simguard_llama"
MULTI = "baseline_multi_download"
VARIANTS = [f"variant_{i:02d}" for i in range(1, 11)]
BASELINE_GRAPH = {BASELINE, "variant_02", "variant_07", MULTI}
MAIN = [BASELINE, SIMGUARD, MINI]
R5 = "@r5"

NAMES: Dict[str, str] = {
    BASELINE: "Baseline",
    SIMGUARD: "SimGuard",
    MINI: "SimGuard, gpt-4o-mini verifier",
    LLAMA: "SimGuard, Llama-3.3-70B verifier",
    MULTI: "Baseline, no single-download rule",
    "variant_01": "1. Blind retry",
    "variant_02": "2. Search instruction",
    "variant_03": "3. Self-judged retry",
    "variant_04": "4. Verdict only",
    "variant_05": "5. Verdict and rejected IDs",
    "variant_06": "6. Plus search suggestion",
    "variant_07": "7. Sonnet researcher",
    "variant_08": "8. Rule-based verifier",
    "variant_09": "9. Top-k with reranking",
    "variant_10": "10. SimGuard, Sonnet researcher",
}

PRICE = {"gpt-4o-mini": (0.15, 0.60), "claude-sonnet-4-6": (3.0, 15.0)}


def name(system: str) -> str:
    """Display name of a system; ``<id>@r5`` means its runs 1 to 5."""
    if system.endswith(R5):
        return NAMES[system[: -len(R5)]] + " (runs 1-5)"
    return NAMES[system]


def error_kind(status: str, result: Dict[str, Any]) -> str:
    """Classify how a run ended: ok, timeout, overflow, recursion, tool_order or other."""
    if status == "completed":
        return "ok"
    if status == "timeout":
        return "timeout"
    msg = result.get("error_message") or ""
    if "maximum context length" in msg or "exceeds maximum input length" in msg or "prompt is too long" in msg:
        return "overflow"
    if "Recursion limit" in msg or result.get("error_type") == "GraphRecursionError":
        return "recursion"
    if "role 'tool'" in msg or "must be followed by tool messages" in msg:
        return "tool_order"
    return "other"


def run_cost(m: Optional[Dict[str, Any]]) -> Optional[float]:
    """List-price LLM cost of one run in USD, or None if a model has no price."""
    if not m:
        return None
    vc = (m.get("meta") or {}).get("variant_config") or {}
    model_of = {"manager": vc.get("manager_model"), "researcher": vc.get("researcher_model"),
                "simulator": vc.get("sim_agent_model"), "verifier": vc.get("judge_model")}
    usd = 0.0
    for node, t in ((m.get("aggregated") or {}).get("tokens_by_node") or {}).items():
        if not t.get("total"):
            continue
        model = model_of.get(node) or ("claude-sonnet-4-6" if node == "rerank" else None)
        if model not in PRICE:
            return None
        pin, pout = PRICE[model]
        usd += t.get("prompt", 0) / 1e6 * pin + t.get("completion", 0) / 1e6 * pout
    return usd


def build_row(system: str, pb: str, rep: int, split: str, result: Dict[str, Any],
              m: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Score one run: the run is correct if the structure it committed is in the acceptable set."""
    ag = (m or {}).get("aggregated", {}) or {}
    me = (m or {}).get("meta", {}) or {}
    nodes = (m or {}).get("nodes", {}) or {}
    gt = {x.upper() for x in (me.get("acceptable_pdb_ids") or [])}
    kind = error_kind(result["status"], result)
    committed = ag.get("committed_pdb_id")
    if committed is None and kind == "timeout" and system in BASELINE_GRAPH:
        committed = ag.get("final_pdb_id")
    if committed is None and kind != "ok" and system not in BASELINE_GRAPH and ag.get("verified_pdb_id"):
        committed = ag.get("verified_pdb_id")
    committed = committed.upper() if isinstance(committed, str) else None
    row = {
        "system": system, "pb": pb, "rep": rep, "split": split, "status": result["status"], "kind": kind,
        "has_metrics": m is not None, "gt": gt, "committed": committed,
        "attempts": ag.get("attempts") or [],
        "tavily": ag.get("tavily_call_count") or 0,
        "tokens": (ag.get("total_tokens") or {}).get("total", 0),
        "llm_calls": ag.get("total_llm_calls") or 0,
        "verifier_calls": ag.get("verifier_call_count") or 0,
        "verifier_tokens": ((ag.get("tokens_by_node") or {}).get("verifier") or {}).get("total", 0) or 0,
        "wall_s": (result.get("ended_at") or 0) - (result.get("started_at") or 0),
        "sim_ok": any(x.get("success") for x in (((m or {}).get("md") or {}).get("runs") or [])),
        "sim_time": (nodes.get("simulator") or {}).get("total_time_s") or 0.0,
        "downloads": [(i.get("downloaded_pdb_id") or "").upper()
                      for i in (nodes.get("researcher") or {}).get("invocations", [])],
        "download_ids": [str(x).upper() for x in (ag.get("download_attempt_pdb_ids") or [])],
        "cost": run_cost(m),
    }
    row["correct"] = bool(committed) and committed in gt
    row["commit_idx"] = next((i for i, a in enumerate(row["attempts"]) if a.get("verdict") == "PASS"
                              and (a.get("pdb_id") or "").upper() == committed), None)
    row["wrong_commit"] = bool(committed) and not row["correct"]
    row["no_commit"] = not committed
    return row


def load_runs(runs_dir: Path, systems: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Load and score every run listed in ``runs_dir/index.csv``."""
    want = set(systems) if systems is not None else None
    rows = []
    with (runs_dir / "index.csv").open() as fh:
        for rec in csv.DictReader(fh):
            if want is not None and rec["system"] not in want:
                continue
            d = runs_dir / rec["system"] / rec["pb_id"] / f"run_{rec['rep']}"
            result = json.loads((d / "result.json").read_text())
            mp = d / "metrics.json"
            m = json.loads(mp.read_text()) if mp.exists() else None
            rows.append(build_row(rec["system"], rec["pb_id"], int(rec["rep"]), rec["split"], result, m))
    return rows


def with_r5(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add copies of runs 1 to 5 of the main systems under ``<id>@r5``."""
    return runs + [{**r, "system": r["system"] + R5} for r in runs if r["system"] in MAIN and r["rep"] <= 5]


def retries(r: Dict[str, Any]) -> int:
    """Retries a run used: index of the committing verdict, or verdicts minus one without a commit."""
    if r["commit_idx"] is not None:
        return r["commit_idx"]
    return max(0, len(r["attempts"]) - 1)


def verdict_counts(r: Dict[str, Any]) -> collections.Counter:
    """TP, FP, FN and TN over one run's verdicts, with PASS as the positive class."""
    c: collections.Counter = collections.Counter()
    for a in r["attempts"]:
        if not a.get("pdb_id"):
            continue
        inc = a["pdb_id"].upper() in r["gt"]
        c[("TP" if inc else "FP") if a.get("verdict") == "PASS" else ("FN" if inc else "TN")] += 1
    return c


corr: Callable[[Dict[str, Any]], float] = lambda r: float(r["correct"])
wrong: Callable[[Dict[str, Any]], float] = lambda r: float(r["wrong_commit"])
noc: Callable[[Dict[str, Any]], float] = lambda r: float(r["no_commit"])
fail: Callable[[Dict[str, Any]], float] = lambda r: float(r["kind"] != "ok")
e2e: Callable[[Dict[str, Any]], float] = lambda r: float(r["correct"] and r["sim_ok"])
wsim: Callable[[Dict[str, Any]], float] = lambda r: float(r["wrong_commit"] and r["sim_ok"])


def parser(doc: str) -> argparse.ArgumentParser:
    """Command-line parser with the shared data and output options."""
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--runs-dir", type=Path, default=REPO / "data" / "runs")
    p.add_argument("--replay-dir", type=Path, default=REPO / "data" / "detection_replay")
    p.add_argument("--out", type=Path, default=REPO / "results" / "analysis")
    return p


class Report:
    """Collect markdown tables and write them to one file."""

    def __init__(self, title: str) -> None:
        self.lines: List[str] = [f"# {title}", ""]

    def table(self, title: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
        """Add a table."""
        self.lines += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        self.lines.append("")

    def text(self, s: str) -> None:
        """Add a paragraph."""
        self.lines += [s, ""]

    def write(self, out_dir: Path, filename: str) -> None:
        """Write the report and print it."""
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / filename).write_text("\n".join(self.lines))
        print("\n".join(self.lines))
