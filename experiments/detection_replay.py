"""Controlled detection replay: each verifier judges a fixed set of (query, structure) proposals once.

The LLM verifiers receive the same system prompt and evidence as during the runs (PDB header
records and RCSB entry metadata). The rule-based verifier uses the frozen specifications in
``experiments/inputs/rule_verifier_specs.json``. Verdicts are appended to the output file, so an
interrupted replay resumes without judging a pair twice.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_one import INPUTS, SIM_SUFFIX, load_entry, load_env

DETECTORS = ("sonnet", "mini", "llama", "rule")
_lock = threading.Lock()


def model_of(detector: str) -> str:
    """Model name of an LLM detector."""
    return {"sonnet": "claude-sonnet-4-6", "mini": "gpt-4o-mini",
            "llama": os.environ.get("LLAMA_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo")}[detector]


def load_pairs(path: Path, baseline_runs: Optional[Path]) -> List[Dict[str, Any]]:
    """Distinct (query, structure) pairs from a verdicts file, optionally only those the baseline committed."""
    pairs = sorted({(d["pb"], d["pdb"]) for d in map(json.loads, path.open())})
    if baseline_runs is not None:
        sys.path.insert(0, str(ROOT / "analysis"))
        from common import BASELINE, load_runs

        committed = {(r["pb"], r["committed"]) for r in load_runs(baseline_runs, [BASELINE]) if r["committed"]}
        pairs = [p for p in pairs if p in committed]
    out = []
    for pb, pdb in pairs:
        e = load_entry(pb)
        out.append({"pb": pb, "pdb": pdb, "split": e["split"], "in_class": pdb in e["acceptable_pdb_ids"]})
    return out


def header_file(pdb: str, cache: Path) -> Optional[str]:
    """Header-only PDB file, read from the cache or downloaded from RCSB."""
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / f"{pdb}.pdb"
    if p.exists():
        return str(p) if p.stat().st_size > 0 else None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/header/{pdb}.pdb", timeout=30) as resp:
                p.write_bytes(resp.read())
            return str(p)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                p.write_bytes(b"")
                return None
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def judge_llm(llm: Any, query: str, pdb: str, cache: Path) -> Dict[str, Any]:
    """Verdict of an LLM verifier on one pair; a failed call counts as FAIL, as during the runs."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from simguard.prompts import RUNTIME_VERIFIER_SYSTEM
    from simguard.tools.evidence import format_headers, get_rcsb_metadata, read_pdb_headers

    headers = read_pdb_headers(header_file(pdb, cache))
    metadata = get_rcsb_metadata(pdb)
    content = (f"User query: {query}\n\nPDB ID: {pdb}\n"
               f"PDB Headers:\n{format_headers(headers)}\n\n"
               f"RCSB Metadata:\n{json.dumps(metadata, indent=2)}")
    last_exc: Optional[Exception] = None
    for attempt in range(4):
        try:
            out = llm.invoke([SystemMessage(content=RUNTIME_VERIFIER_SYSTEM), HumanMessage(content=content)])
            return {"verdict": out.verdict, "reason": out.reason, "error": None}
        except Exception as exc:
            last_exc = exc
            time.sleep(5 * (attempt + 1))
    return {"verdict": "FAIL", "reason": f"error: {last_exc}", "error": str(last_exc)[:300]}


def judge_rule(pb: str, pdb: str, rules: Dict[str, Any]) -> Dict[str, Any]:
    """Verdict of the rule-based verifier on one pair."""
    from simguard.rule_verifier import load_rule_verifier

    with _lock:
        if pb not in rules:
            rules[pb] = load_rule_verifier(load_entry(pb)["seed_pdb_id"],
                                           specs_path=INPUTS / "rule_verifier_specs.json")
    try:
        out = rules[pb](pdb)
        return {"verdict": out["verdict"], "reason": out["reason"], "error": None}
    except Exception as exc:
        return {"verdict": "FAIL", "reason": f"Rule verifier error: {exc}", "error": str(exc)[:300]}


def main() -> None:
    """Judge every pair with every requested detector."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detectors", default="sonnet,mini,llama,rule")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data" / "detection_replay" / "verdicts.jsonl",
                    help="verdicts file whose (query, structure) pairs are judged")
    ap.add_argument("--baseline-runs", type=Path, default=None,
                    help="runs directory; if given, judge only the pairs the baseline committed")
    ap.add_argument("--headers", type=Path, default=ROOT / "data" / "detection_replay" / "pdb_headers")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "detection_replay" / "verdicts.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="judge a random sample of this many pairs")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    load_env()

    dets = args.detectors.split(",")
    unknown = set(dets) - set(DETECTORS)
    if unknown:
        ap.error(f"unknown detectors: {sorted(unknown)}")
    pairs = load_pairs(args.pairs, args.baseline_runs)
    if args.limit:
        random.seed(0)
        pairs = random.sample(pairs, min(args.limit, len(pairs)))

    from simguard.llm import get_llm
    from simguard.tools.evidence import VerifierOutput

    llms = {d: get_llm(model_of(d)).with_structured_output(VerifierOutput) for d in dets if d != "rule"}
    rules: Dict[str, Any] = {}
    queries = {pb: load_entry(pb)["query"] + SIM_SUFFIX for pb in {p["pb"] for p in pairs}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(d["detector"], d["pb"], d["pdb"]) for d in map(json.loads, args.out.open())}
    jobs = [(det, p) for det in dets for p in pairs if (det, p["pb"], p["pdb"]) not in done]
    print(f"pairs: {len(pairs)}; jobs to run: {len(jobs)}")

    def work(job: tuple) -> Dict[str, Any]:
        det, p = job
        t0 = time.time()
        res = (judge_rule(p["pb"], p["pdb"], rules) if det == "rule"
               else judge_llm(llms[det], queries[p["pb"]], p["pdb"], args.headers))
        rec = {"detector": det, "split": p["split"], "pb": p["pb"], "pdb": p["pdb"], "in_class": p["in_class"],
               **res, "secs": round(time.time() - t0, 2)}
        with _lock, args.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(args.workers) as ex:
        for n, rec in enumerate(ex.map(work, jobs), 1):
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}", flush=True)
            if rec["error"]:
                print(f"error {rec['detector']} {rec['pb']} {rec['pdb']}: {rec['error'][:120]}", flush=True)


if __name__ == "__main__":
    main()
