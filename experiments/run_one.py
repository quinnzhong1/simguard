"""Run one system on one ProtBench query once and write ``<out>/<system>/<pb_id>/run_<rep>/``."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PROTBENCH = ROOT / "protbench" / "protbench.json"
INPUTS = ROOT / "experiments" / "inputs"
SIM_SUFFIX = " Please run 1 molecular dynamics simulation at 313 K for 50 ps."


def load_env() -> None:
    """Load ``.env`` from the repository root when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def load_entry(pb_id: str, inputs: Path = PROTBENCH) -> Dict[str, Any]:
    """Return the entry of ``pb_id`` from a query file (ProtBench by default)."""
    for e in json.loads(inputs.read_text())["entries"]:
        if e["pb_id"] == pb_id:
            return e
    raise KeyError(f"{pb_id} is not in {inputs.name}")


def load_k(pb_id: str, rep: int) -> int:
    """Return the frozen attempt K at which a variant 1 run passes."""
    sched = json.loads((INPUTS / "blind_retry_schedule.json").read_text())
    return int(sched["k"][pb_id][str(rep)])


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def main(argv: Optional[list] = None) -> int:
    """Run one system on one query and return the exit code."""
    load_env()
    import simguard
    from simguard.metrics import METRICS, finalize_run, start_run
    from simguard.team import SimGuardTeam, run_graph
    from simguard.tracer import ResearcherTracer
    from simguard.variants import VARIANTS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--pb-id", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"), help="root of the run directories")
    ap.add_argument("--gpu", default=None, help="GPU index for systems that run MD")
    ap.add_argument("--slot", type=int, default=0, help="selects the Parsl port range when runs share a machine")
    ap.add_argument("--inputs", type=Path, default=PROTBENCH, help="query file with the same schema as ProtBench")
    args = ap.parse_args(argv)

    variant = VARIANTS[args.system]
    entry = load_entry(args.pb_id, args.inputs)
    query = entry["query"] + SIM_SUFFIX
    real = variant.simulator == "real"
    if real and args.gpu is None:
        ap.error(f"{args.system} runs MD and needs --gpu")
    null_k = load_k(args.pb_id, args.rep) if variant.judge == "null_k" else None
    rule_judge = None
    if variant.judge == "rule":
        from simguard.rule_verifier import load_rule_verifier

        rule_judge = load_rule_verifier(entry["seed_pdb_id"], INPUTS / "rule_verifier_specs.json")

    base = Path(args.out).resolve() / args.system / args.pb_id
    run_dir = base / f"run_{args.rep}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    ctx = start_run(base_runs_dir=str(base), run_id=f"run_{args.rep}")
    result_path = Path(ctx.run_dir) / "result.json"
    result: Dict[str, Any] = {"system": args.system, "pb_id": args.pb_id, "rep": args.rep,
                              "gpu": args.gpu, "status": "started", "started_at": time.time()}
    write_json(result_path, result)
    METRICS.set_meta(
        variant_id=args.system, variant_config=variant.model_dump(), rep=args.rep,
        simulator=variant.simulator, retrieval_only=not real, gpu=args.gpu,
        code_version=simguard.__version__, benchmark_version=json.loads(args.inputs.read_text())["version"],
        benchmark_split=entry["split"], llm_model=variant.researcher_model, verifier_model=variant.judge_model,
        original_query=query, benchmark_id=entry["pb_id"], seed_pdb_id=entry["seed_pdb_id"],
        acceptable_pdb_ids=entry["acceptable_pdb_ids"], null_k=null_k,
        rule_spec=rule_judge.spec if rule_judge is not None else None)

    team = SimGuardTeam(variant=variant, parsl_run=real, null_k=null_k, rule_judge=rule_judge)
    parsl_loaded, exit_code, tracer = False, 0, None
    try:
        if real:
            from simguard.parsl_setup import ensure_env_bin_on_path, load_parsl_config, make_parsl_config

            ensure_env_bin_on_path()
            parsl_dir = os.path.join(ctx.run_dir, "parsl")
            os.makedirs(parsl_dir, exist_ok=True)
            load_parsl_config(make_parsl_config(parsl_dir, args.gpu, args.slot))
            parsl_loaded = True
        tracer = ResearcherTracer(log_dir=ctx.run_dir)

        def show(chunk: Dict[str, Any]) -> None:
            msgs = chunk.get("messages") if isinstance(chunk, dict) else None
            if msgs:
                print(msgs[-1])
                print("======================")

        last = run_graph(team, query, callbacks=[tracer], on_values=show)
        verified = last.get("verified_pdb_id") if last else None
        METRICS.set_meta(final_outcome="success" if verified else "completed", verified_pdb_id=verified,
                         verification_loop_count=(last or {}).get("verification_loop_count", 0))
        result["status"] = "completed"
    except BaseException as e:
        METRICS.set_meta(final_outcome="error", error_type=type(e).__name__, error_message=str(e))
        traceback.print_exc()
        result.update(status="error", error_type=type(e).__name__, error_message=str(e)[:2000])
        exit_code = 130 if isinstance(e, KeyboardInterrupt) else 1
    finally:
        if tracer is not None:
            tracer.close()
        finalize_run()
        print(f"metrics: {ctx.metrics_path}")
        if parsl_loaded:
            try:
                import parsl

                parsl.dfk().cleanup()
            except Exception as ce:
                print(f"parsl cleanup failed: {ce!r}", file=sys.stderr)
        result.update(ended_at=time.time(), exit_code=exit_code)
        write_json(result_path, result)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
