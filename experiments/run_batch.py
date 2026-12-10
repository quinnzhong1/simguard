"""Run an experiment group (all its systems x queries x repetitions) with resume.

Jobs are interleaved by query: repetition r of every system on a query runs in the same block,
so all systems see the same external conditions (search index, RCSB, API versions) at about the
same time. Retrieval-only runs and MD runs use separate pools of slots. A run whose
``result.json`` reports ``completed`` is skipped, so the command can be restarted at any time.

Examples:
    python experiments/run_batch.py --experiment variants --dry-run
    python experiments/run_batch.py --experiment main_end_to_end --gpus 0,1 --slots-per-gpu 2
    python experiments/run_batch.py --experiment variants --pb-ids PB001,PB002 --max-reps 1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN_ONE = Path(__file__).resolve().parent / "run_one.py"
PROTBENCH = ROOT / "protbench" / "protbench.json"
SEED = 20261119


@dataclass
class Job:
    """One run."""

    system: str
    pb_id: str
    rep: int
    md: bool


def build_jobs(systems: List[str], reps_of: Dict[str, int], pb_ids: List[str], seed: int = SEED) -> List[Job]:
    """Return the jobs in rep-major, query-interleaved order with seeded shuffles."""
    from simguard.variants import VARIANTS

    jobs: List[Job] = []
    for rep in range(1, max(reps_of.values()) + 1):
        order = list(pb_ids)
        random.Random(f"{seed}|queries|{rep}").shuffle(order)
        for pb in order:
            vs = [s for s in systems if reps_of[s] >= rep]
            random.Random(f"{seed}|systems|{rep}|{pb}").shuffle(vs)
            jobs.extend(Job(s, pb, rep, VARIANTS[s].simulator == "real") for s in vs)
    return jobs


def run_dir(out: Path, job: Job) -> Path:
    """Return the run directory of ``job``."""
    return out / job.system / job.pb_id / f"run_{job.rep}"


def is_done(out: Path, job: Job) -> bool:
    """Return True if the job already finished."""
    p = run_dir(out, job) / "result.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "completed"
    except json.JSONDecodeError:
        return False


def write_index(out: Path) -> int:
    """Write ``index.csv`` over every run under ``out`` for the analysis scripts; return the row count."""
    entries = {e["pb_id"]: e for e in json.loads(PROTBENCH.read_text())["entries"]}
    rows = []
    for res in sorted(out.glob("*/*/run_*/result.json")):
        r = json.loads(res.read_text())
        e = entries.get(r["pb_id"])
        if e is None:
            continue
        try:
            json.loads((res.parent / "metrics.json").read_text())
            has_metrics = 1
        except (OSError, json.JSONDecodeError):
            has_metrics = 0
        rows.append({"system": r["system"], "pb_id": r["pb_id"], "rep": r["rep"], "status": r["status"],
                     "seed_pdb_id": e["seed_pdb_id"], "split": e["split"], "has_metrics": has_metrics})
    rows.sort(key=lambda x: (x["system"], x["pb_id"], x["rep"]))
    with (out / "index.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["system", "pb_id", "rep", "status", "seed_pdb_id", "split", "has_metrics"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main() -> int:
    """Plan and run the batch."""
    from simguard.variants import EXPERIMENTS, REPS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--systems", default=None, help="comma-separated subset of the experiment's systems")
    ap.add_argument("--pb-ids", default=None, help="comma-separated subset of query ids")
    ap.add_argument("--max-reps", type=int, default=None, help="cap the repetitions of every system")
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--stub-slots", type=int, default=4, help="concurrent retrieval-only runs")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices for MD runs")
    ap.add_argument("--slots-per-gpu", type=int, default=1)
    ap.add_argument("--timeout-min", type=float, default=15, help="wall-clock limit of one run")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = ap.parse_args()

    systems = EXPERIMENTS[args.experiment]
    if args.systems:
        sub = args.systems.split(",")
        unknown = set(sub) - set(systems)
        if unknown:
            ap.error(f"not in {args.experiment}: {sorted(unknown)}")
        systems = [s for s in systems if s in sub]
    reps_of = {s: min(REPS[s], args.max_reps or REPS[s]) for s in systems}
    entries = json.loads(PROTBENCH.read_text())["entries"]
    pb_ids = [e["pb_id"] for e in entries]
    if args.pb_ids:
        pb_ids = [p for p in pb_ids if p in set(args.pb_ids.split(","))]
    out = Path(args.out).resolve()
    jobs = build_jobs(systems, reps_of, pb_ids)
    pending = [j for j in jobs if not is_done(out, j)]
    n_md = sum(j.md for j in pending)
    print(f"experiment={args.experiment} out={out}")
    print("systems x reps: " + ", ".join(f"{s} x{reps_of[s]}" for s in systems))
    print(f"queries={len(pb_ids)} jobs={len(jobs)} pending={len(pending)} (MD {n_md}, retrieval-only {len(pending) - n_md})")
    if args.dry_run:
        return 0
    if not pending:
        print(f"index.csv: {write_index(out)} runs")
        return 0

    stub_slots: "queue.Queue[int]" = queue.Queue()
    for i in range(args.stub_slots):
        stub_slots.put(i)
    gpu_slots: "queue.Queue[tuple]" = queue.Queue()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    for k in range(args.slots_per_gpu):
        for i, g in enumerate(gpus):
            gpu_slots.put((g, 1 + k * len(gpus) + i))
    counts = {"completed": 0, "error": 0, "timeout": 0}
    lock = threading.Lock()

    def run(job: Job) -> None:
        pool = gpu_slots if job.md else stub_slots
        slot = pool.get()
        try:
            cmd = [sys.executable, str(RUN_ONE), "--system", job.system, "--pb-id", job.pb_id,
                   "--rep", str(job.rep), "--out", str(out)]
            if job.md:
                cmd += ["--gpu", slot[0], "--slot", str(slot[1])]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
            try:
                proc.wait(timeout=args.timeout_min * 60)
                res = run_dir(out, job) / "result.json"
                status = json.loads(res.read_text()).get("status", "error") if res.exists() else "error"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                status = "timeout"
                res = run_dir(out, job) / "result.json"
                if res.exists():
                    r = json.loads(res.read_text())
                    r.update(status="timeout", ended_at=time.time())
                    res.write_text(json.dumps(r, indent=2))
            with lock:
                counts[status if status in counts else "error"] += 1
                done = sum(counts.values())
                print(f"[{done}/{len(pending)}] {job.system} {job.pb_id} run_{job.rep}: {status}", flush=True)
        finally:
            pool.put(slot)

    threads: List[threading.Thread] = []
    capacity = threading.Semaphore(args.stub_slots + len(gpus) * args.slots_per_gpu)
    for job in pending:
        capacity.acquire()

        def target(j: Job = job) -> None:
            try:
                run(j)
            finally:
                capacity.release()

        t = threading.Thread(target=target, daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    print(json.dumps(counts))
    print(f"index.csv: {write_index(out)} runs")
    return 0 if counts["completed"] == len(pending) else 1


if __name__ == "__main__":
    sys.exit(main())
