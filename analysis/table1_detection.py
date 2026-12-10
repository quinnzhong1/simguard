"""Table 1 and Supplementary Table S4: error detection in the controlled replay.

Each verifier judges every distinct (query, structure) proposal once. Table 1 weights each
proposal by how often the baseline committed it, so the counts cover the baseline's committed
retrievals. The script also reports the correlation between a query's over-rejection rate and the
size of its acceptable set, and the time and tokens per verdict. Table S4 adds query-level bootstrap intervals and the agreement between replay
verdicts and the verdicts the same verifier gave during the runs.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

import common as C

DETECTORS = ["mini", "sonnet", "llama", "rule"]
LABEL = {"mini": "gpt-4o-mini", "sonnet": "Sonnet 4.6", "llama": "Llama-3.3-70B", "rule": "Rule-based"}
IN_RUN = {C.SIMGUARD: "sonnet", C.MINI: "mini", "variant_08": "rule", C.LLAMA: "llama"}
N_BOOT = 10_000
SEED = 20261121
SEED_LLAMA = 20261204


def load_verdicts(replay_dir: Path) -> Dict[Tuple[str, str, str], Dict]:
    """Replay verdicts keyed by (detector, query, structure)."""
    out = {}
    for d in map(json.loads, (replay_dir / "verdicts.jsonl").open()):
        out[(d["detector"], d["pb"], d["pdb"])] = d
    return out


def share(num: float, den: float) -> str:
    """Percentage with one decimal, or -- for an empty denominator."""
    return f"{100 * num / den:.1f}" if den else "--"


def boot_stats(rows: List[Tuple[str, bool, bool, float]], rng: np.random.Generator) -> Dict:
    """Weighted counts and bootstrap intervals for accuracy, false-pass and over-rejection rates."""
    pbs = sorted({r[0] for r in rows})
    idx = {p: i for i, p in enumerate(pbs)}
    cnt = np.zeros((len(pbs), 4))
    for pb, inc, ok, w in rows:
        j = 0 if (inc and ok) else 1 if (not inc and ok) else 2 if inc else 3
        cnt[idx[pb], j] += w

    def metrics(c: np.ndarray) -> Dict[str, float]:
        tp, fp, fn, tn = c
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"acc": (tp + tn) / c.sum(), "fpr": fp / (fp + tn), "orr": fn / (tp + fn)}

    point = metrics(cnt.sum(0))
    boots = collections.defaultdict(list)
    for _ in range(N_BOOT):
        s = cnt[rng.integers(0, len(pbs), len(pbs))].sum(0)
        for k, v in metrics(s).items():
            boots[k].append(v)
    out = {k: (point[k], np.nanpercentile(boots[k], 2.5), np.nanpercentile(boots[k], 97.5)) for k in point}
    out["counts"] = tuple(cnt.sum(0))
    return out


def main() -> None:
    args = C.parser(__doc__).parse_args()
    verdicts = load_verdicts(args.replay_dir)
    runs = C.load_runs(args.runs_dir, [C.BASELINE, *IN_RUN])
    weight = collections.Counter((r["pb"], r["committed"]) for r in runs
                                 if r["system"] == C.BASELINE and r["committed"])
    missing = sum(w for k, w in weight.items() if any((d, *k) not in verdicts for d in DETECTORS))
    weight = collections.Counter({k: w for k, w in weight.items() if all((d, *k) in verdicts for d in DETECTORS)})
    rep = C.Report("Error detection in the controlled replay")

    rows = []
    for det in DETECTORS:
        c = collections.Counter()
        for (pb, pdb), w in weight.items():
            d = verdicts[(det, pb, pdb)]
            c[("TP" if d["verdict"] == "PASS" else "FN") if d["in_class"]
              else ("FP" if d["verdict"] == "PASS" else "TN")] += w
        n = sum(c.values())
        rows.append([LABEL[det], c["TP"], c["FP"], c["FN"], c["TN"], share(c["TP"] + c["TN"], n),
                     share(c["TP"], c["TP"] + c["FP"]), share(c["TP"], c["TP"] + c["FN"])])
    rep.table(f"Table 1: detection on the {sum(weight.values())} retrievals committed by the baseline "
              f"({len(weight)} distinct)",
              ["Verifier", "TP", "FP", "FN", "TN", "Acc. (%)", "Prec. (%)", "Rec. (%)"], rows)
    if missing:
        rep.text(f"{missing} committed retrievals have no replay verdict and are left out.")

    gsize = {r["pb"]: len(r["gt"]) for r in runs}
    rows = []
    for det in DETECTORS:
        per_q = collections.defaultdict(lambda: [0, 0])
        for (pb, pdb), w in weight.items():
            d = verdicts[(det, pb, pdb)]
            if d["in_class"]:
                per_q[pb][0] += w
                per_q[pb][1] += 0 if d["verdict"] == "PASS" else w
        qs = sorted(per_q)
        rho, p = (spearmanr([gsize[q] for q in qs], [per_q[q][1] / per_q[q][0] for q in qs]) if len(qs) > 2
                  else (float("nan"), float("nan")))
        secs = [verdicts[(det, pb, pdb)]["secs"] for (pb, pdb) in weight
                if verdicts[(det, pb, pdb)].get("secs") is not None]
        system = next(s for s, d in IN_RUN.items() if d == det)
        rs = [r for r in runs if r["system"] == system]
        tok = sum(r["verifier_tokens"] for r in rs) / max(1, sum(r["verifier_calls"] for r in rs))
        rows.append([LABEL[det], len(qs), f"{rho:.2f}", f"{p:.3f}", f"{np.mean(secs):.1f}" if secs else "--",
                     f"{tok:.0f}" if det != "rule" else "--"])
    rep.table("Over-rejection against acceptable-set size, and cost per verdict",
              ["Verifier", "Queries", "Spearman rho", "P", "Seconds per verdict (replay)",
               "Tokens per verdict (runs)"], rows)

    rng = {"sonnet": np.random.default_rng(SEED), "mini": None, "rule": None,
           "llama": np.random.default_rng(SEED_LLAMA)}
    rng["mini"] = rng["rule"] = rng["sonnet"]
    order = ["sonnet", "mini", "rule", "llama"]
    results = {}
    for view in ("distinct", "weighted"):
        for det in order:
            pairs = [(pb, d["in_class"], d["verdict"] == "PASS",
                      1.0 if view == "distinct" else float(weight.get((pb, pdb), 0)))
                     for (dt, pb, pdb), d in verdicts.items() if dt == det]
            kept = [p for p in pairs if p[3] > 0]
            results[(view, det)] = boot_stats(kept, rng[det]) if kept else None

    agree = {}
    for system, det in IN_RUN.items():
        same = tot = 0
        for r in runs:
            if r["system"] != system:
                continue
            for a in r["attempts"]:
                pid = (a.get("pdb_id") or "").upper()
                d = verdicts.get((det, r["pb"], pid))
                if pid and a.get("verdict") in ("PASS", "FAIL") and d is not None:
                    tot += 1
                    same += a["verdict"] == d["verdict"]
        agree[det] = (same, tot)

    fmt = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    for view, title in (("weighted", "Table S4: detection replay with 95% CIs (baseline-committed retrievals)"),
                        ("distinct", "Detection replay on distinct proposals (each counted once)")):
        rows = []
        for det in DETECTORS:
            s = results[(view, det)]
            same, tot = agree[det]
            if s is None:
                rows.append([LABEL[det], 0, "--", "--", "--", f"{share(same, tot)} ({same}/{tot})"])
                continue
            tp, fp, fn, tn = s["counts"]
            rows.append([LABEL[det], f"{tp + fp + fn + tn:.0f}", fmt(s["acc"]), fmt(s["fpr"]), fmt(s["orr"]),
                         f"{share(same, tot)} ({same}/{tot})"])
        rep.table(title, ["Verifier", "Verdicts", "Accuracy (%)", "False-pass rate (%)",
                          "Over-rejection rate (%)", "Agreement with run-time verdicts (%)"], rows)
    rep.write(args.out, "table1_detection.md")


if __name__ == "__main__":
    main()
