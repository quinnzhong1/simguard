# Experiments

All experiments run the systems in `src/simguard/` on the 118 ProtBench queries. Each system is
identified by the id used throughout the code, the run records and the analysis.

## Systems

| System id | Name in the paper | Runs per query | MD | Verifier | Researcher |
|---|---|---|---|---|---|
| `baseline` | Baseline | 10 | yes | none | gpt-4o-mini |
| `simguard` | SimGuard | 10 | yes | Claude Sonnet 4.6 | gpt-4o-mini |
| `simguard_gpt4omini` | SimGuard, gpt-4o-mini verifier | 10 | yes | gpt-4o-mini | gpt-4o-mini |
| `simguard_llama` | SimGuard, Llama-3.3-70B verifier | 10 | no | Llama-3.3-70B | gpt-4o-mini |
| `variant_01` | 1. Blind retry | 5 | no | none: FAIL until the scheduled attempt K, with the list of tried IDs | gpt-4o-mini |
| `variant_02` | 2. Search instruction | 5 | no | none: the baseline plus one checking instruction | gpt-4o-mini |
| `variant_03` | 3. Self-judged retry | 5 | no | the researcher model judges its own attempt, without database evidence | gpt-4o-mini |
| `variant_04` | 4. Verdict only | 5 | no | Claude Sonnet 4.6, returns PASS or FAIL only | gpt-4o-mini |
| `variant_05` | 5. Verdict and rejected IDs | 5 | no | Claude Sonnet 4.6, verdict plus the rejected IDs | gpt-4o-mini |
| `variant_06` | 6. Plus search suggestion | 5 | no | Claude Sonnet 4.6, full feedback plus a search suggestion | gpt-4o-mini |
| `variant_07` | 7. Sonnet researcher | 5 | no | none | Claude Sonnet 4.6 |
| `variant_08` | 8. Rule-based verifier | 5 | no | rules on RCSB and UniProt fields | gpt-4o-mini |
| `variant_09` | 9. Top-k with reranking | 5 | no | none: Claude Sonnet 4.6 picks one of five candidates | gpt-4o-mini |
| `variant_10` | 10. SimGuard, Sonnet researcher | 5 | no | Claude Sonnet 4.6 | Claude Sonnet 4.6 |
| `baseline_multi_download` | Baseline, no single-download rule | 5 | no | none | gpt-4o-mini |

The manager and the simulator agent are gpt-4o-mini in every system. Systems without MD run the same
graph with a stub simulator that accepts the committed structure without simulating it, because
retrieval is what these experiments compare. MD runs request one 50 ps simulation at 313 K, run
with OpenMM on a GROMACS topology built with CHARMM36. `src/simguard/variants.py` holds the full configuration of every system.

## Experiment groups

`run_batch.py` runs a group of systems on all queries. Repetition r of every system on a query runs
in the same block of time, so the systems see the same web search results and database state. A run
whose `result.json` reports `completed` is skipped, so a batch can be restarted at any time. When the
batch ends, it writes `index.csv`, which the analysis scripts read.

```bash
python experiments/run_batch.py --experiment main_end_to_end --gpus 0,1,2,3
python experiments/run_batch.py --experiment llama_verifier
python experiments/run_batch.py --experiment variants
python experiments/run_batch.py --experiment baseline_multi_download
python experiments/run_batch.py --experiment variants --dry-run              # print the plan only
python experiments/run_batch.py --experiment variants --pb-ids PB001,PB002 --max-reps 1
```

The table gives the scale and the cost of each group in the paper's runs. LLM cost is at list prices
without prompt-cache discounts. Run time is summed over runs; divide it by the number of parallel
slots (`--stub-slots`, and `--gpus` times `--slots-per-gpu` for MD runs).

| Group | Systems | Runs | LLM cost (USD) | Web searches | Run time (h) |
|---|---|---|---|---|---|
| `main_end_to_end` | `baseline`, `simguard`, `simguard_gpt4omini` | 3,540 | about 40 | about 3,500 | 90, of which 53 h in MD |
| `llama_verifier` | `simguard_llama` | 1,180 | about 4, plus the Llama endpoint | about 2,100 | 10 |
| `variants` | `variant_01` to `variant_10` | 5,900 | about 220 | about 7,100 | 73 |
| `baseline_multi_download` | `baseline_multi_download` | 590 | about 1 | about 300 | 3 |

Most of the cost of the variants comes from the systems with a Claude Sonnet 4.6 researcher
(variants 7 and 10) and from variant 4, whose runs often use all ten verdicts.

### One run

```bash
python experiments/run_one.py --system simguard --pb-id PB001 --rep 1 --gpu 0
python experiments/run_one.py --system variant_05 --pb-id PB001 --rep 1
```

Each run writes `results/runs/<system>/<pb_id>/run_<rep>/`:

| File | Contents |
|---|---|
| `result.json` | Status (`completed`, `error` or `timeout`), error message, start and end time |
| `metrics.json` | Run metadata, every verdict, the committed structure, tokens and time per agent, and the MD outcome |
| `researcher_trace.jsonl` | Every researcher step: prompts, tool calls and tool results |
| `mas_output.txt` | The messages of the multi-agent conversation |

The released run records on Zenodo have the same layout.

### Frozen inputs

| File | Used by |
|---|---|
| `inputs/blind_retry_schedule.json` | Variant 1: the attempt K at which each run passes, drawn once from SimGuard's verdict counts |
| `inputs/rule_verifier_specs.json` | Variant 8 and the replay: the identity specification of each query, extracted once by Claude Sonnet 4.6 |
| `inputs/ncbd_example.json` | The NCBD/ACTR example of Fig. 1 |

The rule-based verifier queries RCSB and UniProt and caches the responses in `RULE_VERIFIER_CACHE`.
The Zenodo record includes the cache from the paper's runs. During the paper's batch the RCSB sequence
search failed temporarily for the anchors of four extension queries (PB110, PB114, PB115, PB117). The
verifier treats a failed lookup as "not in the sequence cluster", so some verdicts of variant 8 on
these queries are FAIL where the cached responses now give PASS. With the released cache, 53 of the
1,431 run-time verdicts of variant 8 come out differently, all on these four queries.

## Controlled detection replay

The replay gives every verifier the same fixed set of (query, structure) pairs, with the same prompt
and evidence as during the runs. By default it judges the 1,216 pairs in the released verdicts file.

```bash
python experiments/detection_replay.py                                   # all pairs, all four verifiers
python experiments/detection_replay.py --baseline-runs data/runs         # the 241 pairs behind Table 1
python experiments/detection_replay.py --detectors sonnet,mini --limit 10
```

Verdicts are appended to `results/detection_replay/verdicts.jsonl`, so an interrupted replay resumes.
The PDB header files are read from `data/detection_replay/pdb_headers/` and downloaded from RCSB
when missing. The replay set contains every distinct pair proposed in the experiment batches: 1,130
of the pairs appear in the released runs, and 86 were proposed only by two configurations that are
not reported in the paper.

## NCBD/ACTR example

```bash
for rep in $(seq 1 10); do
  python experiments/run_one.py --inputs experiments/inputs/ncbd_example.json --pb-id NCBD \
      --system baseline --rep $rep --gpu 0
  python experiments/run_one.py --inputs experiments/inputs/ncbd_example.json --pb-id NCBD \
      --system simguard --rep $rep --gpu 0
done
```

## Reproducibility

The agents use live LLM APIs, Tavily web search and the RCSB and UniProt services. Model versions,
search results and database contents change over time, so new runs reproduce the paper's results in
distribution, not run by run. The manager, researcher, verifier and reranker use temperature 0;
the simulator agent uses the provider's default. The released run records let every
reported number be recomputed exactly.
