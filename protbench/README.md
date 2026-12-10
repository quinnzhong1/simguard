# ProtBench

ProtBench is a benchmark for retrieving protein structures from the Protein Data Bank (PDB) for
molecular dynamics (MD) simulation. Each of its 118 queries describes a protein by its biological
role, organism and state, without naming a PDB entry, and ends with the instruction "Please find and
download the PDB file." Many PDB entries can answer the same query, so each query comes with its
**acceptable set**: every PDB entry that is a correct answer.

## Files

| File | Contents |
|---|---|
| `protbench.json` | The benchmark: 118 entries with all fields below |
| `protbench.csv` | The same entries as a table; list fields are separated by `;` |
| `score.py` | Scorer (library and command line) |
| `construction/` | The pipeline that builds a benchmark of this kind from seed structures |

## Entry fields

| Field | Meaning |
|---|---|
| `pb_id` | Query id, `PB001` to `PB118` |
| `split` | `core` (108 queries) or `extension` (10 queries) |
| `query` | The natural-language query given to a system |
| `seed_pdb_id` | The PDB entry the query was written from; always in its own acceptable set |
| `anchor_uniprot` | UniProt accessions of the target protein |
| `organism` | Source organism of the seed |
| `constraints.domain` | Named domain the query is restricted to, or null |
| `constraints.state_exclude` | Functional state the query excludes (for example `deoxy`), or null |
| `constraints.complex` | Partner constraint: `tolerated`, `required` or `excluded` |
| `constraints.complex_required` | UniProt accessions that must all be present when a partner is required |
| `acceptable_pdb_ids` | The acceptable set, upper case |
| `n_acceptable` | Size of the acceptable set |
| `materialization.rule` | How the acceptable set was computed |
| `materialization.snapshot` | Date of the PDB snapshot the acceptable set was computed against |

## Scoring

A retrieval is correct if the retrieved PDB id is in the query's `acceptable_pdb_ids`
(case-insensitive). A run that retrieves nothing is incorrect. In the paper, the scored retrieval
is the structure a system hands to the simulator.

```bash
python score.py PB001 1MBN
python score.py --runs retrievals.json      # {"PB001": ["1MBN", null], "PB002": ["1A8J"]}
```

```python
from score import load_benchmark, is_correct, score_runs
bench = load_benchmark()
is_correct("PB001", "1mbn", bench)
```

## How the acceptable sets were built

Each acceptable set is a deterministic function of the query's identity specification and a dated
PDB snapshot.

* **Sequence cluster** (107 queries): all entries in the 95% sequence-identity cluster of the seed,
  kept if they map to an anchor UniProt accession or cover at least 50% of the anchor sequence.
  Entries in an excluded state, and entries with a partner when partners are excluded, are removed.
* **Complex** (11 queries): all entries that contain every required UniProt accession.

The core set was computed against the PDB snapshot of 2026-07-05, and the extension set against the
snapshot of 2026-10-05. Entries released after the snapshot are not in the acceptable sets.

## Composition

| Statistic | Value |
|---|---|
| Queries | 118 (108 core, 10 extension) |
| Distinct anchor protein sets | 117 |
| Distinct source organisms | 47 (most often *Homo sapiens*, 36 queries) |
| Acceptable-set size | 45 queries have 5 entries or fewer; 20 have 100 or more |
| Partner constraint | 96 tolerated, 11 required, 11 excluded |
| State constraint | 10 queries exclude a functional state |
| Domain scoping | 26 queries |
| Query length | 19 to 80 words, mean 49 |
| Seed chain length | 20 to 462 residues, median 124 |

## Construction pipeline

`construction/` contains the pipeline used to build the core set. Each step reads the previous
step's file and writes the next one under `construction/build/`.

| Step | Script | What it does |
|---|---|---|
| 0 | `00_select_seeds.py` | Nominates candidate seeds, removes duplicates of existing queries, keeps MD-tractable structures |
| 1 | `01_identity_spec.py` | Drafts the identity specification of each seed; state and partner fields are flagged for human review |
| 2 | `02_materialize_gt.py` | Computes the acceptable sets from the specifications |
| 3 | `03_query_draft.py` | Drafts a function-style query for each seed |
| 4 | `04_opro_refine.py` | Runs a fixed reference probe agent on each query and rewrites queries the probe cannot answer, for up to three rounds |
| 5 | `05_freeze_validate.py` | Checks that each seed is in its own set and labels every structure the probe retrieved |
| 6 | `06_publish.py` | Writes the benchmark in the format of `protbench.json` |

The pipeline uses gpt-4o for seed nomination, specification, query drafting and judging, and
gpt-4o-mini for query rewrites and the reference probe. It needs `OPENAI_API_KEY` and
`TAVILY_API_KEY`. Step 0 needs a candidate pool of about 30 or more (`--target`), because candidates
already in ProtBench and structures longer than 220 residues are removed. The fields flagged in step 1
were reviewed by hand before step 2. Re-running the pipeline produces a new benchmark, not ProtBench
itself: the LLM outputs, the web search results and the PDB change over time.

```bash
cd construction
python scripts/00_select_seeds.py --target 120
python scripts/01_identity_spec.py          # review build/gt_spec.json before step 2
python scripts/02_materialize_gt.py
python scripts/03_query_draft.py
python scripts/04_opro_refine.py
python scripts/05_freeze_validate.py
python scripts/06_publish.py
pytest tests                                # offline tests of the pipeline
```

## Intended use and limitations

ProtBench measures whether a system retrieves a structure that answers a query, as a step before
MD simulation. It does not measure the quality of a simulation. The acceptable sets follow fixed
rules on a dated snapshot, so a structure released later, or one that a domain expert would accept
for a specific purpose outside these rules, is scored as incorrect.

## License

ProtBench is released under CC BY 4.0 (`../LICENSE-DATA`). It is derived from PDB entries (RCSB PDB,
CC0) and UniProt accessions (UniProt, CC BY 4.0).
