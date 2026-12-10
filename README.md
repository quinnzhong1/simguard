# SimGuard: Self-Correcting Structure Retrieval for Agent-Driven Molecular Dynamics Simulation

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25069595.svg)](https://doi.org/10.5281/zenodo.25069595)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25063562.svg)](https://doi.org/10.5281/zenodo.25063562)

This repository contains the code, benchmark and analysis scripts for the paper
*SimGuard: Self-Correcting Structure Retrieval for Agent-Driven Molecular Dynamics Simulation*.

An LLM agent that sets up a molecular dynamics (MD) simulation from a natural-language request must
first retrieve a structure from the Protein Data Bank (PDB). Many PDB entries can answer the same
request, and a plausible but wrong entry passes silently into an expensive simulation. SimGuard
checks each retrieved structure against the request before anything is simulated, and on a failed
check returns the verifier's feedback to the researcher agent so that it can retry.

The repository has four parts.

| Directory                         | Contents                                                                                                         |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| [`protbench/`](protbench/)       | ProtBench: 118 queries, each with the set of PDB entries that answer it, a scorer, and the construction pipeline |
| [`src/simguard/`](src/simguard/) | The systems: the baseline agent, SimGuard with three verifiers, and the ten variants of the ablation study       |
| [`experiments/`](experiments/)   | Scripts that run every experiment of the paper and the controlled detection replay                               |
| [`analysis/`](analysis/)         | Scripts that regenerate every table and figure of the paper from the run records                                 |

The run records of all experiments (11,210 runs), the detection replay verdicts and the NCBD/ACTR
example runs are in a separate data record on Zenodo: [10.5281/zenodo.25063562](https://doi.org/10.5281/zenodo.25063562).
[`results/paper/`](results/paper/) holds the outputs of the analysis scripts on those records.

## Installation

The code was developed and tested on Linux with Python 3.9 and a CUDA GPU (for the MD runs only).

```bash
conda env create -f environment.yml          # Python 3.9, OpenMM 7.7, PDBFixer, CUDA toolkit, GROMACS
conda activate simguard
pip install --no-deps -r requirements.txt     # exact versions used in the paper
pip install --no-deps -e .
pytest                                        # offline tests, no API calls
```

`requirements.txt` pins every package to the version used for the paper. Install it with `--no-deps`:
some pinned packages declare version ranges that exclude other pins (for example `langchain` and
`langsmith`), although the pinned combination works.

To reproduce the tables and figures you need only this installation and the Zenodo data record. To
run new experiments you also need API keys and, for the MD runs, the CHARMM36 force field.

### API keys

Copy `.env.example` to `.env` and fill in the keys. `.env` is ignored by git.

| Variable                                               | Needed for                                                                              |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`                                     | All systems (gpt-4o-mini agents) and the construction pipeline                          |
| `ANTHROPIC_API_KEY`                                  | The Claude Sonnet 4.6 verifier, researcher and reranker                                 |
| `TAVILY_API_KEY`                                     | Web search by the researcher agent                                                      |
| `LLAMA_BASE_URL`, `LLAMA_API_KEY`, `LLAMA_MODEL` | The Llama-3.3-70B verifier (any OpenAI-compatible endpoint)                             |
| `GMX_ff`, `GMX_mdp`                                | MD runs: absolute paths to `md_inputs/charmm36-feb2021.ff` and `md_inputs/ions.mdp` |
| `RULE_VERIFIER_CACHE`                                | Directory for cached RCSB and UniProt responses of the rule-based verifier              |

The Llama-3.3-70B verifier needs an endpoint that serves Llama-3.3-70B-Instruct. In the paper it
ran on a dedicated Together AI endpoint in BF16. Together AI no longer serves this model on its
serverless API, so use a dedicated endpoint or another OpenAI-compatible provider and set
`LLAMA_BASE_URL` and `LLAMA_MODEL` accordingly. A verifier call that fails counts as a FAIL verdict,
as in the paper's runs. If many runs end after ten FAIL verdicts without a commit, check the endpoint
first.

### Force field

The MD runs use the CHARMM36 (February 2021) force field for GROMACS, which is not redistributed
here. Download it with

```bash
bash md_inputs/get_charmm36.sh
```

which fetches the archive from the MacKerell laboratory and checks its SHA-256 checksum.

## Reproducing the paper's tables and figures

Download the Zenodo data record, unpack it into `data/`, and run the analysis scripts:

```bash
mkdir -p data
for f in /path/to/record/runs_*.tar.gz; do tar -xzf "$f" -C data; done
cp /path/to/record/runs_index.csv data/runs/index.csv
tar -xzf /path/to/record/detection_replay.tar.gz -C data
tar -xzf /path/to/record/example_runs.tar.gz -C data
bash analysis/make_all.sh                     # writes results/analysis/
```

Every number in the outputs equals the corresponding number in the paper, and they match the files
in `results/paper/`. [`analysis/README.md`](analysis/README.md) maps each table and figure to its
script.

## Running the experiments

[`experiments/README.md`](experiments/README.md) gives the command, scale, cost and run time of each
experiment. A minimal run of one system on one query:

```bash
python experiments/run_one.py --system simguard_gpt4omini --pb-id PB001 --rep 1 --gpu 0
```

Results of new runs differ from the released ones in detail: the agents use web search and live
LLM APIs, and both change over time.

## Scoring your own system on ProtBench

A run is correct if the PDB entry it hands to the simulator is in the query's acceptable set
(case-insensitive). See [`protbench/README.md`](protbench/README.md):

```bash
python protbench/score.py PB001 1MBN                 # one retrieval
python protbench/score.py --runs retrievals.json     # {"PB001": ["1MBN", null], "PB002": ["1A8J"]}
```

## Citation

```bibtex
@article{zhong2026simguard,
  title   = {SimGuard: Self-Correcting Structure Retrieval for Agent-Driven Molecular Dynamics Simulation},
  author  = {Zhong, Sijia and Huang, Ying and Yin, Miao and Pan, Jen Q. and Jiao, Jing and Ji, Yuede},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). It builds on SimAgent, whose MIT
notice is kept in `LICENSE`. ProtBench, the run records and the analysis outputs are released under
CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)). ProtBench uses PDB entries (CC0) and UniProt accessions
(CC BY 4.0).
