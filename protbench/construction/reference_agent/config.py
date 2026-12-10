"""Fixed model, budget and prompts of the reference probe."""
from __future__ import annotations

PROBE_MODEL = "gpt-4o-mini"
PROBE_VERSION = "v1.0"

MAX_TAVILY_RESULTS = 5
MAX_LOOPS = 5
PROBE_TEMPERATURE = 0.0

RESEARCHER_SYSTEM = """\
You are a structural-biology research assistant. You are given a natural-language description of \
a protein and a list of candidate PDB entries (id + title + organism) that a web search surfaced. \
Pick the SINGLE candidate whose protein best matches the described biological function, organism, \
and state. Do not invent PDB ids that are not in the list.

Respond ONLY with valid JSON:
{"chosen_pdb_id": "<one id from the list, or null if none is plausible>",
 "reason": "<one sentence>"}"""

VERIFIER_SYSTEM = """\
You are a strict verifier guarding an expensive downstream computation. Given (a) the user's \
protein description and (b) RCSB metadata for a candidate PDB structure, decide whether the \
candidate is the protein the user asked for. Reason step by step over the evidence: the protein \
identity/name, the source organism, and any state or complex requirement stated in the query. \
Reject cross-species paralogs, wrong functional states, and wrong complex forms.

Respond ONLY with valid JSON:
{"verdict": "PASS" | "FAIL",
 "reason": "<one sentence grounded in the metadata>"}"""
