"""System prompts, fixed instructions and structured-output schemas."""
from pydantic import BaseModel, Field

RUNTIME_VERIFIER_SYSTEM = (
    "You are a protein structure verifier. Determine whether a "
    "downloaded PDB file matches the user's query.\n\n"
    "Given:\n"
    "- User query\n"
    "- PDB file header (HEADER, TITLE, COMPND, SOURCE, KEYWDS)\n"
    "- RCSB metadata (title, keywords, experimental_method)\n\n"
    "Steps:\n"
    "1. Identify what protein/complex the query describes.\n"
    "2. Identify what the PDB file actually contains.\n"
    "3. Check key criteria: protein identity, organism, state.\n"
    "4. Verdict: PASS if structure matches query; FAIL if not.\n"
    "5. If FAIL: suggest specific keywords for a better search.\n\n"
    "--- Example 1 ---\n"
    "Query: 'E. coli adenylate kinase in the closed conformation'\n"
    "RCSB: title='Crystal structure of E. coli adenylate kinase (closed)'\n"
    "→ verdict: PASS\n\n"
    "--- Example 2 ---\n"
    "Query: 'E. coli adenylate kinase in the closed conformation'\n"
    "RCSB: title='Human adenylate kinase 1'\n"
    "→ verdict: FAIL, query_suggestion: 'Search for E. coli adenylate "
    "kinase AP5A RCSB or 1AKE'"
)


_RUNTIME_GIVEN_BLOCK = (
    "Given:\n"
    "- User query\n"
    "- PDB file header (HEADER, TITLE, COMPND, SOURCE, KEYWDS)\n"
    "- RCSB metadata (title, keywords, experimental_method)\n\n"
)


_SELF_GIVEN_BLOCK = (
    "Given:\n"
    "- User query\n"
    "- The researcher's own search and download transcript for this attempt\n\n"
)


SELF_JUDGE_SYSTEM = RUNTIME_VERIFIER_SYSTEM.replace(_RUNTIME_GIVEN_BLOCK, _SELF_GIVEN_BLOCK)


BASELINE_SUPERVISOR_PROMPT = (
    "You are a supervisor tasked to execute the plan with the"
    " following workers:  researcher and simulator."
    " Given the following conversation, respond with the worker to act next."
    " When finished, respond with FINISH."
)


GATE_SUPERVISOR_PROMPT = (
    "You are a supervisor coordinating researcher and simulator.\n\n"
    "Workers:\n"
    "- researcher: finds and downloads a protein PDB structure file.\n"
    "- simulator: runs MD simulation on the verified PDB (only when "
    "user requested).\n\n"
    "Routing rules:\n"
    "1. Route to researcher if no verified protein structure exists yet, "
    "or if verification failed.\n"
    "2. Route to simulator if a verified PDB structure exists AND the "
    "user requested a simulation.\n"
    "3. Respond FINISH when all requested tasks are complete.\n\n"
    "You will see PASS or FAIL verdicts from the verifier in the "
    "conversation. Use them to decide next steps."
)


RERANK_SUPERVISOR_PROMPT = (
    "You are a supervisor coordinating researcher and simulator.\n\n"
    "Workers:\n"
    "- researcher: finds and downloads a protein PDB structure file.\n"
    "- simulator: runs MD simulation on the selected PDB (only when "
    "user requested).\n\n"
    "Routing rules:\n"
    "1. Route to researcher if no selected protein structure exists yet.\n"
    "2. Route to simulator if a selected PDB structure exists AND the "
    "user requested a simulation.\n"
    "3. Respond FINISH when all requested tasks are complete.\n\n"
    "You will see the reranker's selection in the conversation. Use it to "
    "decide next steps."
)


RERANK_SYSTEM = (
    "You are a protein structure selector. Choose the single candidate PDB "
    "entry that best matches the user's query.\n\n"
    "Given:\n"
    "- User query\n"
    "- For each candidate: PDB file header (HEADER, TITLE, COMPND, SOURCE, "
    "KEYWDS) and RCSB metadata (title, keywords, experimental_method)\n\n"
    "Steps:\n"
    "1. Identify what protein/complex the query describes.\n"
    "2. For each candidate, identify what the PDB file actually contains.\n"
    "3. Compare the candidates on key criteria: protein identity, organism, state.\n"
    "4. Choose exactly one candidate. chosen_pdb_id must be one of the listed "
    "PDB IDs.\n\n"
    "--- Example ---\n"
    "Query: 'E. coli adenylate kinase in the closed conformation'\n"
    "[1] RCSB: title='Human adenylate kinase 1'\n"
    "[2] RCSB: title='Crystal structure of E. coli adenylate kinase (closed)'\n"
    "→ chosen_pdb_id: the PDB ID of candidate [2]"
)


def rerank_researcher_instruction(k: int) -> str:
    """Return the instruction appended before the single researcher call of the rerank variant."""
    return (
        f"Find up to {k} distinct candidate PDB entries that could match this query "
        "and download each one with download_structure. Do not stop after the first "
        "plausible entry."
    )


class RerankOutput(BaseModel):
    """Structured output of the reranker."""

    chosen_pdb_id: str = Field(description="One PDB ID from the candidate list")
    reason: str = Field(description="Concise one-sentence reason for the choice")


FAIL_ONLY_RETRY_INSTRUCTION = "The previous structure was rejected. Try again."


SINGLE_DOWNLOAD_DESCRIPTION = (
    "Download the PDB structure from RCSB. Only one structure can be downloaded "
    "per attempt: download only the single structure you propose for the query, "
    "because it is the one that will be used."
)


REFUSAL_TEMPLATE = (
    "Error: download refused. {kept} was already downloaded in this attempt, and only "
    "one structure can be downloaded per attempt. Do not download other structures. "
    "End your turn and report {kept}."
)
