"""Systems and variants reported in the paper, with their experiment groups and repetitions."""
import os
from typing import Dict, List

from .llm import GPT4O_MINI_CONTEXT_TOKENS
from .team import SimGuardConfig as C

SONNET = "claude-sonnet-4-6"
MINI = "gpt-4o-mini"
LLAMA = os.environ.get("LLAMA_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo")

PROMPT_ONLY_INSTRUCTION = (
    "Before downloading, search with specific keywords and check that the structure "
    "matches the query's protein identity, organism and state."
)
_SONNET_RESEARCHER = dict(researcher_model=SONNET, researcher_context_limit=GPT4O_MINI_CONTEXT_TOKENS,
                          researcher_prompt_cache=True)

MAIN: List[C] = [
    C(variant_id="baseline", graph="baseline", simulator="real",
      description="Baseline: researcher and simulator, no verifier"),
    C(variant_id="simguard", graph="gate", simulator="real",
      judge="verifier", judge_model=SONNET, feedback_level="reason",
      description="SimGuard with the Claude Sonnet 4.6 verifier"),
    C(variant_id="simguard_gpt4omini", graph="gate", simulator="real",
      judge="verifier", judge_model=MINI, feedback_level="reason",
      description="SimGuard with the gpt-4o-mini verifier"),
]

LLAMA_VERIFIER: List[C] = [
    C(variant_id="simguard_llama", graph="gate", simulator="stub",
      judge="verifier", judge_model=LLAMA, feedback_level="reason",
      description="SimGuard with the Llama-3.3-70B verifier"),
]

VARIANTS_1_TO_10: List[C] = [
    C(variant_id="variant_01", graph="gate", simulator="stub", judge="null_k", feedback_level="blacklist",
      description="Blind retry with the list of tried IDs: FAIL until the scheduled K-th attempt"),
    C(variant_id="variant_02", graph="baseline", simulator="stub", researcher_instruction=PROMPT_ONLY_INSTRUCTION,
      description="Baseline plus a one-sentence checking instruction"),
    C(variant_id="variant_03", graph="gate", simulator="stub", judge="self", judge_model=MINI,
      feedback_level="reason", description="Self-check retry: the researcher model judges its own attempt"),
    C(variant_id="variant_04", graph="gate", simulator="stub", judge="verifier", judge_model=SONNET,
      feedback_level="fail_only", description="Verdict only"),
    C(variant_id="variant_05", graph="gate", simulator="stub", judge="verifier", judge_model=SONNET,
      feedback_level="blacklist", description="Verdict plus rejected IDs"),
    C(variant_id="variant_06", graph="gate", simulator="stub", judge="verifier", judge_model=SONNET,
      feedback_level="full", description="Verdict, rejected IDs, failure reason and search suggestion"),
    C(variant_id="variant_07", graph="baseline", simulator="stub", **_SONNET_RESEARCHER,
      description="Stronger researcher, single pass"),
    C(variant_id="variant_08", graph="gate", simulator="stub", judge="rule", feedback_level="reason",
      description="Rule-based verifier"),
    C(variant_id="variant_09", graph="rerank", simulator="stub", judge_model=SONNET, rerank_k=5,
      single_download=False, description="Top-k retrieval plus reranker, single commit"),
    C(variant_id="variant_10", graph="gate", simulator="stub", **_SONNET_RESEARCHER,
      judge="verifier", judge_model=SONNET, feedback_level="reason",
      description="SimGuard on the stronger researcher"),
]

BASELINE_MULTI_DOWNLOAD: List[C] = [
    C(variant_id="baseline_multi_download", graph="baseline", simulator="stub", single_download=False,
      description="Baseline without the single-download rule"),
]

VARIANTS: Dict[str, C] = {v.variant_id: v for v in MAIN + LLAMA_VERIFIER + VARIANTS_1_TO_10 + BASELINE_MULTI_DOWNLOAD}

EXPERIMENTS: Dict[str, List[str]] = {
    "main_end_to_end": [v.variant_id for v in MAIN],
    "llama_verifier": [v.variant_id for v in LLAMA_VERIFIER],
    "variants": [v.variant_id for v in VARIANTS_1_TO_10],
    "baseline_multi_download": [v.variant_id for v in BASELINE_MULTI_DOWNLOAD],
}

REPS: Dict[str, int] = {
    **{v.variant_id: 10 for v in MAIN + LLAMA_VERIFIER},
    **{v.variant_id: 5 for v in VARIANTS_1_TO_10 + BASELINE_MULTI_DOWNLOAD},
}


def with_simulator(variant: C, simulator: str) -> C:
    """Return a copy of ``variant`` with the simulator set to ``real`` or ``stub``."""
    return variant.model_copy(update={"simulator": simulator})


for _v in VARIANTS.values():
    _v.validate_consistency()
