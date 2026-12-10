"""Chat-model factories bound to the run metrics."""
from __future__ import annotations

import functools
import json
import os
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI

from .metrics import METRICS, MetricsCallback, ToolMetricsCallback

def llm_provider(model: str) -> str:
    """Infer the provider of a model name."""
    if model.startswith("claude-"):
        return "anthropic"
    if "/" in model:
        return "openai_compatible"
    return "openai"


GPT4O_MINI_CONTEXT_TOKENS = 128_000


_TOKENS_PER_MESSAGE = 3


class ContextLimitExceeded(Exception):
    """A capped researcher request exceeded its token budget."""


@functools.lru_cache(maxsize=1)
def _gpt4o_mini_encoding() -> Any:
    import tiktoken

    return tiktoken.encoding_for_model("gpt-4o-mini")


def _block_text(block: Any) -> str:
    """Text an OpenAI request would carry for one Anthropic content block."""
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return str(block)
    kind = block.get("type")
    if kind == "text":
        return block.get("text", "")
    if kind == "tool_use":
        return block.get("name", "") + json.dumps(block.get("input", {}), ensure_ascii=False)
    if kind == "tool_result":
        content = block.get("content", "")
        if isinstance(content, list):
            return "".join(_block_text(b) for b in content)
        return str(content)
    return json.dumps({k: v for k, v in block.items() if k != "cache_control"}, ensure_ascii=False)


def count_prompt_tokens(payload: Dict[str, Any]) -> int:
    """Count an Anthropic request payload with gpt-4o-mini's tokenizer."""
    enc = _gpt4o_mini_encoding()
    texts: List[str] = []
    n_messages = 0
    system = payload.get("system")
    if system:
        n_messages += 1
        texts.append(system if isinstance(system, str) else "".join(_block_text(b) for b in system))
    for msg in payload.get("messages", []):
        n_messages += 1
        content = msg.get("content", "")
        texts.append(content if isinstance(content, str) else "".join(_block_text(b) for b in content))
    if payload.get("tools"):
        texts.append(json.dumps(payload["tools"], ensure_ascii=False))
    return sum(len(enc.encode(t)) for t in texts) + _TOKENS_PER_MESSAGE * (n_messages + 1)


@functools.lru_cache(maxsize=1)
def _capped_chat_anthropic_cls() -> type:
    """Return a ``ChatAnthropic`` subclass with prompt caching and a prompt-token cap."""
    from langchain_anthropic import ChatAnthropic

    class CappedChatAnthropic(ChatAnthropic):
        """``ChatAnthropic`` that can mark the request for caching and cap its size."""

        prompt_cache: bool = False
        context_limit: Optional[int] = None

        def _get_request_payload(self, input_: Any, *, stop: Optional[List[str]] = None,
                                 **kwargs: Any) -> Dict[str, Any]:
            if self.prompt_cache and "cache_control" not in kwargs:
                kwargs["cache_control"] = {"type": "ephemeral"}
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            if self.context_limit is not None:
                n = count_prompt_tokens(payload)
                if n > self.context_limit:
                    raise ContextLimitExceeded(
                        "Error code: 400 - {'error': {'message': \"This model's maximum context "
                        f"length is {self.context_limit} tokens. However, your messages resulted "
                        f"in {n} tokens (gpt-4o-mini tokenizer; researcher cap).\", "
                        "'type': 'invalid_request_error', 'param': 'messages', "
                        "'code': 'context_length_exceeded'}}"
                    )
            return payload

    return CappedChatAnthropic


def get_llm(model: str, temperature: Optional[float] = 0, *,
                     prompt_cache: bool = False, context_limit: Optional[int] = None) -> Any:
    """Create a chat model whose calls are recorded in the run metrics."""
    callbacks = [MetricsCallback(collector=METRICS)]
    kwargs: Dict[str, Any] = {} if temperature is None else {"temperature": temperature}
    provider = llm_provider(model)
    if (prompt_cache or context_limit is not None) and provider != "anthropic":
        raise ValueError(f"{model}: prompt_cache / context_limit are Anthropic-only")
    if provider == "anthropic":
        if prompt_cache or context_limit is not None:
            cls = _capped_chat_anthropic_cls()
            return cls(model=model, callbacks=callbacks, prompt_cache=prompt_cache,
                       context_limit=context_limit, **kwargs)
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, callbacks=callbacks, **kwargs)
    if provider == "openai_compatible":
        return ChatOpenAI(
            model=model,
            base_url=os.environ["LLAMA_BASE_URL"],
            api_key=os.environ["LLAMA_API_KEY"],
            tiktoken_model_name="gpt-4o-mini",
            callbacks=callbacks,
            **kwargs,
        )
    return ChatOpenAI(model=model, callbacks=callbacks, **kwargs)


def get_sim_llm(model_name: str):
    return ChatOpenAI(model=model_name, callbacks=[ToolMetricsCallback()])
