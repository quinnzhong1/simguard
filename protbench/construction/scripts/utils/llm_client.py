"""OpenAI chat helpers and the model used by each construction step."""
from __future__ import annotations

import json
import time
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

_client: OpenAI | None = None

MODEL_SEED = "gpt-4o"
MODEL_SPEC = "gpt-4o"
MODEL_QUERY = "gpt-4o"
MODEL_GENERATOR = "gpt-4o-mini"
MODEL_JUDGE = "gpt-4o"

_RETRY_DELAY = 2.0


def _get_client() -> OpenAI:
    """Return a shared OpenAI client."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def chat(model: str, system: str, user: str, temperature: float = 0.0, retries: int = 3) -> str:
    """Send one chat completion and return its text."""
    client = _get_client()
    for attempt in range(retries):
        try:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
            return resp.choices[0].message.content.strip()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(_RETRY_DELAY * (attempt + 1))
    return ""


def chat_json(model: str, system: str, user: str, temperature: float = 0.0, retries: int = 3) -> Any:
    """Send one chat completion and parse the reply as JSON."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            raw = chat(model, system, user, temperature, retries=1)
            clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(clean)
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(_RETRY_DELAY * (attempt + 1))
    raise ValueError(f"chat_json failed after {retries} attempts: {last_exc}")
