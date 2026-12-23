"""Chat model clients: OpenAI-compatible, Anthropic, and a deterministic fake."""

import logging
import re
from typing import Any

import httpx

from omni_rag.embedders._http import ProviderError, post_json
from omni_rag.generation.prompts import NOT_IN_DOCUMENTS
from omni_rag.types import LLMResult

log = logging.getLogger(__name__)

# model -> (USD per million input tokens, USD per million output tokens).
# Check current pricing before relying on cost; unknown models are costed at 0 with a warning.
OPENAI_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}
ANTHROPIC_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-4-5": (5.00, 25.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def _cost(prices: dict[str, tuple[float, float]], model: str, in_tok: int, out_tok: int) -> float:
    price = prices.get(model)
    if price is None:
        log.warning("no price known for model %r; recording cost as 0", model)
        return 0.0
    return (in_tok * price[0] + out_tok * price[1]) / 1_000_000


class _HttpLLM:
    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str,
        client: httpx.AsyncClient | None = None,
        base_delay: float = 0.5,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._base_delay = base_delay

    async def _post(
        self, path: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        url = self._base_url + path
        if self._client is not None:
            return await post_json(
                self._client, url, headers=headers, payload=payload, base_delay=self._base_delay
            )
        async with httpx.AsyncClient(timeout=120.0) as client:
            return await post_json(
                client, url, headers=headers, payload=payload, base_delay=self._base_delay
            )


class OpenAIChat(_HttpLLM):
    """Works with any OpenAI-compatible /chat/completions endpoint (set OPENAI_BASE_URL)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        client: httpx.AsyncClient | None = None,
        base_delay: float = 0.5,
    ) -> None:
        super().__init__(
            model, api_key=api_key, base_url=base_url, client=client, base_delay=base_delay
        )

    async def complete(
        self, system: str, user: str, *, max_tokens: int, temperature: float
    ) -> LLMResult:
        data = await self._post(
            "/chat/completions",
            {"Authorization": f"Bearer {self._api_key}"},
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected chat response shape: {str(data)[:300]}") from exc
        return LLMResult(
            text=str(text).strip(),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_cost(OPENAI_PRICES, self.model, in_tok, out_tok),
        )


class AnthropicChat(_HttpLLM):
    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        client: httpx.AsyncClient | None = None,
        base_delay: float = 0.5,
    ) -> None:
        super().__init__(
            model, api_key=api_key, base_url=base_url, client=client, base_delay=base_delay
        )

    async def complete(
        self, system: str, user: str, *, max_tokens: int, temperature: float
    ) -> LLMResult:
        data = await self._post(
            "/messages",
            {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
            {
                "model": self.model,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": max_tokens,
                "temperature": min(temperature, 1.0),
            },
        )
        try:
            blocks = data["content"]
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens", 0))
            out_tok = int(usage.get("output_tokens", 0))
        except (KeyError, AttributeError, TypeError) as exc:
            raise ProviderError(f"unexpected messages response shape: {str(data)[:300]}") from exc
        return LLMResult(
            text=text.strip(),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=_cost(ANTHROPIC_PRICES, self.model, in_tok, out_tok),
        )


_FIRST_SOURCE = re.compile(r'<source-(\w+) n="1"[^>\n]*>\n(.*?)\n</source-\1>', re.S)
_QUESTION = re.compile(r"<question-(\w+)>\n(.*?)\n</question-\1>", re.S)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# Words the fake "rewrite" drops, so its output visibly differs from the question.
_FILLER = frozenset(
    "a an and are can could do does for how i in is it me of on please tell the to was what"
    " when where which who why will would you".split()
)


class FakeLLM:
    """Deterministic stand-in for tests and offline demos.

    Answering: quotes the first sentence of source [1] and cites it.
    Query rewrite: the question's words minus filler, lower-cased.
    HyDE: a one-sentence "passage" built from the question's words.
    """

    def __init__(self, model: str = "fake-llm") -> None:
        self.model = model

    async def complete(
        self, system: str, user: str, *, max_tokens: int, temperature: float
    ) -> LLMResult:
        if system.startswith("TASK: rewrite-query"):
            text = " ".join(self._content_words(user))
        elif system.startswith("TASK: hypothetical-passage"):
            words = self._content_words(user)
            text = f"This passage is about {' '.join(words)}." if words else ""
        else:
            match = _FIRST_SOURCE.search(user)
            if match is None:
                text = NOT_IN_DOCUMENTS
            else:
                sentence = _SENTENCE_END.split(" ".join(match.group(2).split()), maxsplit=1)[0]
                text = f"{sentence} [1]"
        return LLMResult(
            text=text,
            input_tokens=len((system + " " + user).split()),
            output_tokens=len(text.split()),
            cost_usd=0.0,
        )

    @staticmethod
    def _content_words(user: str) -> list[str]:
        match = _QUESTION.search(user)
        question = match.group(2) if match else ""
        words = [w.rstrip(".-").lower() for w in _WORD.findall(question)]
        return [w for w in words if w and w not in _FILLER]
