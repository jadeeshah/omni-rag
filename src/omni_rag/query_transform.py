"""Query transforms: what happens to the question before retrieval.

`rewrite` produces a standalone search query; `hyde` produces a hypothetical
answer passage whose embedding is used in place of the question's. A transform
is an optimisation, so when it fails or returns nothing the pipeline carries on
with the original question and says so on the trace.
"""

import logging
from dataclasses import dataclass

from omni_rag.generation.prompts import (
    build_question_prompt,
    get_transform_system_prompt,
    new_nonce,
)
from omni_rag.types import LLM, LLMResult

logger = logging.getLogger(__name__)

# Output caps: (max output tokens, max characters kept).
_LIMITS: dict[str, tuple[int, int]] = {"rewrite": (96, 600), "hyde": (256, 2000)}


@dataclass(frozen=True)
class TransformedQuery:
    mode: str
    keyword_text: str  # what keyword retrieval searches for
    embed_text: str  # what gets embedded for vector retrieval
    output: str | None  # the model's text, None when no transform ran or it fell back
    result: LLMResult | None  # set whenever the model answered, so its cost is recorded
    fallback_reason: str | None = None


async def transform_query(llm: LLM, question: str, mode: str) -> TransformedQuery:
    if mode == "none":
        return TransformedQuery(mode, question, question, None, None)
    max_tokens, max_chars = _LIMITS[mode]
    nonce = new_nonce()  # delimits the question so it cannot pose as instructions
    try:
        result = await llm.complete(
            get_transform_system_prompt(mode, nonce),
            build_question_prompt(question, nonce),
            max_tokens=max_tokens,
            temperature=0.0,
        )
    except Exception as exc:
        logger.warning("query transform %r failed, using the original question: %r", mode, exc)
        return TransformedQuery(
            mode, question, question, None, None, fallback_reason=type(exc).__name__
        )
    text = " ".join(result.text.split())[:max_chars].strip()
    if not text:
        return TransformedQuery(mode, question, question, None, result, fallback_reason="empty")
    if mode == "rewrite":
        return TransformedQuery(mode, text, text, text, result)
    # HyDE: only the embedding changes. Keyword search still gets the question's own
    # words; a made-up passage would add terms the user never asked for.
    return TransformedQuery(mode, question, text, text, result)
