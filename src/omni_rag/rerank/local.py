"""Open-source cross-encoders via sentence-transformers (optional extra)."""

import asyncio
from functools import lru_cache
from typing import Any

from omni_rag.rerank.base import RerankResult


@lru_cache(maxsize=4)
def _load(model: str) -> Any:
    """One loaded model per name per process."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed; install the 'local-embeddings' extra "
            "(uv sync --extra local-embeddings) to use this reranker"
        ) from exc
    return CrossEncoder(model)


class CrossEncoderReranker:
    def __init__(self, model: str) -> None:
        self.model = model
        self._encoder = _load(model)

    async def rerank(self, query: str, documents: list[str]) -> RerankResult:
        if not documents:
            return RerankResult(scores=[], units=0, cost_usd=0.0)
        pairs = [(query, doc) for doc in documents]
        raw = await asyncio.to_thread(self._encoder.predict, pairs)
        return RerankResult(scores=[float(x) for x in raw], units=0, cost_usd=0.0)
