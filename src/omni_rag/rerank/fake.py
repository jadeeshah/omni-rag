"""Deterministic reranker for tests and offline demos. No network, no cost."""

import re

from omni_rag.rerank.base import RerankResult

_WORD = re.compile(r"[a-z0-9]+")


class FakeReranker:
    """Scores a document by the share of the query's distinct words it contains."""

    def __init__(self, model: str = "fake") -> None:
        self.model = model

    async def rerank(self, query: str, documents: list[str]) -> RerankResult:
        wanted = set(_WORD.findall(query.lower()))
        scores = [
            len(wanted & set(_WORD.findall(doc.lower()))) / len(wanted) if wanted else 0.0
            for doc in documents
        ]
        return RerankResult(scores=scores, units=0, cost_usd=0.0)
