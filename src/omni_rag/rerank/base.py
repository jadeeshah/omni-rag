"""Reranker contract: score candidate chunks against the question."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RerankResult:
    scores: list[float]  # one per document, in the order given; higher is more relevant
    units: int  # what the provider bills by (search units); 0 for local models
    cost_usd: float


class Reranker(Protocol):
    model: str

    async def rerank(self, query: str, documents: list[str]) -> RerankResult: ...
