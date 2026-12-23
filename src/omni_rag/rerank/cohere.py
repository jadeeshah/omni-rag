"""Cohere Rerank over plain HTTP, with the shared retry policy."""

import httpx

from omni_rag.embedders._http import ProviderError, post_json
from omni_rag.rerank.base import RerankResult

# model -> USD per search unit (one query with up to 100 documents).
# Check current pricing before relying on cost.
MODELS: dict[str, float] = {
    "rerank-v3.5": 0.002,
    "rerank-english-v3.0": 0.002,
    "rerank-multilingual-v3.0": 0.002,
}


class CohereReranker:
    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.cohere.com",
        client: httpx.AsyncClient | None = None,
        base_delay: float = 0.5,
    ) -> None:
        if model not in MODELS:
            raise ValueError(f"unknown Cohere rerank model {model!r}; supported: {sorted(MODELS)}")
        self.model = model
        self._usd_per_unit = MODELS[model]
        self._url = base_url.rstrip("/") + "/v2/rerank"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client
        self._base_delay = base_delay

    async def rerank(self, query: str, documents: list[str]) -> RerankResult:
        if not documents:
            return RerankResult(scores=[], units=0, cost_usd=0.0)
        if self._client is not None:
            return await self._rerank(self._client, query, documents)
        async with httpx.AsyncClient(timeout=60.0) as client:
            return await self._rerank(client, query, documents)

    async def _rerank(
        self, client: httpx.AsyncClient, query: str, documents: list[str]
    ) -> RerankResult:
        data = await post_json(
            client,
            self._url,
            headers=self._headers,
            # top_n = all: the pipeline does the truncation, so every score comes back.
            payload={
                "model": self.model,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
            },
            base_delay=self._base_delay,
        )
        scores: list[float | None] = [None] * len(documents)
        try:
            for item in data["results"]:
                scores[int(item["index"])] = float(item["relevance_score"])
            billed = ((data.get("meta") or {}).get("billed_units") or {}).get("search_units")
            units = int(billed) if billed is not None else 1
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(f"unexpected rerank response shape: {str(data)[:300]}") from exc
        if any(s is None for s in scores):
            raise ProviderError(
                f"asked to rerank {len(documents)} documents, got"
                f" {sum(s is not None for s in scores)} scores"
            )
        return RerankResult(
            scores=[s for s in scores if s is not None],
            units=units,
            cost_usd=units * self._usd_per_unit,
        )
