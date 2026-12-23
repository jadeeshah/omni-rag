"""OpenAI embeddings over plain HTTP: batching, retries, cost from reported usage."""

import httpx

from omni_rag.embedders._http import ProviderError, post_json
from omni_rag.types import EmbedResult

BATCH_SIZE = 100

# model -> (dimension, USD per million tokens). Check current pricing before relying on cost.
MODELS: dict[str, tuple[int, float]] = {
    "text-embedding-3-small": (1536, 0.02),
    "text-embedding-3-large": (3072, 0.13),
}


class OpenAIEmbedder:
    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        client: httpx.AsyncClient | None = None,
        base_delay: float = 0.5,
    ) -> None:
        if model not in MODELS:
            raise ValueError(
                f"unknown OpenAI embedding model {model!r}; supported: {sorted(MODELS)}"
            )
        self.model = model
        self.dimension, self._usd_per_mtok = MODELS[model]
        self._url = base_url.rstrip("/") + "/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client
        self._base_delay = base_delay

    async def embed(self, texts: list[str]) -> EmbedResult:
        if not texts:
            return EmbedResult(vectors=[], tokens=0, cost_usd=0.0)
        if self._client is not None:
            return await self._embed(self._client, texts)
        async with httpx.AsyncClient(timeout=60.0) as client:
            return await self._embed(client, texts)

    async def _embed(self, client: httpx.AsyncClient, texts: list[str]) -> EmbedResult:
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            data = await post_json(
                client,
                self._url,
                headers=self._headers,
                payload={"model": self.model, "input": batch},
                base_delay=self._base_delay,
            )
            rows = sorted(data["data"], key=lambda r: r["index"])
            if len(rows) != len(batch):
                raise ProviderError(f"asked for {len(batch)} embeddings, got {len(rows)}")
            vectors.extend(r["embedding"] for r in rows)
            tokens += int(data.get("usage", {}).get("total_tokens", 0))
        return EmbedResult(
            vectors=vectors, tokens=tokens, cost_usd=tokens * self._usd_per_mtok / 1_000_000
        )
