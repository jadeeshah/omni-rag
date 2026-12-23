"""Open-source embedding models via sentence-transformers (optional extra)."""

import asyncio
from typing import Any

from omni_rag.types import EmbedResult


class SentenceTransformerEmbedder:
    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed; install the 'local-embeddings' extra "
                "(uv sync --extra local-embeddings) to use this embedder"
            ) from exc
        self.model = model
        self._st: Any = SentenceTransformer(model)  # loaded once per embedder
        self.dimension = int(self._st.get_sentence_embedding_dimension())

    async def embed(self, texts: list[str]) -> EmbedResult:
        if not texts:
            return EmbedResult(vectors=[], tokens=0, cost_usd=0.0)
        arr = await asyncio.to_thread(self._st.encode, texts, normalize_embeddings=True)
        vectors = [[float(x) for x in row] for row in arr]
        return EmbedResult(vectors=vectors, tokens=0, cost_usd=0.0)
