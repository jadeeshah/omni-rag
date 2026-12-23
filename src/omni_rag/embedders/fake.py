"""Deterministic embedder for tests and offline demos. No network, no cost."""

import hashlib
import math
import re

from omni_rag.types import EmbedResult

_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Hashed bag-of-words: texts that share words are close under cosine."""

    dimension = 64

    def __init__(self, model: str = "fake-64") -> None:
        self.model = model

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for word in _WORD.findall(text.lower()):
            bucket = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % self.dimension
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:  # no words: a fixed unit vector keeps cosine distance defined
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed(self, texts: list[str]) -> EmbedResult:
        tokens = sum(len(_WORD.findall(t.lower())) for t in texts)
        return EmbedResult(vectors=[self._vector(t) for t in texts], tokens=tokens, cost_usd=0.0)
