"""Pipeline config: the unit that gets versioned, measured and promoted.

A spec is immutable. Each stage has its own hash so configs that share a
parser (or parser + chunker) reuse the same parsed docs and chunks.
"""

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omni_rag.settings import get_settings

# Model names are allow-listed: each distinct embedding model gets its own table
# in a registry shared by all workspaces, so free-form names are not accepted.
# Kept in step with the price/dimension table in embedders/openai.py by a test.
OPENAI_EMBEDDING_MODELS = ("text-embedding-3-small", "text-embedding-3-large")
# Kept in step with the price table in rerank/cohere.py by a test.
COHERE_RERANK_MODELS = ("rerank-v3.5", "rerank-english-v3.0", "rerank-multilingual-v3.0")
FAKE_MODEL_PATTERN = re.compile(r"^fake(-[a-z0-9]{1,24})?$")
PROMPT_IDS = ("cite-v1",)


class _Stage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParserSpec(_Stage):
    name: Literal["pypdf", "docling"] = "pypdf"


class ChunkerSpec(_Stage):
    name: Literal["fixed", "recursive", "structure"] = "recursive"
    size: int = Field(default=512, ge=32, le=8192, description="max tokens per chunk")
    overlap: int = Field(default=64, ge=0, description="tokens shared between neighbours")
    # Part of the hash: the two tokenizers put chunk boundaries in different places.
    tokenizer: Literal["cl100k_base", "approx"] = "cl100k_base"

    @model_validator(mode="after")
    def _overlap_at_most_half_of_size(self) -> "ChunkerSpec":
        # Overlap close to size multiplies the chunk count (and the embedding bill).
        if self.overlap * 2 > self.size:
            raise ValueError("overlap must be at most half of size")
        return self


class EmbedderSpec(_Stage):
    provider: Literal["openai", "sentence-transformers", "fake"] = "openai"
    model: str = "text-embedding-3-small"

    @model_validator(mode="after")
    def _model_is_allowed(self) -> "EmbedderSpec":
        if self.provider == "openai":
            allowed: tuple[str, ...] = OPENAI_EMBEDDING_MODELS
        elif self.provider == "sentence-transformers":
            allowed = tuple(get_settings().allowed_local_embedding_models)
        else:
            if not FAKE_MODEL_PATTERN.fullmatch(self.model):
                raise ValueError("fake embedder model must look like 'fake' or 'fake-<name>'")
            return self
        if self.model not in allowed:
            raise ValueError(
                f"embedding model {self.model!r} is not allowed for provider"
                f" {self.provider!r}; allowed: {sorted(allowed)}"
            )
        return self

    @property
    def registry_key(self) -> str:
        """Key of this model's row in `embedding_models` (and so of its table)."""
        return f"{self.provider}:{self.model}"


class VectorStoreSpec(_Stage):
    """Where vectors live. Part of the spec hash, not of the chunk hash: two
    configs that differ only here share parsed docs and chunks."""

    name: Literal["pgvector", "qdrant"] = "pgvector"


class RetrieverSpec(_Stage):
    mode: Literal["vector", "keyword", "hybrid"] = "vector"
    top_k: int = Field(default=5, ge=1, le=200, description="chunks returned by retrieval")
    alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="hybrid only: weight of the vector list in the fusion;"
        " 1.0 = vector only, 0.0 = keyword only",
    )
    candidate_pool: int = Field(
        default=50,
        ge=1,
        le=500,
        description="hybrid only: candidates fetched from each of the vector and keyword"
        " searches before fusion (never fewer than top_k)",
    )


class RerankerSpec(_Stage):
    provider: Literal["sentence-transformers", "cohere", "fake"]
    model: str
    top_n: int = Field(default=5, ge=1, le=100, description="chunks kept after reranking")

    @model_validator(mode="after")
    def _model_is_allowed(self) -> "RerankerSpec":
        if self.provider == "fake":
            if not FAKE_MODEL_PATTERN.fullmatch(self.model):
                raise ValueError("fake reranker model must look like 'fake' or 'fake-<name>'")
            return self
        if self.provider == "cohere":
            allowed: tuple[str, ...] = COHERE_RERANK_MODELS
        else:
            # Local model names are downloaded and loaded by the server, so not free-form.
            allowed = tuple(get_settings().allowed_reranker_models)
        if self.model not in allowed:
            raise ValueError(
                f"reranker model {self.model!r} is not allowed for provider"
                f" {self.provider!r}; allowed: {sorted(allowed)}"
            )
        return self


class QuerySpec(_Stage):
    """What happens to the question before retrieval. The generator model does it.

    `rewrite` turns the question into a standalone search query, used for both
    vector and keyword retrieval. `hyde` writes a short hypothetical answer and
    embeds that instead of the question (vector side only). The answer prompt
    always gets the original question.
    """

    mode: Literal["none", "rewrite", "hyde"] = "none"

    @model_validator(mode="before")
    @classmethod
    def _accept_the_week_one_shape(cls, data: Any) -> Any:
        # Configs stored before this field existed hold {"rewrite": bool}; they must
        # still load, or listing a workspace's configs would fail.
        if isinstance(data, dict) and "rewrite" in data and "mode" not in data:
            rest = {k: v for k, v in data.items() if k != "rewrite"}
            return {**rest, "mode": "rewrite" if data["rewrite"] is True else "none"}
        return data


class GeneratorSpec(_Stage):
    provider: Literal["openai", "anthropic", "fake"] = "openai"
    model: str = "gpt-4.1-mini"
    prompt_id: str = "cite-v1"
    max_tokens: int = Field(default=800, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _known_prompt_and_fake_model(self) -> "GeneratorSpec":
        if self.prompt_id not in PROMPT_IDS:
            raise ValueError(f"unknown prompt_id {self.prompt_id!r}; known: {list(PROMPT_IDS)}")
        if self.provider == "fake" and not FAKE_MODEL_PATTERN.fullmatch(self.model):
            raise ValueError("fake generator model must look like 'fake' or 'fake-<name>'")
        return self


class PipelineSpec(_Stage):
    parser: ParserSpec = ParserSpec()
    chunker: ChunkerSpec = ChunkerSpec()
    embedder: EmbedderSpec = EmbedderSpec()
    vector_store: VectorStoreSpec = VectorStoreSpec()
    retriever: RetrieverSpec = RetrieverSpec()
    reranker: RerankerSpec | None = None
    query: QuerySpec = QuerySpec()
    generator: GeneratorSpec = GeneratorSpec()

    @model_validator(mode="after")
    def _stages_fit_together(self) -> "PipelineSpec":
        if self.reranker is not None and self.reranker.top_n > self.retriever.top_k:
            raise ValueError(
                "reranker.top_n must be at most retriever.top_k: the reranker can only"
                " keep chunks that retrieval returned"
            )
        if self.query.mode == "hyde" and self.retriever.mode == "keyword":
            raise ValueError(
                "query mode 'hyde' needs vector retrieval: the hypothetical passage is only"
                " embedded, so with retriever mode 'keyword' it would be paid for and unused"
            )
        return self

    def canonical(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def spec_hash(self) -> str:
        return _hash(self.canonical())

    @property
    def parser_config_hash(self) -> str:
        return _hash({"parser": self.parser.model_dump(mode="json")})

    @property
    def chunk_config_hash(self) -> str:
        """Depends on the parser too: chunks of differently parsed text differ."""
        return _hash(
            {
                "parser": self.parser.model_dump(mode="json"),
                "chunker": self.chunker.model_dump(mode="json"),
            }
        )


def _hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
