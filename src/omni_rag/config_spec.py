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
    top_k: int = Field(default=5, ge=1, le=200)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)


class RerankerSpec(_Stage):
    name: str
    top_n: int = Field(default=5, ge=1, le=100)


class QuerySpec(_Stage):
    rewrite: bool = False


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
