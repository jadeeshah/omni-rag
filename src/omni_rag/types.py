"""Contracts shared by every pipeline stage. Stage packages implement these."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID


@dataclass(frozen=True)
class PageSpan:
    """Where one page sits inside ParsedDoc.text (end exclusive). Pages are 1-based."""

    page: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class Heading:
    level: int  # 1 = top level
    title: str
    char_start: int  # offset of the heading line in ParsedDoc.text


@dataclass(frozen=True)
class ParsedDoc:
    text: str
    pages: list[PageSpan] = field(default_factory=list)
    headings: list[Heading] = field(default_factory=list)

    def layout_json(self) -> dict[str, Any]:
        return {
            "pages": [[p.page, p.char_start, p.char_end] for p in self.pages],
            "headings": [[h.level, h.title, h.char_start] for h in self.headings],
        }

    @classmethod
    def from_db(cls, text: str, layout: dict[str, Any]) -> "ParsedDoc":
        return cls(
            text=text,
            pages=[PageSpan(*p) for p in layout.get("pages", [])],
            headings=[Heading(*h) for h in layout.get("headings", [])],
        )


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    text: str
    char_start: int
    char_end: int
    token_count: int
    page_start: int | None = None
    page_end: int | None = None
    heading_path: tuple[str, ...] = ()

    def metadata_json(self) -> dict[str, Any]:
        return {
            "char_start": self.char_start,
            "char_end": self.char_end,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "heading_path": list(self.heading_path),
        }


class Parser(Protocol):
    def parse(self, data: bytes, mime_type: str) -> ParsedDoc: ...


class Chunker(Protocol):
    def chunk(self, doc: ParsedDoc) -> list[Chunk]: ...


@dataclass(frozen=True)
class EmbedResult:
    vectors: list[list[float]]
    tokens: int
    cost_usd: float


class Embedder(Protocol):
    model: str
    dimension: int

    async def embed(self, texts: list[str]) -> EmbedResult: ...


@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class LLM(Protocol):
    model: str

    async def complete(
        self, system: str, user: str, *, max_tokens: int, temperature: float
    ) -> LLMResult: ...


@dataclass(frozen=True)
class VectorItem:
    chunk_id: UUID
    vector: list[float]
    document_id: UUID
    chunk_config_hash: str


class VectorStore(Protocol):
    """Holds vectors and the minimum metadata needed to filter them.

    Postgres stays the system of record for chunk text and metadata. Every
    method takes the workspace, and an implementation scopes to it in one place:
    there is deliberately no way to read or write without one. `model_key` is
    `EmbedderSpec.registry_key`; vectors of different models never mix.
    """

    name: str

    async def ensure_collection(self, workspace_id: UUID, model_key: str, dimension: int) -> None:
        """Create the place for this model's vectors if needed. Raises ValueError
        when it exists with another dimension."""
        ...

    async def missing(
        self, workspace_id: UUID, model_key: str, chunk_ids: Sequence[UUID]
    ) -> list[UUID]:
        """The subset of `chunk_ids` with no vector yet, in the given order."""
        ...

    async def upsert(self, workspace_id: UUID, model_key: str, items: Sequence[VectorItem]) -> None:
        """Idempotent. `ensure_collection` must have been called for the model."""
        ...

    async def search(
        self,
        workspace_id: UUID,
        model_key: str,
        query_vector: list[float],
        *,
        chunk_config_hash: str,
        top_k: int,
    ) -> list[tuple[UUID, float]]:
        """(chunk id, cosine similarity), best first, ties broken by chunk id.
        Empty when nothing was ever stored for the model."""
        ...

    async def count_by_document(
        self,
        workspace_id: UUID,
        model_key: str,
        chunk_config_hash: str,
        document_ids: Sequence[UUID],
    ) -> dict[UUID, int]:
        """Vectors held per document; documents with none are absent."""
        ...

    async def delete_documents(self, workspace_id: UUID, document_ids: Sequence[UUID]) -> None:
        """Remove these documents' vectors for every model."""
        ...


class Storage(Protocol):
    async def put(self, key: str, data: bytes, content_type: str) -> str:
        """Store bytes; return a source_uri that `get` accepts."""
        ...

    async def get(self, source_uri: str) -> bytes: ...

    async def delete(self, source_uri: str) -> None: ...


class UnsupportedMimeType(ValueError):
    pass
