"""Retrieval: ask the vector store for the nearest chunks, then read the chunks
themselves from Postgres, which stays the system of record."""

import json
import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import asyncpg

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.types import VectorStore

__all__ = ["RetrievedChunk", "retrieve"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    filename: str
    text: str
    score: float  # cosine similarity, higher is better
    ordinal: int
    page_start: int | None
    page_end: int | None
    heading_path: tuple[str, ...]


async def retrieve(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    spec: PipelineSpec,
    store: VectorStore,
    query_vector: list[float],
) -> list[RetrievedChunk]:
    """Top-k chunks for one config, best first."""
    mode = spec.retriever.mode
    if mode != "vector":
        raise NotImplementedError(f"retriever mode {mode!r} arrives in week 3; use 'vector'")

    hits = await store.search(
        workspace_id,
        spec.embedder.registry_key,
        query_vector,
        chunk_config_hash=spec.chunk_config_hash,
        top_k=spec.retriever.top_k,
    )
    if not hits:
        return []
    # Second line of defence: the read runs under row-level security and repeats
    # the config filter, so an id the store should not have returned (another
    # workspace's, another config's, or a chunk deleted since) resolves to nothing.
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch(
            "select c.id, c.document_id, d.filename, c.text, c.ordinal, c.metadata_json"
            " from chunks c join documents d on d.id = c.document_id"
            " where c.id = any($1::uuid[]) and c.chunk_config_hash = $2",
            [chunk_id for chunk_id, _ in hits],
            spec.chunk_config_hash,
        )
    by_id = {r["id"]: r for r in rows}
    dropped = [chunk_id for chunk_id, _ in hits if chunk_id not in by_id]
    if dropped:
        logger.warning(
            "vector store %s returned %d chunk id(s) not readable in workspace %s; dropped: %s",
            store.name,
            len(dropped),
            workspace_id,
            ", ".join(str(d) for d in dropped[:5]),
        )
    return [_to_chunk(by_id[chunk_id], score) for chunk_id, score in hits if chunk_id in by_id]


def _to_chunk(row: Any, score: float) -> RetrievedChunk:
    meta = row["metadata_json"]
    if isinstance(meta, str):
        meta = json.loads(meta)
    return RetrievedChunk(
        chunk_id=row["id"],
        document_id=row["document_id"],
        filename=row["filename"],
        text=row["text"],
        score=score,
        ordinal=row["ordinal"],
        page_start=meta.get("page_start"),
        page_end=meta.get("page_end"),
        heading_path=tuple(meta.get("heading_path") or ()),
    )
