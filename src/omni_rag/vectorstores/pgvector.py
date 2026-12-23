"""pgvector: one embeddings table per model inside the application database.

Tenant isolation is the database's job here: every statement runs inside
`workspace_tx`, and row-level security on the embeddings tables does the rest.
"""

import re
from collections.abc import Sequence
from uuid import UUID

import asyncpg

from omni_rag.db import workspace_tx
from omni_rag.types import VectorItem

_TABLE_NAME = re.compile(r"^embeddings_[a-z0-9_]+$")


class PgVectorStore:
    name = "pgvector"

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def _table(self, conn: asyncpg.Connection, model_key: str) -> str | None:
        """This model's table, or None if nothing was ever stored for it. The name
        comes from the `embedding_models` registry, never from a request; the
        pattern check guards the interpolation anyway."""
        table: str | None = await conn.fetchval(
            "select table_name from embedding_models where model_key = $1", model_key
        )
        if table is not None and not _TABLE_NAME.fullmatch(table):
            raise ValueError(f"invalid embeddings table name {table!r}")
        return table

    async def ensure_collection(self, workspace_id: UUID, model_key: str, dimension: int) -> None:
        async with workspace_tx(self._pool, workspace_id) as conn:
            # Serialise first-time table creation across concurrent workers.
            await conn.execute("select pg_advisory_xact_lock(hashtext('ensure_embedding_table'))")
            try:
                await conn.fetchval("select ensure_embedding_table($1, $2)", model_key, dimension)
            except asyncpg.RaiseError as exc:
                raise ValueError(str(exc)) from exc

    async def missing(
        self, workspace_id: UUID, model_key: str, chunk_ids: Sequence[UUID]
    ) -> list[UUID]:
        if not chunk_ids:
            return []
        async with workspace_tx(self._pool, workspace_id) as conn:
            table = await self._table(conn, model_key)
            if table is None:
                return list(chunk_ids)
            rows = await conn.fetch(
                f"select chunk_id from {table} where chunk_id = any($1::uuid[])", list(chunk_ids)
            )
        present = {r["chunk_id"] for r in rows}
        return [c for c in chunk_ids if c not in present]

    async def upsert(self, workspace_id: UUID, model_key: str, items: Sequence[VectorItem]) -> None:
        if not items:
            return
        async with workspace_tx(self._pool, workspace_id) as conn:
            table = await self._table(conn, model_key)
            if table is None:
                raise LookupError(f"no collection for {model_key!r}; call ensure_collection first")
            # document_id and chunk_config_hash live on the chunk row (foreign key),
            # so only the vector is stored here.
            await conn.executemany(
                f"insert into {table} (chunk_id, workspace_id, embedding) values ($1, $2, $3)"
                f" on conflict (chunk_id) do nothing",
                [(i.chunk_id, workspace_id, i.vector) for i in items],
            )

    async def search(
        self,
        workspace_id: UUID,
        model_key: str,
        query_vector: list[float],
        *,
        chunk_config_hash: str,
        top_k: int,
    ) -> list[tuple[UUID, float]]:
        async with workspace_tx(self._pool, workspace_id) as conn:
            table = await self._table(conn, model_key)
            if table is None:
                return []
            # The config-hash filter is applied after the HNSW scan, so widen the scan
            # and, where pgvector supports it (0.8+), keep scanning until top_k rows
            # survive the filter.
            await conn.execute(f"set local hnsw.ef_search = {max(40, min(top_k * 4, 1000))}")
            version = await conn.fetchval(
                "select extversion from pg_extension where extname = 'vector'"
            )
            if _version_tuple(version) >= (0, 8):
                await conn.execute("set local hnsw.iterative_scan = strict_order")
            rows = await conn.fetch(
                f"select c.id, 1 - (e.embedding <=> $1) as score"
                f" from {table} e join chunks c on c.id = e.chunk_id"
                f" where c.chunk_config_hash = $2"
                f" order by e.embedding <=> $1, c.id limit $3",
                query_vector,
                chunk_config_hash,
                top_k,
            )
        return [(r["id"], float(r["score"])) for r in rows]

    async def count_by_document(
        self,
        workspace_id: UUID,
        model_key: str,
        chunk_config_hash: str,
        document_ids: Sequence[UUID],
    ) -> dict[UUID, int]:
        if not document_ids:
            return {}
        async with workspace_tx(self._pool, workspace_id) as conn:
            table = await self._table(conn, model_key)
            if table is None:
                return {}
            rows = await conn.fetch(
                f"select c.document_id, count(*) as n from {table} e"
                f" join chunks c on c.id = e.chunk_id"
                f" where c.chunk_config_hash = $1 and c.document_id = any($2::uuid[])"
                f" group by c.document_id",
                chunk_config_hash,
                list(document_ids),
            )
        return {r["document_id"]: r["n"] for r in rows}

    async def delete_documents(self, workspace_id: UUID, document_ids: Sequence[UUID]) -> None:
        """Nothing to do: vectors reference chunks, and chunks cascade from documents."""


def _version_tuple(version: str | None) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", version or "0")[:2])
