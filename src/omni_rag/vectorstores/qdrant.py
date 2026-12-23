"""Qdrant: one collection per embedding model, shared by all workspaces.

Unlike pgvector, the database does not isolate tenants here. Isolation is an
application-side payload filter on `workspace_id`, and it is built in exactly
one place (`_scoped`): every search, scroll, count and delete goes through it.
Retrieval also re-reads chunks from Postgres under row-level security, so a
point id leaking from another workspace would resolve to nothing.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from omni_rag.settings import Settings
from omni_rag.types import VectorItem
from omni_rag.vectorstores.errors import VectorStoreNotConfigured

COLLECTION_PREFIX = "omni_"
_UPSERT_BATCH = 256
_ID_BATCH = 512

# One client per process and target. The embedded mode keeps its data in the
# client object, so it must be shared.
_clients: dict[tuple[str | None, str | None], Any] = {}


def _models() -> Any:
    try:
        from qdrant_client import models
    except ImportError as exc:
        raise VectorStoreNotConfigured(
            "qdrant", "the qdrant-client package is missing; install the 'qdrant' extra"
        ) from exc
    return models


def _client(settings: Settings) -> Any:
    key = (settings.qdrant_url, settings.qdrant_location)
    if key == (None, None):
        raise VectorStoreNotConfigured("qdrant", "QDRANT_URL is not set")
    if key not in _clients:
        _models()  # raises the typed error when the package is missing
        from qdrant_client import AsyncQdrantClient

        if settings.qdrant_url:
            _clients[key] = AsyncQdrantClient(
                url=settings.qdrant_url, api_key=settings.qdrant_api_key
            )
        elif settings.qdrant_location == ":memory:":
            _clients[key] = AsyncQdrantClient(location=":memory:")
        else:
            _clients[key] = AsyncQdrantClient(path=settings.qdrant_location)
    return _clients[key]


def reset_clients() -> None:
    """Forget cached clients (tests; an embedded client's data goes with it)."""
    _clients.clear()


def collection_name(model_key: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model_key.lower()).strip("_")[:40]
    return f"{COLLECTION_PREFIX}{slug}_{hashlib.md5(model_key.encode()).hexdigest()[:8]}"  # noqa: S324


class QdrantStore:
    name = "qdrant"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        _client(settings)  # fail now, not mid-request, when Qdrant is not configured

    @property
    def _c(self) -> Any:
        return _client(self._settings)

    @property
    def _embedded(self) -> bool:
        return not self._settings.qdrant_url

    def _workspace_is(self, workspace_id: UUID) -> Any:
        m = _models()
        return m.FieldCondition(key="workspace_id", match=m.MatchValue(value=str(workspace_id)))

    def _scoped(self, workspace_id: UUID, *conditions: Any) -> Any:
        """The filter every read and delete uses. The workspace condition is not optional."""
        return _models().Filter(must=[self._workspace_is(workspace_id), *conditions])

    async def _exists(self, collection: str) -> bool:
        return bool(await self._c.collection_exists(collection))

    async def ensure_collection(self, workspace_id: UUID, model_key: str, dimension: int) -> None:
        m, name = _models(), collection_name(model_key)
        if not await self._exists(name):
            try:
                await self._c.create_collection(
                    name,
                    vectors_config=m.VectorParams(size=dimension, distance=m.Distance.COSINE),
                )
            except Exception:
                # Lost a creation race with another worker: fine if it exists now.
                if not await self._exists(name):
                    raise
            if not self._embedded:  # payload indexes do nothing in the embedded mode
                for field in ("workspace_id", "document_id", "chunk_config_hash"):
                    await self._c.create_payload_index(
                        name, field_name=field, field_schema=m.PayloadSchemaType.KEYWORD
                    )
        size = (await self._c.get_collection(name)).config.params.vectors.size
        if size != dimension:
            raise ValueError(
                f"model {model_key!r} is stored with dimension {size}, not {dimension}"
            )

    async def _mine(self, workspace_id: UUID, name: str, ids: Sequence[UUID]) -> set[UUID]:
        m, found = _models(), set[UUID]()
        for start in range(0, len(ids), _ID_BATCH):
            batch = [str(i) for i in ids[start : start + _ID_BATCH]]
            points, _ = await self._c.scroll(
                name,
                scroll_filter=self._scoped(workspace_id, m.HasIdCondition(has_id=batch)),
                limit=len(batch),
                with_payload=False,
                with_vectors=False,
            )
            found.update(UUID(str(p.id)) for p in points)
        return found

    async def missing(
        self, workspace_id: UUID, model_key: str, chunk_ids: Sequence[UUID]
    ) -> list[UUID]:
        name = collection_name(model_key)
        if not chunk_ids or not await self._exists(name):
            return list(chunk_ids)
        mine = await self._mine(workspace_id, name, chunk_ids)
        return [c for c in chunk_ids if c not in mine]

    async def upsert(self, workspace_id: UUID, model_key: str, items: Sequence[VectorItem]) -> None:
        if not items:
            return
        m, name = _models(), collection_name(model_key)
        if not await self._exists(name):
            raise LookupError(f"no collection for {model_key!r}; call ensure_collection first")
        for start in range(0, len(items), _UPSERT_BATCH):
            batch = items[start : start + _UPSERT_BATCH]
            ids = [str(i.chunk_id) for i in batch]
            # An upsert replaces a point whatever its payload says, so refuse to
            # write over an id that another workspace holds. Chunk ids are UUIDs
            # minted by our database, so this means something is badly wrong.
            foreign = await self._c.count(
                name,
                count_filter=m.Filter(
                    must=[m.HasIdCondition(has_id=ids)],
                    must_not=[self._workspace_is(workspace_id)],
                ),
                exact=True,
            )
            if foreign.count:
                raise RuntimeError(
                    f"{foreign.count} chunk id(s) already belong to another workspace in {name}"
                )
            await self._c.upsert(
                name,
                points=[
                    m.PointStruct(
                        id=str(i.chunk_id),
                        vector=i.vector,
                        payload={
                            "workspace_id": str(workspace_id),
                            "document_id": str(i.document_id),
                            "chunk_config_hash": i.chunk_config_hash,
                        },
                    )
                    for i in batch
                ],
                wait=True,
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
        m, name = _models(), collection_name(model_key)
        if not await self._exists(name):
            return []
        same_config = m.FieldCondition(
            key="chunk_config_hash", match=m.MatchValue(value=chunk_config_hash)
        )
        result = await self._c.query_points(
            name,
            query=query_vector,
            query_filter=self._scoped(workspace_id, same_config),
            limit=top_k,
            with_payload=False,
            with_vectors=False,
        )
        hits = [(UUID(str(p.id)), float(p.score)) for p in result.points]
        return sorted(hits, key=lambda h: (-h[1], h[0]))

    async def count_by_document(
        self,
        workspace_id: UUID,
        model_key: str,
        chunk_config_hash: str,
        document_ids: Sequence[UUID],
    ) -> dict[UUID, int]:
        m, name = _models(), collection_name(model_key)
        if not document_ids or not await self._exists(name):
            return {}
        counts: dict[UUID, int] = {}
        for start in range(0, len(document_ids), _ID_BATCH):
            batch = [str(d) for d in document_ids[start : start + _ID_BATCH]]
            facet = await self._c.facet(
                name,
                key="document_id",
                facet_filter=self._scoped(
                    workspace_id,
                    m.FieldCondition(
                        key="chunk_config_hash", match=m.MatchValue(value=chunk_config_hash)
                    ),
                    m.FieldCondition(key="document_id", match=m.MatchAny(any=batch)),
                ),
                limit=len(batch),
                exact=True,
            )
            counts.update({UUID(str(h.value)): int(h.count) for h in facet.hits})
        return counts

    async def delete_documents(self, workspace_id: UUID, document_ids: Sequence[UUID]) -> None:
        if not document_ids:
            return
        m = _models()
        selector = m.FilterSelector(
            filter=self._scoped(
                workspace_id,
                m.FieldCondition(
                    key="document_id", match=m.MatchAny(any=[str(d) for d in document_ids])
                ),
            )
        )
        for collection in (await self._c.get_collections()).collections:
            if collection.name.startswith(COLLECTION_PREFIX):
                await self._c.delete(collection.name, points_selector=selector, wait=True)
