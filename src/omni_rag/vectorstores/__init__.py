"""Vector stores: a pipeline stage chosen in the config, like the embedder."""

import asyncpg

from omni_rag.config_spec import VectorStoreSpec
from omni_rag.settings import Settings, get_settings
from omni_rag.types import VectorStore
from omni_rag.vectorstores.errors import VectorStoreNotConfigured, VectorStoreUnavailable

__all__ = ["VectorStoreNotConfigured", "VectorStoreUnavailable", "get_vector_store"]


def get_vector_store(
    spec: VectorStoreSpec, *, pool: asyncpg.Pool, settings: Settings | None = None
) -> VectorStore:
    """Stores are cheap handles; the expensive parts (pool, Qdrant client) are shared."""
    if spec.name == "qdrant":
        from omni_rag.vectorstores.qdrant import QdrantStore

        return QdrantStore(settings or get_settings())
    from omni_rag.vectorstores.pgvector import PgVectorStore

    return PgVectorStore(pool)
