"""The vector-store contract, run against every implementation.

pgvector runs on the real test database (row-level security applies). Qdrant
runs in the client's embedded in-memory mode, not against a Qdrant server.
"""

import math
import secrets
from uuid import UUID, uuid4

import pytest

from omni_rag.config_spec import VectorStoreSpec
from omni_rag.db import workspace_tx
from omni_rag.settings import get_settings
from omni_rag.types import VectorItem
from omni_rag.vectorstores import VectorStoreNotConfigured, get_vector_store
from omni_rag.vectorstores import qdrant as qdrant_module

HASH_A, HASH_B = "hash-aaaaaaaaaaaa", "hash-bbbbbbbbbbbb"


@pytest.fixture(params=["pgvector", "qdrant"])
def store(request, pool, qdrant_memory):
    return get_vector_store(VectorStoreSpec(name=request.param), pool=pool)


@pytest.fixture
def key() -> str:
    # The pgvector registry outlives a test, so every test uses its own model key.
    return f"fake:fake-{secrets.token_hex(6)}"


async def make_chunks(pool, workspace_id: UUID, n: int, chunk_hash: str) -> tuple[UUID, list[UUID]]:
    """A document with n chunk rows (pgvector vectors reference real chunks)."""
    async with workspace_tx(pool, workspace_id) as conn:
        doc_id = await conn.fetchval(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, 'd.txt', 'local://x', 'text/plain', $2, 1) returning id",
            workspace_id,
            secrets.token_hex(8),
        )
        parsed_id = await conn.fetchval(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text)"
            " values ($1, $2, 'p', 'text') returning id",
            workspace_id,
            doc_id,
        )
        ids = [
            await conn.fetchval(
                "insert into chunks (workspace_id, document_id, parsed_doc_id, chunk_config_hash,"
                " ordinal, text, token_count) values ($1, $2, $3, $4, $5, 'chunk', 1) returning id",
                workspace_id,
                doc_id,
                parsed_id,
                chunk_hash,
                i,
            )
            for i in range(n)
        ]
    return doc_id, ids


def items(ids, vectors, doc_id, chunk_hash=HASH_A):
    return [VectorItem(c, v, doc_id, chunk_hash) for c, v in zip(ids, vectors, strict=True)]


async def search(store, ws, key, vector, *, chunk_hash=HASH_A, top_k=10):
    return await store.search(ws, key, vector, chunk_config_hash=chunk_hash, top_k=top_k)


# 3-d vectors with known cosine similarity to the query [1, 0, 0].
VECTORS = [[1.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
EXPECTED = [1.0, 0.6, 0.0, -1.0]
QUERY = [1.0, 0.0, 0.0]


async def test_search_orders_by_cosine_similarity_with_exact_scores(store, pool, workspace, key):
    doc, ids = await make_chunks(pool, workspace.id, 4, HASH_A)
    await store.ensure_collection(workspace.id, key, 3)
    # Inserted out of order so the ranking is not insertion order.
    order = [2, 0, 3, 1]
    await store.upsert(
        workspace.id, key, items([ids[i] for i in order], [VECTORS[i] for i in order], doc)
    )

    hits = await search(store, workspace.id, key, QUERY)

    assert [h[0] for h in hits] == ids
    for (_, score), expected in zip(hits, EXPECTED, strict=True):
        assert math.isclose(score, expected, abs_tol=1e-5)
    assert all(isinstance(h[0], UUID) and isinstance(h[1], float) for h in hits)


async def test_top_k_and_tie_break_by_chunk_id(store, pool, workspace, key):
    doc, ids = await make_chunks(pool, workspace.id, 4, HASH_A)
    await store.ensure_collection(workspace.id, key, 3)
    await store.upsert(workspace.id, key, items(ids, [[1.0, 0.0, 0.0]] * 4, doc))

    assert len(await search(store, workspace.id, key, QUERY, top_k=2)) == 2
    tied = await search(store, workspace.id, key, QUERY, top_k=4)
    assert [h[0] for h in tied] == sorted(ids)


async def test_filters_by_chunk_config_hash(store, pool, workspace, key):
    doc_a, ids_a = await make_chunks(pool, workspace.id, 2, HASH_A)
    doc_b, ids_b = await make_chunks(pool, workspace.id, 2, HASH_B)
    await store.ensure_collection(workspace.id, key, 3)
    await store.upsert(workspace.id, key, items(ids_a, VECTORS[:2], doc_a, HASH_A))
    await store.upsert(workspace.id, key, items(ids_b, VECTORS[:2], doc_b, HASH_B))

    assert {h[0] for h in await search(store, workspace.id, key, QUERY)} == set(ids_a)
    hits_b = await search(store, workspace.id, key, QUERY, chunk_hash=HASH_B)
    assert {h[0] for h in hits_b} == set(ids_b)


async def test_missing_and_idempotent_upsert(store, pool, workspace, key):
    doc, ids = await make_chunks(pool, workspace.id, 4, HASH_A)
    # Before the collection exists everything is missing, in the order asked.
    assert await store.missing(workspace.id, key, ids) == ids
    assert await store.missing(workspace.id, key, []) == []

    await store.ensure_collection(workspace.id, key, 3)
    await store.ensure_collection(workspace.id, key, 3)  # idempotent
    await store.upsert(workspace.id, key, items(ids[:2], VECTORS[:2], doc))
    assert await store.missing(workspace.id, key, ids) == ids[2:]

    await store.upsert(workspace.id, key, items(ids[:2], VECTORS[:2], doc))  # again: no change
    await store.upsert(workspace.id, key, [])
    assert len(await search(store, workspace.id, key, QUERY)) == 2
    assert await store.count_by_document(workspace.id, key, HASH_A, [doc]) == {doc: 2}


async def test_count_by_document(store, pool, workspace, key):
    doc1, ids1 = await make_chunks(pool, workspace.id, 3, HASH_A)
    doc2, ids2 = await make_chunks(pool, workspace.id, 1, HASH_A)
    doc3, _ = await make_chunks(pool, workspace.id, 1, HASH_A)  # never embedded
    doc_b, ids_b = await make_chunks(pool, workspace.id, 2, HASH_B)
    assert await store.count_by_document(workspace.id, key, HASH_A, [doc1]) == {}

    await store.ensure_collection(workspace.id, key, 3)
    await store.upsert(workspace.id, key, items(ids1, VECTORS[:3], doc1))
    await store.upsert(workspace.id, key, items(ids2, VECTORS[:1], doc2))
    await store.upsert(workspace.id, key, items(ids_b, VECTORS[:2], doc_b, HASH_B))

    counts = await store.count_by_document(workspace.id, key, HASH_A, [doc1, doc2, doc3, doc_b])
    assert counts == {doc1: 3, doc2: 1}
    assert await store.count_by_document(workspace.id, key, HASH_A, [doc2]) == {doc2: 1}
    assert await store.count_by_document(workspace.id, key, HASH_B, [doc_b]) == {doc_b: 2}
    assert await store.count_by_document(workspace.id, key, HASH_A, []) == {}


async def test_dimension_mismatch_is_rejected(store, workspace, key):
    await store.ensure_collection(workspace.id, key, 3)
    with pytest.raises(ValueError, match="dimension"):
        await store.ensure_collection(workspace.id, key, 4)


async def test_never_created_collection(store, pool, workspace, key):
    doc, ids = await make_chunks(pool, workspace.id, 1, HASH_A)
    assert await search(store, workspace.id, key, QUERY) == []
    assert await store.count_by_document(workspace.id, key, HASH_A, [doc]) == {}
    with pytest.raises(LookupError, match="ensure_collection"):
        await store.upsert(workspace.id, key, items(ids, VECTORS[:1], doc))
    await store.delete_documents(workspace.id, [doc])  # nothing to delete: no error


async def test_models_do_not_mix(store, pool, workspace, key):
    other_key = f"fake:fake-{secrets.token_hex(6)}"
    doc, ids = await make_chunks(pool, workspace.id, 2, HASH_A)
    await store.ensure_collection(workspace.id, key, 3)
    await store.ensure_collection(workspace.id, other_key, 3)
    await store.upsert(workspace.id, key, items(ids[:1], VECTORS[:1], doc))
    await store.upsert(workspace.id, other_key, items(ids[1:], VECTORS[:1], doc))

    assert [h[0] for h in await search(store, workspace.id, key, QUERY)] == ids[:1]
    assert [h[0] for h in await search(store, workspace.id, other_key, QUERY)] == ids[1:]
    assert await store.missing(workspace.id, key, ids) == ids[1:]


async def test_workspaces_are_isolated(store, pool, make_workspace, key):
    a, b = await make_workspace(), await make_workspace()
    doc_a, ids_a = await make_chunks(pool, a.id, 2, HASH_A)
    doc_b, ids_b = await make_chunks(pool, b.id, 1, HASH_A)
    await store.ensure_collection(a.id, key, 3)
    await store.upsert(a.id, key, items(ids_a, VECTORS[:2], doc_a))

    # B sees none of A's vectors through any read.
    assert await search(store, b.id, key, QUERY) == []
    assert await store.missing(b.id, key, ids_a) == ids_a
    assert await store.count_by_document(b.id, key, HASH_A, [doc_a]) == {}

    # B's own vectors, same model and same chunk-config hash, stay separate.
    await store.ensure_collection(b.id, key, 3)
    await store.upsert(b.id, key, items(ids_b, VECTORS[:1], doc_b))
    assert [h[0] for h in await search(store, b.id, key, QUERY)] == ids_b
    assert {h[0] for h in await search(store, a.id, key, QUERY)} == set(ids_a)

    # B deleting A's document (by guessing its id) removes nothing of A's.
    await store.delete_documents(b.id, [doc_a])
    assert await store.count_by_document(a.id, key, HASH_A, [doc_a]) == {doc_a: 2}
    assert await store.missing(a.id, key, ids_a) == []


async def test_a_workspace_cannot_overwrite_another_workspaces_vector(
    store, pool, make_workspace, key
):
    a, b = await make_workspace(), await make_workspace()
    doc_a, ids_a = await make_chunks(pool, a.id, 1, HASH_A)
    await store.ensure_collection(a.id, key, 3)
    await store.upsert(a.id, key, items(ids_a, [VECTORS[0]], doc_a))

    # pgvector ignores the write; Qdrant, where an upsert would replace the point, refuses it.
    try:
        await store.upsert(b.id, key, items(ids_a, [VECTORS[3]], doc_a))
    except RuntimeError as exc:
        assert "another workspace" in str(exc)
        assert store.name == "qdrant"
    else:
        assert store.name == "pgvector"

    assert await search(store, b.id, key, QUERY) == []
    assert await store.missing(b.id, key, ids_a) == ids_a
    hits = await search(store, a.id, key, QUERY)
    assert [h[0] for h in hits] == ids_a and math.isclose(hits[0][1], 1.0, abs_tol=1e-5)


async def test_delete_documents_removes_vectors_for_every_model(pool, workspace, qdrant_memory):
    """Only for external stores: pgvector vectors go with the row by foreign-key cascade."""
    store = get_vector_store(VectorStoreSpec(name="qdrant"), pool=pool)
    key1, key2 = "fake:fake-del1", "fake:fake-del2"
    doc1, ids1 = await make_chunks(pool, workspace.id, 2, HASH_A)
    doc2, ids2 = await make_chunks(pool, workspace.id, 1, HASH_A)
    for k in (key1, key2):
        await store.ensure_collection(workspace.id, k, 3)
        await store.upsert(workspace.id, k, items(ids1, VECTORS[:2], doc1))
        await store.upsert(workspace.id, k, items(ids2, VECTORS[:1], doc2))

    await store.delete_documents(workspace.id, [doc1])
    await store.delete_documents(workspace.id, [])

    for k in (key1, key2):
        assert await store.count_by_document(workspace.id, k, HASH_A, [doc1, doc2]) == {doc2: 1}
        assert await store.missing(workspace.id, k, ids1 + ids2) == ids1


async def test_pgvector_vectors_cascade_with_the_document(pool, workspace, key):
    store = get_vector_store(VectorStoreSpec(name="pgvector"), pool=pool)
    doc, ids = await make_chunks(pool, workspace.id, 2, HASH_A)
    await store.ensure_collection(workspace.id, key, 3)
    await store.upsert(workspace.id, key, items(ids, VECTORS[:2], doc))
    await store.delete_documents(workspace.id, [doc])  # a no-op by design
    assert await store.count_by_document(workspace.id, key, HASH_A, [doc]) == {doc: 2}

    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute("delete from documents where id = $1", doc)
    assert await search(store, workspace.id, key, QUERY) == []


def test_qdrant_without_a_url_is_a_typed_not_configured_error(pool, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", None)
    monkeypatch.setattr(settings, "qdrant_location", None)
    qdrant_module.reset_clients()
    with pytest.raises(VectorStoreNotConfigured, match="QDRANT_URL") as err:
        get_vector_store(VectorStoreSpec(name="qdrant"), pool=pool)
    assert err.value.provider == "qdrant"


def test_qdrant_collection_names_cannot_collide():
    names = {qdrant_module.collection_name(k) for k in ("fake:m-x", "fake:m_x", "openai:m-x")}
    assert len(names) == 3 and all(n.startswith("omni_") for n in names)
    assert len(qdrant_module.collection_name("fake:" + "x" * 200)) < 64


async def test_qdrant_scopes_every_filter_to_the_workspace(pool, qdrant_memory):
    """The one helper every read and delete goes through always carries the workspace."""
    store = get_vector_store(VectorStoreSpec(name="qdrant"), pool=pool)
    ws = uuid4()
    built = store._scoped(ws)
    assert [(c.key, c.match.value) for c in built.must] == [("workspace_id", str(ws))]
