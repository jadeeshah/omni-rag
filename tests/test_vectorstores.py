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


def _name_variants() -> list[str]:
    """Model keys that differ only in punctuation, case, provider or a long tail."""
    import itertools
    import random

    rng = random.Random(1234)
    stems = [
        "m-x",
        "m_x",
        "m.x",
        "m/x",
        "m x",
        "mx",
        "M-X",
        "m--x",
        "-m-x-",
        "m-x-",
        "bge/small-en",
    ]
    keys = {f"{p}:{stem}" for p, stem in itertools.product(("fake", "openai", "st"), stems)}
    keys |= {"fake:" + "x" * n for n in (39, 40, 41, 200)}
    keys |= {"fake:" + "x" * 60 + suffix for suffix in ("a", "b", "-a", "_a")}
    alphabet = "ab-_./ :AB01"
    while len(keys) < 2000:
        keys.add("fake:" + "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 70))))
    return sorted(keys)


def test_qdrant_collection_names_cannot_collide():
    import re

    keys = _name_variants()
    names = [qdrant_module.collection_name(k) for k in keys]
    assert len(set(names)) == len(keys)  # distinct keys, distinct collections
    assert all(re.fullmatch(r"omni_[a-z0-9_]*_[0-9a-f]{8}", n) and len(n) < 64 for n in names)
    assert names == [qdrant_module.collection_name(k) for k in keys]  # stable


async def test_pgvector_table_names_cannot_collide(pool, workspace):
    import re

    store = get_vector_store(VectorStoreSpec(name="pgvector"), pool=pool)
    tag = secrets.token_hex(4)
    keys = [f"fake:fake-{tag}{sep}x" for sep in ("-", "_", ".", "/", "--", "")]
    keys += [f"st:fake-{tag}-x", f"fake:fake-{tag}-" + "y" * 80, f"fake:fake-{tag}-" + "y" * 81]
    for k in keys:
        await store.ensure_collection(workspace.id, k, 3)
    async with workspace_tx(pool, workspace.id) as conn:
        rows = await conn.fetch(
            "select model_key, table_name from embedding_models where model_key = any($1)", keys
        )
    tables = {r["model_key"]: r["table_name"] for r in rows}
    assert set(tables) == set(keys) and len(set(tables.values())) == len(keys)
    assert all(re.fullmatch(r"embeddings_[a-z0-9_]+", t) and len(t) <= 63 for t in tables.values())


class _Spy:
    """Wraps a Qdrant client and records the filter each call carried."""

    FILTER_ARGS = ("scroll_filter", "count_filter", "query_filter", "facet_filter")

    def __init__(self, inner) -> None:
        self._inner = inner
        self.filters: list[tuple[str, object]] = []
        self.payloads: list[dict] = []

    def __getattr__(self, op: str):
        method = getattr(self._inner, op)

        async def call(*args, **kwargs):
            for name in self.FILTER_ARGS:
                if name in kwargs:
                    self.filters.append((op, kwargs[name]))
            if "points_selector" in kwargs:
                self.filters.append((op, kwargs["points_selector"].filter))
            if op == "upsert":
                self.payloads += [p.payload for p in kwargs["points"]]
            return await method(*args, **kwargs)

        return call


def _workspace_values(conditions) -> list[str]:
    return [c.match.value for c in conditions or [] if getattr(c, "key", None) == "workspace_id"]


async def test_qdrant_every_method_sends_the_workspace_condition(pool, qdrant_memory):
    """Run every public method with another workspace's data present, and check
    the filter each client call actually carried."""
    store = get_vector_store(VectorStoreSpec(name="qdrant"), pool=pool)
    mine, theirs, key = uuid4(), uuid4(), "fake:fake-spy"
    doc, other_doc = uuid4(), uuid4()
    ids, other_ids = [uuid4(), uuid4()], [uuid4(), uuid4()]
    await store.ensure_collection(theirs, key, 3)
    await store.upsert(theirs, key, items(other_ids, VECTORS[:2], other_doc))

    target = (get_settings().qdrant_url, get_settings().qdrant_location)
    spy = _Spy(qdrant_module._clients[target])
    qdrant_module._clients[target] = spy

    await store.ensure_collection(mine, key, 3)
    assert await store.missing(mine, key, ids + other_ids) == ids + other_ids
    await store.upsert(mine, key, items(ids, VECTORS[:2], doc))
    assert await store.missing(mine, key, ids + other_ids) == other_ids
    assert [c for c, _ in await search(store, mine, key, QUERY)] == ids
    assert await store.count_by_document(mine, key, HASH_A, [doc, other_doc]) == {doc: 2}
    await store.delete_documents(mine, [doc, other_doc])

    # Every data call carried a filter, and every filter names this workspace:
    # in `must` for reads and deletes, in `must_not` only for the foreign-id count.
    calls = {op for op, _ in spy.filters}
    assert calls == {"scroll", "count", "query_points", "facet", "delete"}
    for op, flt in spy.filters:
        must, must_not = _workspace_values(flt.must), _workspace_values(flt.must_not)
        if op == "count":
            assert (must, must_not) == ([], [str(mine)]), op
        else:
            assert (must, must_not) == ([str(mine)], []), op
    assert {p["workspace_id"] for p in spy.payloads} == {str(mine)}

    # And the other workspace's vectors are untouched by all of the above.
    assert await store.missing(theirs, key, other_ids) == []
    assert await store.count_by_document(theirs, key, HASH_A, [other_doc]) == {other_doc: 2}


class _RecordingClient:
    """Stands in for a Qdrant server client: records calls, stores nothing."""

    def __init__(self, existing: set[str], fail_index_once: bool = False) -> None:
        self.collections = set(existing)
        self.calls: list[tuple[str, str, str | None]] = []
        self.fail_index_once = fail_index_once

    async def collection_exists(self, name):
        return name in self.collections

    async def create_collection(self, name, vectors_config):
        self.calls.append(("create_collection", name, None))
        self.collections.add(name)

    async def create_payload_index(self, name, field_name, field_schema):
        if self.fail_index_once:
            self.fail_index_once = False
            raise ConnectionError("dropped")
        self.calls.append(("create_payload_index", name, field_name))

    async def get_collection(self, name):
        from types import SimpleNamespace as NS

        return NS(config=NS(params=NS(vectors=NS(size=3))))


@pytest.fixture
def qdrant_server(monkeypatch):
    """Settings that select server mode; tests install their own client object."""
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", "http://qdrant.invalid:6333")
    monkeypatch.setattr(settings, "qdrant_location", None)
    qdrant_module.reset_clients()
    yield (settings.qdrant_url, None)
    qdrant_module.reset_clients()


@pytest.mark.parametrize("already_exists", [False, True])
async def test_qdrant_payload_indexes_are_ensured_for_new_and_existing_collections(
    qdrant_server, already_exists
):
    key = "fake:fake-idx"
    name = qdrant_module.collection_name(key)
    client = _RecordingClient({name} if already_exists else set())
    qdrant_module._clients[qdrant_server] = client
    store = qdrant_module.QdrantStore(get_settings())

    await store.ensure_collection(uuid4(), key, 3)
    indexed = [f for op, n, f in client.calls if op == "create_payload_index" and n == name]
    assert indexed == ["workspace_id", "document_id", "chunk_config_hash"]
    assert (("create_collection", name, None) in client.calls) is (not already_exists)

    # Cached per process after the first success: no repeat on the next call.
    await store.ensure_collection(uuid4(), key, 3)
    assert len([c for c in client.calls if c[0] == "create_payload_index"]) == 3


async def test_qdrant_index_creation_is_retried_after_a_crash_between_the_two_steps(
    qdrant_server,
):
    from omni_rag.vectorstores import VectorStoreUnavailable

    key = "fake:fake-crash"
    client = _RecordingClient(set(), fail_index_once=True)
    qdrant_module._clients[qdrant_server] = client
    store = qdrant_module.QdrantStore(get_settings())
    with pytest.raises(VectorStoreUnavailable):
        await store.ensure_collection(uuid4(), key, 3)  # collection made, indexes not
    assert [c[0] for c in client.calls] == ["create_collection"]

    await store.ensure_collection(uuid4(), key, 3)  # the collection exists now
    assert [f for op, _, f in client.calls if op == "create_payload_index"] == [
        "workspace_id",
        "document_id",
        "chunk_config_hash",
    ]


async def test_unreachable_qdrant_raises_a_typed_error_from_every_method(monkeypatch):
    """A closed local port: nothing listens, so every call fails to connect."""
    from omni_rag.vectorstores import VectorStoreUnavailable

    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", "http://127.0.0.1:9")
    monkeypatch.setattr(settings, "qdrant_location", None)
    qdrant_module.reset_clients()
    try:
        store = qdrant_module.QdrantStore(settings)
        ws, key, doc = uuid4(), "fake:fake-down", uuid4()
        attempts = {
            "ensure_collection": store.ensure_collection(ws, key, 3),
            "missing": store.missing(ws, key, [uuid4()]),
            "upsert": store.upsert(ws, key, items([uuid4()], VECTORS[:1], doc)),
            "search": search(store, ws, key, QUERY),
            "count_by_document": store.count_by_document(ws, key, HASH_A, [doc]),
            "delete_documents": store.delete_documents(ws, [doc]),
        }
        for method, call in attempts.items():
            with pytest.raises(VectorStoreUnavailable) as err:
                await call
            assert err.value.provider == "qdrant", method
            assert "127.0.0.1" not in str(err.value), method
    finally:
        qdrant_module.reset_clients()


# --- what a Qdrant failure means -----------------------------------------------


class StatusServer:
    """A local HTTP server that answers every request with one status code."""

    def __init__(self, status: int) -> None:
        self.status, self.requests, self.server = status, 0, None

    async def _handle(self, reader, writer) -> None:
        try:
            while (await reader.readline()).strip():  # request line and headers
                pass
        finally:
            self.requests += 1
            body = b'{"status": {"error": "secret upstream detail"}}'
            writer.write(
                f"HTTP/1.1 {self.status} X\r\ncontent-type: application/json\r\n"
                f"content-length: {len(body)}\r\nconnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            writer.close()

    async def __aenter__(self) -> str:
        import asyncio

        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    async def __aexit__(self, *exc) -> None:
        self.server.close()
        await self.server.wait_closed()


@pytest.mark.parametrize(
    ("status", "error_name"),
    [
        (500, "VectorStoreUnavailable"),
        (503, "VectorStoreUnavailable"),
        (429, "VectorStoreUnavailable"),
        (401, "VectorStoreMisconfigured"),
        (403, "VectorStoreMisconfigured"),
        (400, "VectorStoreRequestError"),
        (422, "VectorStoreRequestError"),
    ],
)
async def test_qdrant_http_errors_are_classified_by_what_a_retry_could_cure(
    monkeypatch, status, error_name
):
    """Only an outage says "try again". Refused credentials are a configuration
    problem; any other 4xx is a bad request from this code."""
    import omni_rag.vectorstores as vs

    settings = get_settings()
    async with StatusServer(status) as url:
        monkeypatch.setattr(settings, "qdrant_url", url)
        monkeypatch.setattr(settings, "qdrant_location", None)
        qdrant_module.reset_clients()
        try:
            store = qdrant_module.QdrantStore(settings)
            with pytest.raises(Exception) as err:  # noqa: PT011 - the exact type is asserted below
                await search(store, uuid4(), "fake:fake-status", QUERY)
        finally:
            qdrant_module.reset_clients()
    assert type(err.value).__name__ == error_name
    assert isinstance(err.value, getattr(vs, error_name))
    # Unavailable must not be confused with the other two (and the reverse).
    assert isinstance(err.value, vs.VectorStoreUnavailable) == (status >= 500 or status == 429)
    assert isinstance(err.value, vs.VectorStoreNotConfigured) == (status in (401, 403))
    assert "secret upstream detail" not in str(err.value) and "127.0.0.1" not in str(err.value)


def test_qdrant_guard_lets_programming_errors_through():
    for exc in (ValueError("dimension mismatch"), RuntimeError("foreign point"), KeyError("x")):
        assert qdrant_module._translate("search", exc) is None


@pytest.mark.parametrize(("setting", "passed"), [(0.5, 1), (1.9, 2), (10, 10), (0.01, 1)])
def test_qdrant_timeout_is_rounded_up_never_down_to_zero(monkeypatch, setting, passed):
    import qdrant_client

    seen = {}

    class Recorder:
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", "http://qdrant.invalid:6333")
    monkeypatch.setattr(settings, "qdrant_location", None)
    monkeypatch.setattr(settings, "qdrant_timeout_seconds", setting)
    monkeypatch.setattr(qdrant_client, "AsyncQdrantClient", Recorder)
    qdrant_module.reset_clients()
    try:
        qdrant_module.QdrantStore(settings)
    finally:
        qdrant_module.reset_clients()
    assert seen["timeout"] == passed


@pytest.mark.parametrize("url", ["http://[::bad", "not a url", "http://exa mple.com:99999"])
def test_a_malformed_qdrant_url_is_a_typed_configuration_error(monkeypatch, url):
    from omni_rag.vectorstores import VectorStoreMisconfigured, VectorStoreNotConfigured

    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", url)
    monkeypatch.setattr(settings, "qdrant_location", None)
    qdrant_module.reset_clients()
    try:
        with pytest.raises(VectorStoreMisconfigured) as err:
            qdrant_module.QdrantStore(settings)
        # Nothing half-built is cached: the next attempt fails the same way.
        with pytest.raises(VectorStoreNotConfigured):
            qdrant_module.QdrantStore(settings)
    finally:
        qdrant_module.reset_clients()
    assert err.value.provider == "qdrant" and url not in str(err.value)
