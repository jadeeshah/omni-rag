"""Upload -> build index -> ask, through the HTTP API with the real stage registry.

Uses the offline providers (fake embedder, fake LLM, approx tokenizer) so it runs
with no network; every other piece is the production code path.
"""

import io

import httpx
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from omni_rag.api.main import create_app
from omni_rag.db import workspace_tx
from omni_rag.storage import LocalStorage
from omni_rag.worker.settings import ingest_document_task

SPEC = {
    "parser": {"name": "pypdf"},
    "chunker": {"name": "structure", "size": 32, "overlap": 4, "tokenizer": "approx"},
    "embedder": {"provider": "fake", "model": "fake-e2e"},
    "retriever": {"mode": "vector", "top_k": 3},
    "generator": {"provider": "fake", "model": "fake-llm"},
}

HANDBOOK = b"""# Staff handbook

## Leave policy

Employees receive twenty five days of annual leave each calendar year.

## Expenses

Receipts for travel expenses must be submitted within thirty days of the trip.
"""


def _pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for text in pages:
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


class QueueStub:
    """Stands in for Redis: records what the API enqueued."""

    def __init__(self) -> None:
        self.jobs: list[tuple[str, ...]] = []

    async def enqueue_job(self, name: str, *args: str, _job_id: str) -> None:
        assert name == "ingest_document_task"
        self.jobs.append(args)


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path)


async def _run_worker(queue: QueueStub, pool, storage) -> list[str]:
    ctx = {"pool": pool, "storage": storage}
    return [await ingest_document_task(ctx, *args) for args in queue.jobs]


async def test_upload_index_and_query(pool, workspace, make_workspace, storage):
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    headers = {"Authorization": f"Bearer {workspace.api_key}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        up1 = await client.post(
            "/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")}
        )
        pdf = _pdf(
            [
                "The server room door code is changed on the first Monday of every month.",
                "Visitors must sign in at the front desk and wear a badge at all times.",
            ]
        )
        up2 = await client.post(
            "/documents", files={"file": ("security.pdf", pdf, "application/pdf")}
        )
        assert up1.status_code == up2.status_code == 201

        cfg = (await client.post("/configs", json={"name": "e2e", "spec": SPEC})).json()

        before = (await client.get(f"/configs/{cfg['id']}/index")).json()
        assert before["status"] == "pending" and before["chunk_count"] == 0
        assert [d["state"] for d in before["documents"]] == ["pending", "pending"]

        # Asking before anything is indexed is a refusal, not an error.
        early = await client.post(f"/configs/{cfg['id']}/query", json={"question": "leave?"})
        assert early.status_code == 200 and early.json()["refused"] is True

        started = await client.post(f"/configs/{cfg['id']}/index")
        assert started.status_code == 202 and len(started.json()["job_ids"]) == 2

        assert await _run_worker(queue, pool, storage) == ["succeeded", "succeeded"]

        index = (await client.get(f"/configs/{cfg['id']}/index")).json()
        assert index["status"] == "ready"
        assert index["chunk_count"] >= 4
        assert index["jobs"] == {"succeeded": 2}
        assert [(d["filename"], d["state"]) for d in index["documents"]] == [
            ("handbook.md", "ready"),
            ("security.pdf", "ready"),
        ]
        assert all(d["n_chunks"] == d["n_embedded"] > 0 for d in index["documents"])
        for job_id in started.json()["job_ids"]:
            assert (await client.get(f"/jobs/{job_id}")).json()["status"] == "succeeded"

        r = await client.post(
            f"/configs/{cfg['id']}/query",
            json={"question": "How many days of annual leave do employees receive?"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is False and body["has_valid_citation"] is True
        top = body["citations"][0]
        assert top["filename"] == "handbook.md"
        assert body["retrieved"][0]["heading_path"] == ["Staff handbook", "Leave policy"]
        assert "twenty five days" in body["retrieved"][0]["text"]
        assert set(body["stage_latency_ms"]) >= {"retrieve", "generate"}

        r = await client.post(
            f"/configs/{cfg['id']}/query",
            json={"question": "Where must visitors sign in and what must they wear?"},
        )
        body = r.json()
        assert body["citations"][0]["filename"] == "security.pdf"
        hit = body["retrieved"][0]
        assert "front desk" in hit["text"]
        assert (hit["page_start"], hit["page_end"]) == (2, 2)

        # A second build with nothing changed queues nothing and embeds nothing.
        async with workspace_tx(pool, workspace.id) as conn:
            embed_rows = await conn.fetchval(
                "select count(*) from usage_log where kind = 'embed_index'"
            )
        queue.jobs.clear()
        again = await client.post(f"/configs/{cfg['id']}/index")
        assert again.status_code == 202
        assert again.json()["job_ids"] == [] and again.json()["status"] == "ready"
        assert queue.jobs == []

        # A document uploaded after the build makes the index pending again, and
        # the next build queues work for that document only.
        late = await client.post(
            "/documents",
            files={"file": ("parking.txt", b"Parking permits renew every January.", "text/plain")},
        )
        assert late.status_code == 201
        stale = (await client.get(f"/configs/{cfg['id']}/index")).json()
        assert stale["status"] == "pending"
        assert [d["state"] for d in stale["documents"]] == ["ready", "ready", "pending"]
        third = await client.post(f"/configs/{cfg['id']}/index")
        assert len(third.json()["job_ids"]) == 1 and third.json()["status"] == "building"
        assert await _run_worker(queue, pool, storage) == ["succeeded"]
        assert (await client.get(f"/configs/{cfg['id']}/index")).json()["status"] == "ready"
        async with workspace_tx(pool, workspace.id) as conn:
            assert (
                await conn.fetchval("select count(*) from usage_log where kind = 'embed_index'")
                == embed_rows + 1
            )

    # Another workspace with the same config sees none of it.
    other = await make_workspace()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {other.api_key}"},
    ) as client:
        assert (
            await client.post(f"/configs/{cfg['id']}/query", json={"question": "leave?"})
        ).status_code == 404
        own = (await client.post("/configs", json={"name": "e2e", "spec": SPEC})).json()
        r = await client.post(
            f"/configs/{own['id']}/query", json={"question": "How many days of annual leave?"}
        )
        assert r.json()["refused"] is True and r.json()["retrieved"] == []


def _client(app, workspace) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {workspace.api_key}"},
    )


RUNBOOK = b"""# Pump runbook

## Fault codes

Fault code ZX-4471 means the coolant pump impeller has seized and must be replaced.

## Routine checks

Check the coolant level every morning before the first shift starts.
"""


async def _indexed(client, queue, pool, storage, spec=None) -> dict:
    """Upload both documents and build the index for `spec` (default SPEC)."""
    for name, body in (("handbook.md", HANDBOOK), ("runbook.md", RUNBOOK)):
        r = await client.post("/documents", files={"file": (name, body, "text/markdown")})
        assert r.status_code in (200, 201)
    cfg = (await client.post("/configs", json={"name": "base", "spec": spec or SPEC})).json()
    queue.jobs.clear()
    await client.post(f"/configs/{cfg['id']}/index")
    assert set(await _run_worker(queue, pool, storage)) <= {"succeeded"}
    return cfg


async def _ask(client, spec: dict, question: str) -> dict:
    r = await client.post("/configs", json={"name": "variant", "spec": spec})
    assert r.status_code in (200, 201), r.text
    r = await client.post(f"/configs/{r.json()['id']}/query", json={"question": question})
    assert r.status_code == 200, r.text
    return r.json()


async def _usage(pool, workspace_id) -> list[str]:
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch("select kind from usage_log where kind <> 'embed_index'")
    return sorted(r["kind"] for r in rows)


async def test_keyword_config_answers_from_existing_chunks_with_no_embedding(
    pool, workspace, storage
):
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        await _indexed(client, queue, pool, storage)
        # Same parser and chunker as the indexed config, so its chunks are reused as they are.
        body = await _ask(
            client,
            {**SPEC, "retriever": {"mode": "keyword", "top_k": 2}},
            "What does fault code ZX-4471 mean?",
        )
    assert body["has_valid_citation"] and body["citations"][0]["filename"] == "runbook.md"
    top = body["retrieved"][0]
    assert "ZX-4471" in top["text"]
    assert (top["keyword_rank"], top["vector_rank"], top["rerank_score"]) == (1, None, None)
    assert body["transformed_query"] is None
    assert await _usage(pool, workspace.id) == ["generate"]


@pytest.mark.parametrize("store", ["pgvector", "qdrant"])
async def test_hybrid_config_end_to_end_on_either_vector_store(
    pool, workspace, storage, qdrant_memory, store
):
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    spec = {
        **SPEC,
        "vector_store": {"name": store},
        "retriever": {"mode": "hybrid", "top_k": 3, "alpha": 0.5, "candidate_pool": 20},
    }
    async with _client(app, workspace) as client:
        cfg = await _indexed(client, queue, pool, storage, spec)
        index = (await client.get(f"/configs/{cfg['id']}/index")).json()
        assert index["status"] == "ready"
        r = await client.post(
            f"/configs/{cfg['id']}/query",
            json={"question": "What does fault code ZX-4471 mean for the coolant pump?"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    top = body["retrieved"][0]
    assert body["citations"][0]["filename"] == "runbook.md" and "ZX-4471" in top["text"]
    assert (top["vector_rank"], top["keyword_rank"]) == (1, 1)
    assert top["score"] == pytest.approx(0.5 / 61 + 0.5 / 61)
    assert len(body["retrieved"]) == 3
    assert [c["score"] for c in body["retrieved"]] == sorted(
        (c["score"] for c in body["retrieved"]), reverse=True
    )
    assert await _usage(pool, workspace.id) == ["embed_query", "generate"]


async def test_rewrite_hyde_and_reranker_through_the_api(pool, workspace, storage):
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    question = "Please tell me how many days of annual leave employees receive?"
    async with _client(app, workspace) as client:
        await _indexed(client, queue, pool, storage)

        rewrite = await _ask(client, {**SPEC, "query": {"mode": "rewrite"}}, question)
        assert rewrite["transformed_query"] == "many days annual leave employees receive"
        assert rewrite["citations"][0]["filename"] == "handbook.md"

        hyde = await _ask(client, {**SPEC, "query": {"mode": "hyde"}}, question)
        assert hyde["transformed_query"].startswith("This passage is about many days annual")
        assert hyde["citations"][0]["filename"] == "handbook.md"

        reranked = await _ask(
            client,
            {
                **SPEC,
                "retriever": {"mode": "hybrid", "top_k": 3},
                "reranker": {"provider": "fake", "model": "fake-rr", "top_n": 1},
            },
            question,
        )
        assert len(reranked["retrieved"]) == 1 and reranked["retrieved"][0]["rerank_score"] > 0
        assert "annual leave" in reranked["retrieved"][0]["text"]
        assert [c["n"] for c in reranked["citations"]] == [1]
        assert set(reranked["stage_latency_ms"]) == {"transform", "retrieve", "rerank", "generate"}
    assert await _usage(pool, workspace.id) == sorted(
        ["embed_query", "generate"] * 3 + ["query_transform"] * 2 + ["rerank"]
    )


@pytest.mark.parametrize(
    "override",
    [
        {"retriever": {"top_k": 3}, "reranker": {"provider": "fake", "model": "fake", "top_n": 4}},
        {"retriever": {"mode": "keyword"}, "query": {"mode": "hyde"}},
        {"reranker": {"name": "bge-reranker-base"}},
        {"reranker": {"provider": "cohere", "model": "rerank-imaginary"}},
        {"reranker": {"provider": "sentence-transformers", "model": "someone/anything"}},
        {"query": {"mode": "translate"}},
        {"retriever": {"mode": "hybrid", "candidate_pool": 5000}},
    ],
)
async def test_bad_stage_combinations_are_rejected_when_the_config_is_created(
    pool, workspace, storage, override
):
    app = create_app(pool=pool, storage=storage, redis=QueueStub())
    async with _client(app, workspace) as client:
        r = await client.post("/configs", json={"name": "bad", "spec": {**SPEC, **override}})
    assert r.status_code == 422, r.text


async def test_reranker_without_its_key_is_503_before_any_spend(
    pool, workspace, storage, monkeypatch
):
    from omni_rag.settings import get_settings

    monkeypatch.setattr(get_settings(), "cohere_api_key", None)
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    spec = {**SPEC, "reranker": {"provider": "cohere", "model": "rerank-v3.5", "top_n": 2}}
    async with _client(app, workspace) as client:
        await _indexed(client, queue, pool, storage)
        cfg = (await client.post("/configs", json={"name": "co", "spec": spec})).json()
        r = await client.post(f"/configs/{cfg['id']}/query", json={"question": "annual leave?"})
    assert r.status_code == 503
    assert r.json() == {"detail": "model provider 'cohere' is not available on this server"}
    assert await _usage(pool, workspace.id) == []
    async with workspace_tx(pool, workspace.id) as conn:
        assert await conn.fetchval("select count(*) from query_logs") == 0


async def test_missing_provider_key_is_503_without_detail(pool, workspace, storage, monkeypatch):
    from omni_rag.settings import get_settings

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    try:
        app = create_app(pool=pool, storage=storage, redis=QueueStub())
        async with _client(app, workspace) as client:
            cfg = (await client.post("/configs", json={"name": "openai", "spec": {}})).json()
            r = await client.post(f"/configs/{cfg['id']}/query", json={"question": "x"})
    finally:
        get_settings.cache_clear()
    assert r.status_code == 503
    assert r.json()["detail"] == "model provider 'openai' is not available on this server"


async def test_provider_failure_is_502_and_does_not_echo_upstream(
    pool, workspace, storage, monkeypatch
):
    from omni_rag.api import routes_pipeline
    from omni_rag.embedders._http import ProviderError

    async def boom(*args, **kwargs):
        raise ProviderError(
            "https://internal-gateway.example/v1/chat failed with HTTP 500: secret-upstream-body"
        )

    monkeypatch.setattr(routes_pipeline, "answer", boom)
    app = create_app(pool=pool, storage=storage, redis=QueueStub())
    async with _client(app, workspace) as client:
        cfg = (await client.post("/configs", json={"name": "p", "spec": SPEC})).json()
        r = await client.post(f"/configs/{cfg['id']}/query", json={"question": "x"})
    assert r.status_code == 502
    assert r.json() == {"detail": "the model provider returned an error"}
    assert "secret" not in r.text and "example" not in r.text


class BrokenQueue:
    async def enqueue_job(self, name: str, *args: str, _job_id: str) -> None:
        raise ConnectionError("redis is down at redis://internal:6379")


async def test_queue_failure_is_503_and_jobs_do_not_stick(pool, workspace, storage):
    app = create_app(pool=pool, storage=storage, redis=BrokenQueue())
    async with _client(app, workspace) as client:
        await client.post("/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")})
        cfg = (await client.post("/configs", json={"name": "q", "spec": SPEC})).json()
        r = await client.post(f"/configs/{cfg['id']}/index")
        assert r.status_code == 503 and "internal" not in r.text
        index = (await client.get(f"/configs/{cfg['id']}/index")).json()
    # Nothing is left queued or running with no worker ever going to pick it up.
    assert index["status"] == "failed"
    assert set(index["jobs"]) == {"failed"}
    assert index["documents"][0]["state"] == "failed"


async def test_index_without_queue_returns_503(pool, workspace, storage):
    app = create_app(pool=pool, storage=storage)
    headers = {"Authorization": f"Bearer {workspace.api_key}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        cfg = (await client.post("/configs", json={"name": "q", "spec": SPEC})).json()
        assert (await client.post(f"/configs/{cfg['id']}/index")).status_code == 503


async def test_missing_generator_key_fails_before_paying_for_the_query_embedding(
    pool, workspace, storage, monkeypatch
):
    from omni_rag.db import workspace_tx
    from omni_rag.settings import get_settings

    monkeypatch.setattr(get_settings(), "openai_api_key", None)
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    headers = {"Authorization": f"Bearer {workspace.api_key}"}
    spec = {**SPEC, "generator": {"provider": "openai", "model": "gpt-4.1-mini"}}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        await client.post("/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")})
        cfg = (await client.post("/configs", json={"name": "nokey", "spec": spec})).json()
        await client.post(f"/configs/{cfg['id']}/index")
        assert await _run_worker(queue, pool, storage) == ["succeeded"]
        r = await client.post(f"/configs/{cfg['id']}/query", json={"question": "annual leave?"})
        assert r.status_code == 503
    async with workspace_tx(pool, workspace.id) as conn:
        assert await conn.fetchval("select count(*) from usage_log where kind = 'embed_query'") == 0


QDRANT_SPEC = {**SPEC, "vector_store": {"name": "qdrant"}}


def _client(app, workspace) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {workspace.api_key}"},
    )


async def _qdrant_points(workspace_id) -> int:
    """Points this workspace holds in Qdrant, counted with the raw client."""
    from qdrant_client import models

    from omni_rag.settings import get_settings
    from omni_rag.vectorstores.qdrant import _client as qdrant_client

    client = qdrant_client(get_settings())
    mine = models.Filter(
        must=[
            models.FieldCondition(
                key="workspace_id", match=models.MatchValue(value=str(workspace_id))
            )
        ]
    )
    total = 0
    for collection in (await client.get_collections()).collections:
        total += (await client.count(collection.name, count_filter=mine, exact=True)).count
    return total


async def test_two_configs_that_differ_only_in_vector_store(
    pool, workspace, storage, qdrant_memory
):
    """Same documents, same chunks, two stores: the same cited answer from each."""
    from omni_rag.db import workspace_tx

    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    question = {"question": "How many days of annual leave do employees receive?"}
    async with _client(app, workspace) as client:
        up = await client.post(
            "/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")}
        )
        doc_id = up.json()["id"]
        pg = (await client.post("/configs", json={"name": "pg", "spec": SPEC})).json()
        qd = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        assert pg["spec"]["vector_store"] == {"name": "pgvector"}
        assert pg["spec_hash"] != qd["spec_hash"]
        assert pg["chunk_config_hash"] == qd["chunk_config_hash"]

        answers = {}
        for cfg in (pg, qd):
            queue.jobs.clear()
            await client.post(f"/configs/{cfg['id']}/index")
            assert await _run_worker(queue, pool, storage) == ["succeeded"]
            index = (await client.get(f"/configs/{cfg['id']}/index")).json()
            assert index["status"] == "ready"
            assert index["documents"][0]["n_embedded"] == index["documents"][0]["n_chunks"] > 0
            r = await client.post(f"/configs/{cfg['id']}/query", json=question)
            assert r.status_code == 200
            answers[cfg["name"]] = r.json()

        for name in ("pg", "qd"):
            body = answers[name]
            assert body["refused"] is False and body["has_valid_citation"] is True
            assert body["citations"][0]["filename"] == "handbook.md"
        assert answers["pg"]["answer"] == answers["qd"]["answer"]
        assert [r["chunk_id"] for r in answers["pg"]["retrieved"]] == [
            r["chunk_id"] for r in answers["qd"]["retrieved"]
        ]
        for a, b in zip(answers["pg"]["retrieved"], answers["qd"]["retrieved"], strict=True):
            assert abs(a["score"] - b["score"]) < 1e-4

        # Chunks were made once and are shared; each store holds its own vectors,
        # and the embedder was paid once per store.
        async with workspace_tx(pool, workspace.id) as conn:
            n_chunks = await conn.fetchval("select count(*) from chunks")
            assert await conn.fetchval("select count(*) from parsed_docs") == 1
            table = await conn.fetchval(
                "select table_name from embedding_models where model_key = 'fake:fake-e2e'"
            )
            assert await conn.fetchval(f"select count(*) from {table}") == n_chunks
            usage = await conn.fetch(
                "select config_id, count(*) as n from usage_log where kind = 'embed_index'"
                " group by config_id"
            )
        assert n_chunks == index["documents"][0]["n_chunks"]
        assert await _qdrant_points(workspace.id) == n_chunks
        assert {str(r["config_id"]): r["n"] for r in usage} == {pg["id"]: 1, qd["id"]: 1}

        # Deleting the document removes its vectors from Qdrant too.
        assert (await client.delete(f"/documents/{doc_id}")).status_code == 204
        assert await _qdrant_points(workspace.id) == 0
        r = await client.post(f"/configs/{qd['id']}/query", json=question)
        assert r.json()["refused"] is True and r.json()["retrieved"] == []


async def test_qdrant_config_on_a_server_without_qdrant_is_503(
    pool, workspace, storage, monkeypatch
):
    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    monkeypatch.setattr(get_settings(), "qdrant_url", None)
    monkeypatch.setattr(get_settings(), "qdrant_location", None)
    qdrant.reset_clients()
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        up = await client.post(
            "/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")}
        )
        cfg = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        expected = {"detail": "vector store 'qdrant' is not available on this server"}
        for r in (
            await client.post(f"/configs/{cfg['id']}/query", json={"question": "leave?"}),
            await client.get(f"/configs/{cfg['id']}/index"),
            await client.post(f"/configs/{cfg['id']}/index"),
        ):
            assert r.status_code == 503 and r.json() == expected
        assert queue.jobs == []  # nothing was queued for a store that cannot be reached
        # The config was never built, so its store does not block deleting the document.
        assert (await client.delete(f"/documents/{up.json()['id']}")).status_code == 204


async def test_document_is_kept_when_its_vectors_cannot_be_deleted(
    pool, workspace, storage, qdrant_memory, monkeypatch
):
    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        up = await client.post(
            "/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")}
        )
        cfg = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        await client.post(f"/configs/{cfg['id']}/index")
        assert await _run_worker(queue, pool, storage) == ["succeeded"]

        # Qdrant goes away: the delete must fail loudly and leave the document.
        monkeypatch.setattr(get_settings(), "qdrant_location", None)
        qdrant.reset_clients()
        r = await client.delete(f"/documents/{up.json()['id']}")
        assert r.status_code == 503 and "was not deleted" in r.json()["detail"]
        assert (await client.get(f"/documents/{up.json()['id']}")).status_code == 200


async def test_job_survives_an_unreachable_vector_store(
    pool, workspace, storage, qdrant_memory, monkeypatch
):
    """The store going away fails the attempt cleanly: it is recorded and retried."""
    from arq import Retry

    from omni_rag.db import workspace_tx
    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        await client.post("/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")})
        cfg = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        job_id = (await client.post(f"/configs/{cfg['id']}/index")).json()["job_ids"][0]

        monkeypatch.setattr(get_settings(), "qdrant_location", None)
        qdrant.reset_clients()
        with pytest.raises(Retry):
            await _run_worker(queue, pool, storage)
        async with workspace_tx(pool, workspace.id) as conn:
            job = await conn.fetchrow(
                "select status, attempts, error from jobs where id = $1", job_id
            )
        assert (job["status"], job["attempts"]) == ("queued", 1)
        assert "VectorStoreNotConfigured" in job["error"]

        # Back again: the retry succeeds and the index becomes ready.
        monkeypatch.setattr(get_settings(), "qdrant_location", ":memory:")
        assert await _run_worker(queue, pool, storage) == ["succeeded"]
        assert (await client.get(f"/configs/{cfg['id']}/index")).json()["status"] == "ready"


@pytest.fixture
def qdrant_down(monkeypatch):
    """Call the returned function to make Qdrant unreachable: a closed local port."""
    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    def go_down() -> None:
        monkeypatch.setattr(get_settings(), "qdrant_location", None)
        monkeypatch.setattr(get_settings(), "qdrant_url", "http://127.0.0.1:9")
        qdrant.reset_clients()

    yield go_down
    qdrant.reset_clients()


async def test_unreachable_vector_store_is_503_on_every_route_and_leaks_nothing(
    pool, workspace, storage, qdrant_memory, qdrant_down
):
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        up = await client.post(
            "/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")}
        )
        cfg = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        await client.post(f"/configs/{cfg['id']}/index")
        assert await _run_worker(queue, pool, storage) == ["succeeded"]
        ok = await client.post(f"/configs/{cfg['id']}/query", json={"question": "annual leave?"})
        assert ok.status_code == 200 and ok.json()["refused"] is False

        qdrant_down()
        unavailable = {"detail": "vector store 'qdrant' is unavailable; try again"}
        for r in (
            await client.post(f"/configs/{cfg['id']}/query", json={"question": "annual leave?"}),
            await client.get(f"/configs/{cfg['id']}/index"),
            await client.post(f"/configs/{cfg['id']}/index"),
        ):
            assert r.status_code == 503 and r.json() == unavailable, r.text
        gone = await client.delete(f"/documents/{up.json()['id']}")
        assert gone.status_code == 503 and "was not deleted" in gone.json()["detail"]
        assert "127.0.0.1" not in gone.text
        assert (await client.get(f"/documents/{up.json()['id']}")).status_code == 200


async def test_store_outage_during_ingest_is_a_failed_attempt_that_is_retried(
    pool, workspace, storage, qdrant_memory, qdrant_down, monkeypatch
):
    from arq import Retry

    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        await client.post("/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")})
        cfg = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        job_id = (await client.post(f"/configs/{cfg['id']}/index")).json()["job_ids"][0]

        qdrant_down()
        with pytest.raises(Retry):
            await _run_worker(queue, pool, storage)
        async with workspace_tx(pool, workspace.id) as conn:
            job = await conn.fetchrow(
                "select status, attempts, error from jobs where id = $1", job_id
            )
        assert (job["status"], job["attempts"]) == ("queued", 1)
        assert "VectorStoreUnavailable" in job["error"] and "127.0.0.1" not in job["error"]

        # The store comes back: the same job succeeds on its next attempt.
        monkeypatch.setattr(get_settings(), "qdrant_url", None)
        monkeypatch.setattr(get_settings(), "qdrant_location", ":memory:")
        qdrant.reset_clients()
        assert await _run_worker(queue, pool, storage) == ["succeeded"]
        assert (await client.get(f"/configs/{cfg['id']}/index")).json()["status"] == "ready"


@pytest.mark.parametrize(
    "question",
    [
        "   ",
        "\n\t ",
        "what is\x00 the leave policy?",
        "\x00",
        "leave \ud800 policy",  # a lone surrogate: cannot be stored or even encoded
        "\ud83d",
        "\u200b\u200d\ufeff",  # zero-width only: nothing to read
        "\x01\x02 \u200e",  # control and format characters only
    ],
)
async def test_unusable_question_is_422_before_anything_is_spent(
    pool, workspace, storage, question
):
    import json

    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with _client(app, workspace) as client:
        cfg = await _indexed(client, queue, pool, storage)
        r = await client.post(
            f"/configs/{cfg['id']}/query",
            content=json.dumps({"question": question}),  # escapes keep the surrogate on the wire
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 422, r.text
        assert "question" in r.text
    assert await _usage(pool, workspace.id) == []  # no embed_query, no generate
    async with workspace_tx(pool, workspace.id) as conn:
        assert await conn.fetchval("select count(*) from query_logs") == 0


async def test_question_is_trimmed_and_the_length_limit_holds_over_http(pool, workspace, storage):
    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    keyword = {**SPEC, "retriever": {"mode": "keyword", "top_k": 3}}
    async with _client(app, workspace) as client:
        cfg = await _indexed(client, queue, pool, storage, keyword)
        url = f"/configs/{cfg['id']}/query"
        padded = await client.post(url, json={"question": "  annual leave days?  "})
        assert padded.status_code == 200 and padded.json()["refused"] is False
        # The longest allowed question reaches keyword search and comes back cleanly.
        longest = await client.post(url, json={"question": "x" * 4000})
        assert longest.status_code == 200 and longest.json()["refused"] is True
        assert (await client.post(url, json={"question": "x" * 4001})).status_code == 422


class _StatusServer:
    """A local HTTP server answering every request with one status code."""

    def __init__(self, status: int) -> None:
        self.status = status

    async def _handle(self, reader, writer) -> None:
        while (await reader.readline()).strip():
            pass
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
        return f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def __aexit__(self, *exc) -> None:
        self.server.close()
        await self.server.wait_closed()


@pytest.mark.parametrize(
    ("upstream", "status", "detail"),
    [
        (401, 503, "vector store 'qdrant' is not available on this server"),
        (403, 503, "vector store 'qdrant' is not available on this server"),
        (503, 503, "vector store 'qdrant' is unavailable; try again"),
        (400, 500, None),  # our own bad request: an error to fix, not "try again"
    ],
)
async def test_store_refusals_are_not_reported_as_outages(
    pool, workspace, storage, qdrant_memory, monkeypatch, upstream, status, detail
):
    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    queue = QueueStub()
    app = create_app(pool=pool, storage=storage, redis=queue)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
        headers={"Authorization": f"Bearer {workspace.api_key}"},
    )
    async with client, _StatusServer(upstream) as url:
        await client.post("/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")})
        cfg = (await client.post("/configs", json={"name": "qd", "spec": QDRANT_SPEC})).json()
        await client.post(f"/configs/{cfg['id']}/index")
        assert await _run_worker(queue, pool, storage) == ["succeeded"]

        monkeypatch.setattr(get_settings(), "qdrant_location", None)
        monkeypatch.setattr(get_settings(), "qdrant_url", url)
        qdrant.reset_clients()
        try:
            for r in (
                await client.post(f"/configs/{cfg['id']}/query", json={"question": "leave?"}),
                await client.get(f"/configs/{cfg['id']}/index"),
            ):
                assert r.status_code == status, r.text
                if detail is not None:
                    assert r.json() == {"detail": detail}
                assert "secret upstream detail" not in r.text and "127.0.0.1" not in r.text
        finally:
            qdrant.reset_clients()
