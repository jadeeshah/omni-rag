"""Ingestion: idempotent parse/chunk/embed, reuse across configs, retries, index status.

Stages and storage are in-test fakes; the database is real.
"""

import asyncio
import hashlib
import json
from datetime import timedelta
from uuid import UUID

import pytest
from arq import Retry

from omni_rag.config_spec import ChunkerSpec, EmbedderSpec, PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.ingest import (
    document_states,
    embed_document,
    ingest_document,
    parse_document,
    refresh_index_status,
)
from omni_rag.jobs import get_job
from omni_rag.parsers import get_parser
from omni_rag.registry import IndexStages
from omni_rag.types import Chunk, EmbedResult, PageSpan, ParsedDoc
from omni_rag.worker.enqueue import EnqueueError, enqueue_index_build
from omni_rag.worker.settings import ingest_document_task
from omni_rag.worker.sweeper import sweep_stale_jobs, sweep_workspace

MODEL = "fake-ingest"
TABLE = "embeddings_fake_fake_ingest_" + hashlib.md5(f"fake:{MODEL}".encode()).hexdigest()[:8]


class FakeStorage:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes, content_type: str) -> str:
        self.files["mem://" + key] = data
        return "mem://" + key

    async def get(self, source_uri: str) -> bytes:
        return self.files[source_uri]

    async def delete(self, source_uri: str) -> None:
        self.files.pop(source_uri, None)


class FakeParser:
    def __init__(self) -> None:
        self.calls = 0

    def parse(self, data: bytes, mime_type: str) -> ParsedDoc:
        self.calls += 1
        text = data.decode()
        if "BOOM" in text:
            raise ValueError("cannot parse this file")
        return ParsedDoc(text=text, pages=[PageSpan(1, 0, len(text))])


class FakeChunker:
    """Splits every `width` characters."""

    def __init__(self, width: int = 10) -> None:
        self.width, self.calls = width, 0

    def chunk(self, doc: ParsedDoc) -> list[Chunk]:
        self.calls += 1
        starts = range(0, len(doc.text), self.width)
        return [
            Chunk(i, doc.text[s : s + self.width], s, min(s + self.width, len(doc.text)), 3, 1, 1)
            for i, s in enumerate(starts)
        ]


class FakeEmbedder:
    model, dimension = MODEL, 4

    def __init__(self) -> None:
        self.calls, self.texts = 0, 0

    async def embed(self, texts: list[str]) -> EmbedResult:
        self.calls += 1
        self.texts += len(texts)
        return EmbedResult([[1.0, 0.0, 0.0, float(len(t))] for t in texts], len(texts) * 3, 0.001)


def make_stages(width: int = 10) -> IndexStages:
    return IndexStages(parser=FakeParser(), chunker=FakeChunker(width), embedder=FakeEmbedder())


def spec_with(size: int = 64) -> PipelineSpec:
    return PipelineSpec(
        chunker=ChunkerSpec(size=size, overlap=0),
        embedder=EmbedderSpec(provider="fake", model=MODEL),
    )


async def add_document(pool, storage: FakeStorage, ws_id: UUID, name: str, text: str) -> UUID:
    uri = await storage.put(f"{ws_id}/{name}", text.encode(), "text/plain")
    async with workspace_tx(pool, ws_id) as conn:
        return await conn.fetchval(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, $2, $3, 'text/plain', $2, $4) returning id",
            ws_id,
            name,
            uri,
            len(text),
        )


async def add_config(pool, ws_id: UUID, spec: PipelineSpec) -> UUID:
    async with workspace_tx(pool, ws_id) as conn:
        return await conn.fetchval(
            "insert into pipeline_configs (workspace_id, name, spec_json, spec_hash)"
            " values ($1, 'cfg', $2::jsonb, $3) returning id",
            ws_id,
            json.dumps(spec.canonical()),
            spec.spec_hash,
        )


async def counts(pool, ws_id: UUID) -> dict[str, int]:
    async with workspace_tx(pool, ws_id) as conn:
        return {
            "parsed": await conn.fetchval("select count(*) from parsed_docs"),
            "chunks": await conn.fetchval("select count(*) from chunks"),
            "embeddings": await conn.fetchval(f"select count(*) from {TABLE}"),
            "usage": await conn.fetchval(
                "select count(*) from usage_log where kind = 'embed_index'"
            ),
        }


async def index_row(pool, ws_id: UUID, config_id: UUID):
    async with workspace_tx(pool, ws_id) as conn:
        return await conn.fetchrow("select * from indexes where config_id = $1", config_id)


async def doc_row(pool, ws_id: UUID, document_id: UUID):
    async with workspace_tx(pool, ws_id) as conn:
        return await conn.fetchrow("select status, error from documents where id = $1", document_id)


async def states(pool, ws_id: UUID, config_id: UUID) -> dict[UUID, str]:
    return {s.document_id: s.state for s in await document_states(pool, ws_id, config_id)}


async def job_rows(pool, ws_id: UUID, kind: str = "ingest_document"):
    async with workspace_tx(pool, ws_id) as conn:
        return await conn.fetch(
            "select id, status, attempts, error, payload->>'document_id' as document_id"
            " from jobs where kind = $1 order by created_at, id",
            kind,
        )


class FakeRedis:
    """Records enqueued jobs; optionally fails from the nth call on."""

    def __init__(self, fail_from: int | None = None) -> None:
        self.enqueued: list[tuple[str, ...]] = []
        self.queue_ids: list[str] = []
        self.fail_from = fail_from

    async def enqueue_job(self, name: str, *args: str, _job_id: str) -> None:
        if self.fail_from is not None and len(self.enqueued) >= self.fail_from:
            raise ConnectionError("redis is down")
        self.enqueued.append((name, *args))
        self.queue_ids.append(_job_id)

    def ctx(self, pool, storage, stages) -> dict:
        return {"pool": pool, "storage": storage, "resolve_stages": lambda spec: stages}

    async def run_last(self, ctx) -> str:
        _name, job_id, ws_id, document_id, cfg = self.enqueued[-1]
        return await ingest_document_task(ctx, job_id, ws_id, document_id, cfg)


async def run_task_until_done(ctx, job_id, ws_id, document_id, config_id) -> tuple[str, int]:
    """Stand in for arq: call the task again each time it asks for a retry."""
    retries = 0
    while True:
        try:
            status = await ingest_document_task(
                ctx, str(job_id), str(ws_id), str(document_id), str(config_id)
            )
            return status, retries
        except Retry:
            retries += 1
            assert retries < 10, "task never stopped retrying"


async def test_happy_path_writes_every_stage_and_index_becomes_ready(pool, workspace):
    storage, stages = FakeStorage(), make_stages()
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "x" * 35)
    config_id = await add_config(pool, workspace.id, spec_with())

    await ingest_document(pool, storage, stages, workspace.id, doc_id, config_id)

    assert await counts(pool, workspace.id) == {
        "parsed": 1,
        "chunks": 4,
        "embeddings": 4,
        "usage": 1,
    }
    assert await states(pool, workspace.id, config_id) == {doc_id: "ready"}
    # Progress is per (document, config); the document row itself is not rewritten.
    assert (await doc_row(pool, workspace.id, doc_id))["status"] == "uploaded"
    assert await refresh_index_status(pool, workspace.id, config_id) == "ready"
    index = await index_row(pool, workspace.id, config_id)
    assert index["chunk_count"] == 4 and index["built_at"] is not None

    async with workspace_tx(pool, workspace.id) as conn:
        chunk = await conn.fetchrow("select * from chunks where ordinal = 3")
        usage = await conn.fetchrow("select * from usage_log")
        layout = await conn.fetchval("select layout_json from parsed_docs")
    assert chunk["text"] == "x" * 5 and chunk["token_count"] == 3
    assert json.loads(chunk["metadata_json"])["char_start"] == 30
    assert json.loads(layout)["pages"] == [[1, 0, 35]]
    assert usage["model"] == MODEL and usage["tokens"] == 12
    assert usage["config_id"] == config_id and usage["document_id"] == doc_id


async def test_rerun_does_no_new_work(pool, workspace):
    storage, stages = FakeStorage(), make_stages()
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "y" * 25)
    config_id = await add_config(pool, workspace.id, spec_with())

    await ingest_document(pool, storage, stages, workspace.id, doc_id, config_id)
    before = await counts(pool, workspace.id)
    await ingest_document(pool, storage, stages, workspace.id, doc_id, config_id)

    assert (stages.parser.calls, stages.chunker.calls, stages.embedder.calls) == (1, 1, 1)
    assert await counts(pool, workspace.id) == before


async def test_embedding_runs_in_batches_with_one_usage_row_each(pool, workspace, monkeypatch):
    monkeypatch.setattr("omni_rag.ingest.EMBED_BATCH", 2)
    storage, stages = FakeStorage(), make_stages()
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "z" * 50)
    config_id = await add_config(pool, workspace.id, spec_with())

    await ingest_document(pool, storage, stages, workspace.id, doc_id, config_id)

    assert stages.embedder.calls == 3 and stages.embedder.texts == 5
    assert (await counts(pool, workspace.id))["usage"] == 3


async def test_config_with_same_parser_reuses_parsed_doc(pool, workspace):
    storage = FakeStorage()
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "w" * 40)
    first, second = spec_with(64), spec_with(128)
    assert first.parser_config_hash == second.parser_config_hash
    assert first.chunk_config_hash != second.chunk_config_hash
    cfg_a = await add_config(pool, workspace.id, first)
    cfg_b = await add_config(pool, workspace.id, second)
    parser, embedder = FakeParser(), FakeEmbedder()

    await ingest_document(
        pool, storage, IndexStages(parser, FakeChunker(10), embedder), workspace.id, doc_id, cfg_a
    )
    await ingest_document(
        pool, storage, IndexStages(parser, FakeChunker(20), embedder), workspace.id, doc_id, cfg_b
    )

    assert parser.calls == 1
    assert await counts(pool, workspace.id) == {
        "parsed": 1,
        "chunks": 6,
        "embeddings": 6,
        "usage": 2,
    }
    # The older config's chunks are untouched and both indexes are complete.
    assert await refresh_index_status(pool, workspace.id, cfg_a) == "ready"
    assert await refresh_index_status(pool, workspace.id, cfg_b) == "ready"
    assert (await index_row(pool, workspace.id, cfg_a))["chunk_count"] == 4
    assert (await index_row(pool, workspace.id, cfg_b))["chunk_count"] == 2


async def test_index_is_not_ready_until_every_document_is_done(pool, workspace):
    storage, stages = FakeStorage(), make_stages()
    first = await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    second = await add_document(pool, storage, workspace.id, "b.txt", "b" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())

    await ingest_document(pool, storage, stages, workspace.id, first, config_id)

    # The second document has no work and no job: the index needs a build.
    assert await refresh_index_status(pool, workspace.id, config_id) == "pending"
    assert (await index_row(pool, workspace.id, config_id))["built_at"] is None
    assert await states(pool, workspace.id, config_id) == {first: "ready", second: "pending"}


async def test_upload_after_a_build_flips_the_index_to_pending(pool, workspace):
    storage, stages, redis = FakeStorage(), make_stages(), FakeRedis()
    first = await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())
    await enqueue_index_build(pool, redis, workspace.id, config_id)
    assert await redis.run_last(redis.ctx(pool, storage, stages)) == "succeeded"
    assert (await index_row(pool, workspace.id, config_id))["status"] == "ready"
    built_at = (await index_row(pool, workspace.id, config_id))["built_at"]

    # Reading the status again changes nothing while nothing changed.
    assert await refresh_index_status(pool, workspace.id, config_id) == "ready"
    assert (await index_row(pool, workspace.id, config_id))["built_at"] == built_at

    late = await add_document(pool, storage, workspace.id, "late.txt", "l" * 12)

    assert await refresh_index_status(pool, workspace.id, config_id) == "pending"
    assert (await index_row(pool, workspace.id, config_id))["built_at"] is None
    assert await states(pool, workspace.id, config_id) == {first: "ready", late: "pending"}

    # The next build queues only the new document.
    new_jobs = await enqueue_index_build(pool, redis, workspace.id, config_id)
    assert len(new_jobs) == 1 and redis.enqueued[-1][3] == str(late)
    assert await redis.run_last(redis.ctx(pool, storage, stages)) == "succeeded"
    assert (await index_row(pool, workspace.id, config_id))["status"] == "ready"
    assert stages.parser.calls == 2  # one per document, never twice for the first


async def test_build_with_no_documents_settles_at_once(pool, workspace):
    redis = FakeRedis()
    config_id = await add_config(pool, workspace.id, spec_with())

    assert await enqueue_index_build(pool, redis, workspace.id, config_id) == []

    index = await index_row(pool, workspace.id, config_id)
    assert index["status"] == "ready" and index["chunk_count"] == 0
    assert redis.enqueued == []


async def test_second_build_request_queues_no_duplicate_jobs(pool, workspace):
    storage, redis = FakeStorage(), FakeRedis()
    await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())

    first = await enqueue_index_build(pool, redis, workspace.id, config_id)
    second = await enqueue_index_build(pool, redis, workspace.id, config_id)

    assert len(first) == 1 and second == []
    assert len(redis.enqueued) == 1
    assert [r["status"] for r in await job_rows(pool, workspace.id)] == ["queued"]


async def test_duplicate_delivery_of_a_job_does_nothing(pool, workspace):
    storage, stages, redis = FakeStorage(), make_stages(), FakeRedis()
    await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())
    await enqueue_index_build(pool, redis, workspace.id, config_id)
    ctx = redis.ctx(pool, storage, stages)

    assert await redis.run_last(ctx) == "succeeded"
    assert await redis.run_last(ctx) == "skipped"

    assert stages.parser.calls == 1
    (job,) = await job_rows(pool, workspace.id)
    assert job["status"] == "succeeded" and job["attempts"] == 1


async def test_queue_failure_part_way_fails_the_unqueued_jobs(pool, workspace):
    storage, stages = FakeStorage(), make_stages()
    redis = FakeRedis(fail_from=1)
    for name in ("a.txt", "b.txt", "c.txt"):
        await add_document(pool, storage, workspace.id, name, name[0] * 12)
    config_id = await add_config(pool, workspace.id, spec_with())

    with pytest.raises(EnqueueError, match="2 of 3"):
        await enqueue_index_build(pool, redis, workspace.id, config_id)

    rows = await job_rows(pool, workspace.id)
    assert sorted(r["status"] for r in rows) == ["failed", "failed", "queued"]
    assert all("could not be queued" in r["error"] for r in rows if r["status"] == "failed")
    (queued,) = [r for r in rows if r["status"] == "queued"]
    assert str(queued["id"]) == redis.enqueued[0][1]  # the one the queue accepted
    # One job is genuinely in the queue, so the index is building, not stuck.
    assert (await index_row(pool, workspace.id, config_id))["status"] == "building"
    assert await redis.run_last(redis.ctx(pool, storage, stages)) == "succeeded"
    assert (await index_row(pool, workspace.id, config_id))["status"] == "failed"

    # Asking again once the queue is back retries exactly the two that failed.
    redis.fail_from = None
    assert len(await enqueue_index_build(pool, redis, workspace.id, config_id)) == 2
    assert (await index_row(pool, workspace.id, config_id))["status"] == "building"


class SlowEmbedder:
    """Blocks inside embed() until released, so a test can interleave or cancel."""

    model, dimension = MODEL, 4

    def __init__(self) -> None:
        self.calls, self.texts = 0, 0
        self.entered, self.release = asyncio.Event(), asyncio.Event()

    async def embed(self, texts: list[str]) -> EmbedResult:
        self.calls += 1
        self.texts += len(texts)
        self.entered.set()
        await self.release.wait()
        return EmbedResult([[1.0, 0.0, 0.0, float(len(t))] for t in texts], len(texts), 0.001)


async def test_cancelled_job_is_requeued_and_recovered_by_the_sweeper(pool, workspace):
    storage, redis, embedder = FakeStorage(), FakeRedis(), SlowEmbedder()
    stages = IndexStages(FakeParser(), FakeChunker(), embedder)
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())
    (job_id,) = await enqueue_index_build(pool, redis, workspace.id, config_id)
    ctx = redis.ctx(pool, storage, stages)

    # What arq's job timeout does: cancel the task while it is mid-embedding.
    task = asyncio.create_task(redis.run_last(ctx))
    await asyncio.wait_for(embedder.entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "queued" and job["attempts"] == 1
    assert "cancelled" in job["error"]
    assert await states(pool, workspace.id, config_id) == {doc_id: "queued"}
    assert await job_rows(pool, workspace.id, "embed_claim") == []  # claim released

    # A fresh queued row is left alone; a stale one is re-enqueued under a new queue id.
    assert await sweep_workspace(pool, redis, workspace.id) == {"requeued": 0, "failed": 0}
    swept = await sweep_workspace(pool, redis, workspace.id, queued_stale_after=timedelta(0))
    assert swept == {"requeued": 1, "failed": 0}
    assert redis.queue_ids[-1] == f"{job_id}:sweep1"

    embedder.release.set()
    assert await redis.run_last(ctx) == "succeeded"
    assert (await index_row(pool, workspace.id, config_id))["status"] == "ready"


async def test_cancellation_on_the_last_attempt_fails_the_job_and_the_index(pool, workspace):
    storage, redis, embedder = FakeStorage(), FakeRedis(), SlowEmbedder()
    stages = IndexStages(FakeParser(), FakeChunker(), embedder)
    await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())
    (job_id,) = await enqueue_index_build(pool, redis, workspace.id, config_id)
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute("update jobs set attempts = 2 where id = $1", job_id)

    task = asyncio.create_task(redis.run_last(redis.ctx(pool, storage, stages)))
    await asyncio.wait_for(embedder.entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "failed" and job["attempts"] == 3
    assert (await index_row(pool, workspace.id, config_id))["status"] == "failed"


async def _make_running_and_stale(pool, ws_id: UUID, job_id: UUID, attempts: int) -> None:
    async with workspace_tx(pool, ws_id) as conn:
        await conn.execute(
            "update jobs set status = 'running', attempts = $2,"
            " started_at = now() - interval '2 hours' where id = $1",
            job_id,
            attempts,
        )


async def test_sweeper_releases_jobs_whose_worker_died(pool, workspace):
    storage, stages, redis = FakeStorage(), make_stages(), FakeRedis()
    retryable = await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    exhausted = await add_document(pool, storage, workspace.id, "b.txt", "b" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())
    job_a, job_b = await enqueue_index_build(pool, redis, workspace.id, config_id)
    await _make_running_and_stale(pool, workspace.id, job_a, attempts=1)
    await _make_running_and_stale(pool, workspace.id, job_b, attempts=3)
    before = len(redis.enqueued)

    assert await sweep_workspace(pool, redis, workspace.id) == {"requeued": 1, "failed": 1}

    assert len(redis.enqueued) == before + 1
    assert redis.enqueued[-1][1] == str(job_a) and redis.queue_ids[-1] == f"{job_a}:sweep1"
    assert (await get_job(pool, workspace.id, job_a))["status"] == "queued"
    dead = await get_job(pool, workspace.id, job_b)
    assert dead["status"] == "failed" and "stopped responding" in dead["error"]
    assert await states(pool, workspace.id, config_id) == {retryable: "queued", exhausted: "failed"}

    assert await redis.run_last(redis.ctx(pool, storage, stages)) == "succeeded"
    assert (await index_row(pool, workspace.id, config_id))["status"] == "failed"
    # A job that is running and recent is not touched.
    assert await sweep_workspace(pool, redis, workspace.id) == {"requeued": 0, "failed": 0}


async def test_sweeper_requeues_rows_that_never_reached_the_queue(pool, workspace):
    storage, redis = FakeStorage(), FakeRedis()
    await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    config_id = await add_config(pool, workspace.id, spec_with())
    (job_id,) = await enqueue_index_build(pool, redis, workspace.id, config_id)
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute(
            "update jobs set created_at = now() - interval '1 hour' where id = $1", job_id
        )

    assert await sweep_workspace(pool, redis, workspace.id) == {"requeued": 1, "failed": 0}
    assert redis.queue_ids[-1] == f"{job_id}:sweep0"


async def test_sweep_covers_every_workspace_with_active_jobs(pool, make_workspace, admin_conn):
    if not await admin_conn.fetchval(
        "select 1 from pg_proc where proname = 'workspaces_with_active_jobs'"
    ):
        pytest.skip("migration does not define workspaces_with_active_jobs() yet")
    a, b = await make_workspace(), await make_workspace()
    storage, redis = FakeStorage(), FakeRedis()
    stale_jobs = []
    for ws in (a, b):
        await add_document(pool, storage, ws.id, "a.txt", "a" * 12)
        config_id = await add_config(pool, ws.id, spec_with())
        (job_id,) = await enqueue_index_build(pool, redis, ws.id, config_id)
        await _make_running_and_stale(pool, ws.id, job_id, attempts=1)
        stale_jobs.append(str(job_id))
    before = len(redis.enqueued)

    total = await sweep_stale_jobs(pool, redis)

    assert total["requeued"] >= 2
    assert {call[1] for call in redis.enqueued[before:]} >= set(stale_jobs)


async def test_concurrent_embedding_of_the_same_chunks_pays_once(pool, workspace, monkeypatch):
    monkeypatch.setattr("omni_rag.ingest.EMBED_CLAIM_POLL_SECONDS", 0.01)
    storage, embedder = FakeStorage(), SlowEmbedder()
    stages = IndexStages(FakeParser(), FakeChunker(), embedder)
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "a" * 35)
    # Two configs that differ only in the generator share parser, chunker and embedder.
    spec_a = spec_with()
    spec_b = spec_a.model_copy(
        update={"generator": spec_a.generator.model_copy(update={"max_tokens": 99})}
    )
    assert spec_a.chunk_config_hash == spec_b.chunk_config_hash
    cfg_a = await add_config(pool, workspace.id, spec_a)
    cfg_b = await add_config(pool, workspace.id, spec_b)
    parsed = await parse_document(pool, storage, stages, workspace.id, doc_id, spec_a)
    from omni_rag.ingest import chunk_document

    await chunk_document(pool, stages, workspace.id, doc_id, parsed, spec_a)

    first = asyncio.create_task(embed_document(pool, stages, workspace.id, doc_id, cfg_a, spec_a))
    await asyncio.wait_for(embedder.entered.wait(), 5)
    second = asyncio.create_task(embed_document(pool, stages, workspace.id, doc_id, cfg_b, spec_b))
    await asyncio.sleep(0.1)  # the second run is now waiting on the claim
    assert embedder.calls == 1
    embedder.release.set()

    assert sorted(await asyncio.gather(first, second)) == [0, 4]
    assert (embedder.calls, embedder.texts) == (1, 4)
    assert await counts(pool, workspace.id) == {
        "parsed": 1,
        "chunks": 4,
        "embeddings": 4,
        "usage": 1,
    }
    assert await job_rows(pool, workspace.id, "embed_claim") == []


async def test_dead_embedding_claim_expires(pool, workspace, monkeypatch):
    monkeypatch.setattr("omni_rag.ingest.EMBED_CLAIM_POLL_SECONDS", 0.01)
    storage, stages = FakeStorage(), make_stages()
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "a" * 12)
    spec = spec_with()
    config_id = await add_config(pool, workspace.id, spec)
    key = f"pgvector:{spec.embedder.registry_key}:{doc_id}:{spec.chunk_config_hash}"
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute(
            "insert into jobs (workspace_id, kind, payload, status, started_at)"
            " values ($1, 'embed_claim', $2::jsonb, 'running', now() - interval '1 day')",
            workspace.id,
            json.dumps({"key": key}),
        )

    await asyncio.wait_for(
        ingest_document(pool, storage, stages, workspace.id, doc_id, config_id), 5
    )

    assert (await counts(pool, workspace.id))["embeddings"] == 2
    assert await job_rows(pool, workspace.id, "embed_claim") == []  # the dead claim was replaced


async def test_nul_bytes_in_a_document_do_not_break_ingestion(pool, workspace):
    storage = FakeStorage()
    spec = spec_with()
    stages = IndexStages(get_parser(spec.parser), FakeChunker(), FakeEmbedder())
    text = "# Ti\x00tle\n\nbefore\x00after"
    uri = await storage.put(f"{workspace.id}/nul.md", text.encode(), "text/markdown")
    async with workspace_tx(pool, workspace.id) as conn:
        doc_id = await conn.fetchval(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, 'nul.md', $2, 'text/markdown', 'nul', $3) returning id",
            workspace.id,
            uri,
            len(text),
        )

    await parse_document(pool, storage, stages, workspace.id, doc_id, spec)

    async with workspace_tx(pool, workspace.id) as conn:
        row = await conn.fetchrow("select text, layout_json from parsed_docs")
    assert row["text"] == text.replace("\x00", "\ufffd") and len(row["text"]) == len(text)
    assert json.loads(row["layout_json"])["headings"] == [[1, "Ti\ufffdtle", 0]]


async def test_enqueued_build_with_bad_document_fails_alone_after_three_attempts(pool, workspace):
    storage, stages, redis = FakeStorage(), make_stages(), FakeRedis()
    good = await add_document(pool, storage, workspace.id, "good.txt", "g" * 30)
    bad = await add_document(pool, storage, workspace.id, "bad.txt", "BOOM")
    config_id = await add_config(pool, workspace.id, spec_with())

    job_ids = await enqueue_index_build(pool, redis, workspace.id, config_id)

    assert len(job_ids) == 2 and len(redis.enqueued) == 2
    assert redis.queue_ids == [str(j) for j in job_ids]
    assert all(call[0] == "ingest_document_task" for call in redis.enqueued)
    assert (await index_row(pool, workspace.id, config_id))["status"] == "building"

    ctx = {"pool": pool, "storage": storage, "resolve_stages": lambda spec: stages}
    outcome = {}
    for _name, job_id, ws_id, document_id, cfg in redis.enqueued:
        outcome[UUID(document_id)] = (
            UUID(job_id),
            *await run_task_until_done(ctx, job_id, ws_id, document_id, cfg),
        )

    good_job, good_status, good_retries = outcome[good]
    bad_job, bad_status, bad_retries = outcome[bad]
    assert (good_status, good_retries) == ("succeeded", 0)
    assert (bad_status, bad_retries) == ("failed", 2)

    job = await get_job(pool, workspace.id, bad_job)
    assert job["status"] == "failed" and job["attempts"] == 3
    assert job["error"] == "ValueError: cannot parse this file"
    assert job["payload"] == {"document_id": str(bad), "config_id": str(config_id)}
    assert (await get_job(pool, workspace.id, good_job))["status"] == "succeeded"

    by_doc = {s.document_id: s for s in await document_states(pool, workspace.id, config_id)}
    assert by_doc[bad].state == "failed" and "cannot parse" in by_doc[bad].error
    assert by_doc[good].state == "ready" and by_doc[good].error is None
    assert (await counts(pool, workspace.id))["embeddings"] == 3
    assert (await index_row(pool, workspace.id, config_id))["status"] == "failed"


async def test_transient_failure_retries_then_succeeds(pool, workspace):
    class FlakyParser(FakeParser):
        def parse(self, data: bytes, mime_type: str) -> ParsedDoc:
            if self.calls == 0:
                self.calls += 1
                raise TimeoutError("storage hiccup")
            return super().parse(data, mime_type)

    storage = FakeStorage()
    stages = IndexStages(FlakyParser(), FakeChunker(), FakeEmbedder())
    doc_id = await add_document(pool, storage, workspace.id, "a.txt", "t" * 15)
    config_id = await add_config(pool, workspace.id, spec_with())

    class Recorder:
        async def enqueue_job(self, *args: str, _job_id: str) -> None:
            self.args = args

    redis = Recorder()
    (job_id,) = await enqueue_index_build(pool, redis, workspace.id, config_id)
    ctx = {"pool": pool, "storage": storage, "resolve_stages": lambda spec: stages}

    status, retries = await run_task_until_done(ctx, job_id, workspace.id, doc_id, config_id)

    assert (status, retries) == ("succeeded", 1)
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "succeeded" and job["attempts"] == 2 and job["error"] is None
    assert (await index_row(pool, workspace.id, config_id))["status"] == "ready"


async def test_empty_document_counts_as_done_once_its_job_succeeds(pool, workspace):
    class Recorder:
        async def enqueue_job(self, *args: str, _job_id: str) -> None:
            pass

    storage, stages = FakeStorage(), make_stages()
    doc_id = await add_document(pool, storage, workspace.id, "empty.txt", "")
    config_id = await add_config(pool, workspace.id, spec_with())
    (job_id,) = await enqueue_index_build(pool, Recorder(), workspace.id, config_id)
    ctx = {"pool": pool, "storage": storage, "resolve_stages": lambda spec: stages}

    status, _ = await run_task_until_done(ctx, job_id, workspace.id, doc_id, config_id)

    assert status == "succeeded"
    index = await index_row(pool, workspace.id, config_id)
    assert index["status"] == "ready" and index["chunk_count"] == 0


async def test_enqueue_rejects_a_config_from_another_workspace(pool, make_workspace):
    class Recorder:
        calls = 0

        async def enqueue_job(self, *args: str, _job_id: str) -> None:
            self.calls += 1

    a, b = await make_workspace(), await make_workspace()
    storage, redis = FakeStorage(), Recorder()
    await add_document(pool, storage, b.id, "b.txt", "b" * 10)
    config_a = await add_config(pool, a.id, spec_with())

    with pytest.raises(LookupError):
        await enqueue_index_build(pool, redis, b.id, config_a)
    assert redis.calls == 0


async def test_ingest_cannot_touch_another_workspaces_document(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    storage, stages = FakeStorage(), make_stages()
    doc_a = await add_document(pool, storage, a.id, "a.txt", "a" * 10)
    config_b = await add_config(pool, b.id, spec_with())

    with pytest.raises(LookupError):
        await ingest_document(pool, storage, stages, b.id, doc_a, config_b)

    assert stages.parser.calls == 0
    assert (await doc_row(pool, a.id, doc_a))["status"] == "uploaded"
