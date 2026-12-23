"""Ingestion for one (document, config) pair: parse -> chunk -> embed.

Every step is keyed by input + config hash and skips work that already exists,
so retries and re-runs are cheap and configs that share a parser or chunker
reuse each other's output. No DB transaction is held across a parser,
embedder or vector-store call.
"""

import asyncio
import json
from dataclasses import dataclass
from uuid import UUID

import asyncpg

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.registry import IndexStages
from omni_rag.types import ParsedDoc, Storage, VectorItem
from omni_rag.vectorstores import get_vector_store

EMBED_BATCH = 64
INGEST_JOB_KIND = "ingest_document"
EMBED_CLAIM_KIND = "embed_claim"
# Renewed after every batch. Kept far below the job timeout so that a claim whose
# holder died is taken over quickly instead of stalling other jobs.
EMBED_CLAIM_LEASE_SECONDS = 180
EMBED_CLAIM_POLL_SECONDS = 0.5


async def load_spec(pool: asyncpg.Pool, workspace_id: UUID, config_id: UUID) -> PipelineSpec:
    async with workspace_tx(pool, workspace_id) as conn:
        raw = await conn.fetchval("select spec_json from pipeline_configs where id = $1", config_id)
    if raw is None:
        raise LookupError(f"config {config_id} not found")
    return PipelineSpec.model_validate(json.loads(raw))


async def parse_document(
    pool: asyncpg.Pool,
    storage: Storage,
    stages: IndexStages,
    workspace_id: UUID,
    document_id: UUID,
    spec: PipelineSpec,
) -> UUID:
    parser_hash = spec.parser_config_hash
    async with workspace_tx(pool, workspace_id) as conn:
        existing: UUID | None = await conn.fetchval(
            "select id from parsed_docs where document_id = $1 and parser_config_hash = $2",
            document_id,
            parser_hash,
        )
        if existing is not None:
            return existing
        doc = await conn.fetchrow(
            "select source_uri, mime_type from documents where id = $1", document_id
        )
    if doc is None:
        raise LookupError(f"document {document_id} not found")

    data = await storage.get(doc["source_uri"])
    parsed = await asyncio.to_thread(stages.parser.parse, data, doc["mime_type"])

    async with workspace_tx(pool, workspace_id) as conn:
        parsed_id: UUID | None = await conn.fetchval(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text,"
            " layout_json) values ($1, $2, $3, $4, $5::jsonb)"
            " on conflict (document_id, parser_config_hash) do nothing returning id",
            workspace_id,
            document_id,
            parser_hash,
            parsed.text,
            json.dumps(parsed.layout_json()),
        )
        if parsed_id is None:  # another worker got there first
            parsed_id = await conn.fetchval(
                "select id from parsed_docs where document_id = $1 and parser_config_hash = $2",
                document_id,
                parser_hash,
            )
    assert parsed_id is not None
    return parsed_id


async def chunk_document(
    pool: asyncpg.Pool,
    stages: IndexStages,
    workspace_id: UUID,
    document_id: UUID,
    parsed_doc_id: UUID,
    spec: PipelineSpec,
) -> int:
    """Returns the number of chunks for this (parsed doc, chunk config)."""
    chunk_hash = spec.chunk_config_hash
    async with workspace_tx(pool, workspace_id) as conn:
        existing: int = await conn.fetchval(
            "select count(*) from chunks where parsed_doc_id = $1 and chunk_config_hash = $2",
            parsed_doc_id,
            chunk_hash,
        )
        if existing:
            return existing
        row = await conn.fetchrow(
            "select text, layout_json from parsed_docs where id = $1", parsed_doc_id
        )
    if row is None:
        raise LookupError(f"parsed doc {parsed_doc_id} not found")

    parsed = ParsedDoc.from_db(row["text"], json.loads(row["layout_json"]))
    chunks = await asyncio.to_thread(stages.chunker.chunk, parsed)

    async with workspace_tx(pool, workspace_id) as conn:
        await conn.executemany(
            "insert into chunks (workspace_id, document_id, parsed_doc_id, chunk_config_hash,"
            " ordinal, text, metadata_json, token_count)"
            " values ($1, $2, $3, $4, $5, $6, $7::jsonb, $8)"
            " on conflict (parsed_doc_id, chunk_config_hash, ordinal) do nothing",
            [
                (
                    workspace_id,
                    document_id,
                    parsed_doc_id,
                    chunk_hash,
                    c.ordinal,
                    c.text,
                    json.dumps(c.metadata_json()),
                    c.token_count,
                )
                for c in chunks
            ],
        )
    return len(chunks)


async def _claim_embedding(pool: asyncpg.Pool, workspace_id: UUID, key: str) -> UUID | None:
    """Try to become the one caller embedding `key`. Returns a claim id, or None
    when someone else holds a live claim."""
    async with workspace_tx(pool, workspace_id) as conn:
        # The advisory lock only serialises this short check-and-insert.
        await conn.execute("select pg_advisory_xact_lock(hashtext($1))", key)
        await conn.execute(
            "delete from jobs where kind = $1 and payload->>'key' = $2"
            " and started_at < now() - make_interval(secs => $3)",
            EMBED_CLAIM_KIND,
            key,
            float(EMBED_CLAIM_LEASE_SECONDS),
        )
        if await conn.fetchval(
            "select 1 from jobs where kind = $1 and payload->>'key' = $2", EMBED_CLAIM_KIND, key
        ):
            return None
        claim_id: UUID = await conn.fetchval(
            "insert into jobs (workspace_id, kind, payload, status, started_at)"
            " values ($1, $2, $3::jsonb, 'running', now()) returning id",
            workspace_id,
            EMBED_CLAIM_KIND,
            json.dumps({"key": key}),
        )
        return claim_id


async def _release_embedding_claim(pool: asyncpg.Pool, workspace_id: UUID, claim_id: UUID) -> None:
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute("delete from jobs where id = $1", claim_id)


async def embed_document(
    pool: asyncpg.Pool,
    stages: IndexStages,
    workspace_id: UUID,
    document_id: UUID,
    config_id: UUID,
    spec: PipelineSpec,
) -> int:
    """Embeds chunks that have no vector yet. Returns how many were embedded now.

    Two runs can want the same chunks at once (two configs that share parser,
    chunker, embedder and store, or a duplicate delivery). To make sure only one
    pays, a run first takes a claim: a short-lived `embed_claim` row in `jobs`
    keyed by (store, model, document, chunk config). The claim is a row, not a
    lock, so no connection or transaction is held while the embedder or the
    vector store is called. A second run waits for the claim to go, then finds
    nothing left to embed. A claim is renewed after every batch and expires
    after the lease if its owner died.
    """
    embedder = stages.embedder
    store = get_vector_store(spec.vector_store, pool=pool)
    model_key = spec.embedder.registry_key
    await store.ensure_collection(workspace_id, model_key, embedder.dimension)

    key = f"{store.name}:{model_key}:{document_id}:{spec.chunk_config_hash}"
    # The other claimant may be another process, so poll the table.
    while (claim_id := await _claim_embedding(pool, workspace_id, key)) is None:  # noqa: ASYNC110
        await asyncio.sleep(EMBED_CLAIM_POLL_SECONDS)
    try:
        # Read what is missing only after the claim is ours.
        async with workspace_tx(pool, workspace_id) as conn:
            rows = await conn.fetch(
                "select id, text from chunks where document_id = $1 and chunk_config_hash = $2"
                " order by ordinal",
                document_id,
                spec.chunk_config_hash,
            )
        absent = set(await store.missing(workspace_id, model_key, [r["id"] for r in rows]))
        todo = [r for r in rows if r["id"] in absent]
        for start in range(0, len(todo), EMBED_BATCH):
            batch = todo[start : start + EMBED_BATCH]
            result = await embedder.embed([r["text"] for r in batch])
            if len(result.vectors) != len(batch):
                raise RuntimeError(
                    f"embedder returned {len(result.vectors)} vectors for {len(batch)} texts"
                )
            # The money is spent whether or not the store accepts the vectors,
            # so the usage row is written first.
            async with workspace_tx(pool, workspace_id) as conn:
                await conn.execute(
                    "insert into usage_log (workspace_id, kind, model, tokens, cost_usd, config_id,"
                    " document_id) values ($1, 'embed_index', $2, $3, $4, $5, $6)",
                    workspace_id,
                    embedder.model,
                    result.tokens,
                    result.cost_usd,
                    config_id,
                    document_id,
                )
                await conn.execute("update jobs set started_at = now() where id = $1", claim_id)
            await store.upsert(
                workspace_id,
                model_key,
                [
                    VectorItem(r["id"], v, document_id, spec.chunk_config_hash)
                    for r, v in zip(batch, result.vectors, strict=True)
                ],
            )
    finally:
        # Runs even when this task is being cancelled (job timeout, shutdown).
        await asyncio.shield(_release_embedding_claim(pool, workspace_id, claim_id))
    return len(todo)


async def ingest_document(
    pool: asyncpg.Pool,
    storage: Storage,
    stages: IndexStages,
    workspace_id: UUID,
    document_id: UUID,
    config_id: UUID,
) -> None:
    """Parse, chunk and embed one document for one config.

    Progress is per (document, config) and lives in `jobs` and the stage tables;
    `documents.status` is not touched. See `document_states`.
    """
    spec = await load_spec(pool, workspace_id, config_id)
    parsed_id = await parse_document(pool, storage, stages, workspace_id, document_id, spec)
    await chunk_document(pool, stages, workspace_id, document_id, parsed_id, spec)
    await embed_document(pool, stages, workspace_id, document_id, config_id, spec)


@dataclass(frozen=True)
class DocumentState:
    """Where one document stands for one config.

    ready   - parsed and every chunk embedded
    running - an ingest job for it is running
    queued  - an ingest job for it is waiting (or waiting to retry)
    failed  - its last ingest job failed for good; `error` says why
    pending - nothing done and nothing queued: the index needs a build
    """

    document_id: UUID
    filename: str
    state: str
    error: str | None
    n_chunks: int
    n_embedded: int


async def document_states(
    pool: asyncpg.Pool, workspace_id: UUID, config_id: UUID, spec: PipelineSpec | None = None
) -> list[DocumentState]:
    """Each document's state for this config, oldest document first.

    Derived from the stage tables, the jobs table and the vector store: three
    grouped scans joined to `documents`, plus one grouped count from the store,
    so it is cheap enough to run on read.
    """
    if spec is None:
        spec = await load_spec(pool, workspace_id, config_id)
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch(
            "with p as ("
            "  select distinct document_id from parsed_docs where parser_config_hash = $1"
            "), c as ("
            "  select document_id, count(*) as n_chunks from chunks"
            "  where chunk_config_hash = $2 group by document_id"
            "), j as ("
            "  select payload->>'document_id' as document_id,"
            "    bool_or(status = 'succeeded') as ok,"
            "    bool_or(status = 'queued') as queued,"
            "    bool_or(status = 'running') as running,"
            "    bool_or(status = 'failed') as failed,"
            "    (array_agg(error order by created_at desc) filter (where status = 'failed'))[1]"
            "      as failed_error"
            "  from jobs where kind = $4 and payload->>'config_id' = $3 group by 1"
            ")"
            " select d.id, d.filename, p.document_id is not null as parsed,"
            "  coalesce(c.n_chunks, 0) as n_chunks,"
            "  coalesce(j.ok, false) as ok, coalesce(j.queued, false) as queued,"
            "  coalesce(j.running, false) as running, coalesce(j.failed, false) as failed,"
            "  j.failed_error"
            " from documents d"
            " left join p on p.document_id = d.id"
            " left join c on c.document_id = d.id"
            " left join j on j.document_id = d.id::text"
            " order by d.created_at, d.id",
            spec.parser_config_hash,
            spec.chunk_config_hash,
            str(config_id),
            INGEST_JOB_KIND,
        )
    # Outside the transaction: for an external store this is a network call.
    store = get_vector_store(spec.vector_store, pool=pool)
    embedded = await store.count_by_document(
        workspace_id,
        spec.embedder.registry_key,
        spec.chunk_config_hash,
        [r["id"] for r in rows if r["n_chunks"]],
    )
    states: list[DocumentState] = []
    for r in rows:
        n_embedded = embedded.get(r["id"], 0)
        # A document that legitimately yields zero chunks only counts as done
        # once a job for it has succeeded.
        complete = r["parsed"] and n_embedded == r["n_chunks"] and (r["n_chunks"] > 0 or r["ok"])
        if complete:
            state = "ready"
        elif r["running"]:
            state = "running"
        elif r["queued"]:
            state = "queued"
        elif r["failed"]:
            state = "failed"
        else:
            state = "pending"
        states.append(
            DocumentState(
                document_id=r["id"],
                filename=r["filename"],
                state=state,
                error=r["failed_error"] if state == "failed" else None,
                n_chunks=r["n_chunks"],
                n_embedded=n_embedded,
            )
        )
    return states


def index_status_from(states: list[DocumentState]) -> str:
    kinds = {s.state for s in states}
    if kinds & {"queued", "running"}:
        return "building"
    if "failed" in kinds:
        return "failed"
    if "pending" in kinds:
        return "pending"
    return "ready"


async def refresh_index_status(pool: asyncpg.Pool, workspace_id: UUID, config_id: UUID) -> str:
    """Recompute the index row for a config from what is actually in the tables.

    building - some document has a queued or running job
    failed   - nothing is in flight and some document's job failed for good
    pending  - nothing is in flight and some document has never been built
               (for example it was uploaded after the last build)
    ready    - every document is parsed and all its chunks are embedded

    Safe to call on every read: it writes only when the status or count changed.
    """
    states = await document_states(pool, workspace_id, config_id)
    status = index_status_from(states)
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute(
            "insert into indexes (workspace_id, config_id, status, chunk_count, built_at)"
            " values ($1, $2, $3, $4, case when $3 = 'ready' then now() end)"
            " on conflict (config_id) do update set status = excluded.status,"
            " chunk_count = excluded.chunk_count, built_at = excluded.built_at"
            " where indexes.status is distinct from excluded.status"
            " or indexes.chunk_count is distinct from excluded.chunk_count",
            workspace_id,
            config_id,
            status,
            sum(s.n_embedded for s in states),
        )
    return status
