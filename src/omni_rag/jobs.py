"""Job table helpers. The `jobs` table, not the queue, is the source of truth
for status, attempts and errors."""

import json
from typing import Any
from uuid import UUID

import asyncpg

from omni_rag.db import workspace_tx

MAX_ERROR_CHARS = 4000


async def create_job(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    kind: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
) -> UUID:
    async with workspace_tx(pool, workspace_id) as conn:
        return await insert_job(conn, workspace_id, kind, payload, max_attempts=max_attempts)


async def insert_job(
    conn: asyncpg.Connection,
    workspace_id: UUID,
    kind: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
) -> UUID:
    """Same as create_job, inside a workspace transaction the caller already holds."""
    job_id: UUID = await conn.fetchval(
        "insert into jobs (workspace_id, kind, payload, max_attempts)"
        " values ($1, $2, $3::jsonb, $4) returning id",
        workspace_id,
        kind,
        json.dumps(payload),
        max_attempts,
    )
    return job_id


async def insert_ingest_job(
    conn: asyncpg.Connection, workspace_id: UUID, document_id: UUID, config_id: UUID
) -> UUID | None:
    """Queue ingestion of one document for one config, unless a job for that pair
    is already queued or running (the partial unique index decides). Returns the
    new job id, or None when an active job already exists."""
    job_id: UUID | None = await conn.fetchval(
        "insert into jobs (workspace_id, kind, payload) values ($1, 'ingest_document', $2::jsonb)"
        " on conflict ((payload->>'document_id'), (payload->>'config_id'))"
        " where kind = 'ingest_document' and status in ('queued', 'running')"
        " do nothing returning id",
        workspace_id,
        json.dumps({"document_id": str(document_id), "config_id": str(config_id)}),
    )
    return job_id


async def start_attempt(pool: asyncpg.Pool, workspace_id: UUID, job_id: UUID) -> int | None:
    """Claim a queued job: mark it running and count the attempt.

    Returns the attempt number, or None when the job is not queued (already
    running, finished, or failed), so a duplicate delivery from the queue does
    nothing. Raises LookupError when the job does not exist in this workspace.
    """
    async with workspace_tx(pool, workspace_id) as conn:
        attempts: int | None = await conn.fetchval(
            "update jobs set status = 'running', attempts = attempts + 1, started_at = now(),"
            " finished_at = null where id = $1 and status = 'queued' returning attempts",
            job_id,
        )
        if attempts is None and not await conn.fetchval("select 1 from jobs where id = $1", job_id):
            raise LookupError(f"job {job_id} not found in workspace {workspace_id}")
    return attempts


async def mark_succeeded(pool: asyncpg.Pool, workspace_id: UUID, job_id: UUID) -> None:
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute(
            "update jobs set status = 'succeeded', error = null, finished_at = now() where id = $1",
            job_id,
        )


async def mark_failed_attempt(
    pool: asyncpg.Pool, workspace_id: UUID, job_id: UUID, error: str, *, count: bool = True
) -> bool:
    """Record a failed attempt of a running job. Returns False when it went back
    to `queued` for a retry, True when it will not run again (attempts exhausted,
    or the job was no longer running and so is left as it is).

    `count=False` gives the attempt back: a long job that was cut off after
    making progress has not used up one of its tries, so it goes back to
    `queued` whatever its attempt number."""
    async with workspace_tx(pool, workspace_id) as conn:
        status: str | None = await conn.fetchval(
            "update jobs set error = $2, finished_at = now(),"
            " attempts = attempts - (case when $3 then 0 else 1 end),"
            " status = case when $3 and attempts >= max_attempts then 'failed' else 'queued' end"
            " where id = $1 and status = 'running' returning status",
            job_id,
            error[:MAX_ERROR_CHARS],
            count,
        )
        if status is None:
            status = await conn.fetchval("select status from jobs where id = $1", job_id)
    if status is None:
        raise LookupError(f"job {job_id} not found in workspace {workspace_id}")
    return status != "queued"


async def fail_job(pool: asyncpg.Pool, workspace_id: UUID, job_id: UUID, error: str) -> None:
    """Fail a job for good, whatever attempts it has left (e.g. it could not be queued)."""
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute(
            "update jobs set status = 'failed', error = $2, finished_at = now()"
            " where id = $1 and status in ('queued', 'running')",
            job_id,
            error[:MAX_ERROR_CHARS],
        )


async def get_job(pool: asyncpg.Pool, workspace_id: UUID, job_id: UUID) -> dict[str, Any] | None:
    async with workspace_tx(pool, workspace_id) as conn:
        row = await conn.fetchrow(
            "select id, kind, payload, status, attempts, max_attempts, error, created_at,"
            " started_at, finished_at from jobs where id = $1",
            job_id,
        )
    if row is None:
        return None
    job = dict(row)
    job["payload"] = json.loads(job["payload"])
    return job
