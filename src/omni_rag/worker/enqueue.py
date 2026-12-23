"""Queue an index build: one job per (document, config) pair, so one bad
document fails alone."""

from typing import Any
from uuid import UUID

import asyncpg
from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

from omni_rag.db import workspace_tx
from omni_rag.ingest import document_states, refresh_index_status
from omni_rag.jobs import fail_job, insert_ingest_job
from omni_rag.settings import Settings

INGEST_TASK = "ingest_document_task"


class EnqueueError(RuntimeError):
    """The job queue did not accept the work. The affected jobs are marked failed."""


async def make_redis_pool(settings: Settings) -> ArqRedis:
    return await create_pool(RedisSettings.from_dsn(settings.redis_url))


async def enqueue_ingest_job(
    redis: Any,
    job_id: UUID,
    workspace_id: UUID,
    document_id: UUID,
    config_id: UUID,
    *,
    queue_id: str | None = None,
) -> None:
    """`queue_id` is the id the queue dedups on; it defaults to the job id."""
    await redis.enqueue_job(
        INGEST_TASK,
        str(job_id),
        str(workspace_id),
        str(document_id),
        str(config_id),
        _job_id=queue_id or str(job_id),
    )


async def enqueue_index_build(
    pool: asyncpg.Pool, redis: Any, workspace_id: UUID, config_id: UUID
) -> list[UUID]:
    """Queue ingestion for every document this config still needs.

    Skips documents that are already indexed for the config and documents that
    already have a queued or running job, so calling it twice queues nothing new.
    Returns the ids of the jobs created by this call. `redis` is an ArqRedis
    (anything with a compatible `enqueue_job`).

    Raises LookupError for an unknown config and EnqueueError when the queue
    rejects a job.
    """
    states = await document_states(pool, workspace_id, config_id)
    jobs: list[tuple[UUID, UUID]] = []
    async with workspace_tx(pool, workspace_id) as conn:
        # The partial unique index on active jobs makes the insert safe if another
        # call queued the same document between the read above and here.
        for doc in states:
            if doc.state not in ("pending", "failed"):
                continue
            job_id = await insert_ingest_job(conn, workspace_id, doc.document_id, config_id)
            if job_id is not None:
                jobs.append((job_id, doc.document_id))
    # With nothing to do (no documents, or all indexed) this settles the index at once.
    await refresh_index_status(pool, workspace_id, config_id)

    # Enqueue only after the job rows are committed, so a worker always finds its row.
    for i, (job_id, document_id) in enumerate(jobs):
        try:
            await enqueue_ingest_job(redis, job_id, workspace_id, document_id, config_id)
        except Exception as exc:
            # This job and the ones after it never reached the queue. If this one
            # did get through, the worker skips it because the row is not queued.
            reason = f"could not be queued: {type(exc).__name__}: {exc}"
            for unqueued, _ in jobs[i:]:
                await fail_job(pool, workspace_id, unqueued, reason)
            await refresh_index_status(pool, workspace_id, config_id)
            raise EnqueueError(
                f"job queue unavailable; {len(jobs) - i} of {len(jobs)} jobs were not queued"
            ) from exc
    return [job_id for job_id, _ in jobs]
