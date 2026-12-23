"""Recover ingest jobs the queue lost.

Two ways a job row can be stranded:
- `queued` but nothing in the queue will run it (the process died between
  committing the row and enqueueing, or a job timed out and went back to
  `queued`; the queue does not retry timeouts);
- `running` but its worker died without recording an outcome.

The sweeper runs on a schedule inside the worker, turns stale `running` rows
into a failed attempt, and re-enqueues stale `queued` rows. Re-enqueueing a row
that is in fact still in the queue is harmless: `start_attempt` only claims
rows that are `queued`, so the second delivery does nothing.
"""

import logging
from datetime import timedelta
from typing import Any
from uuid import UUID

import asyncpg

from omni_rag.db import workspace_tx
from omni_rag.evalsets.generate import GENERATE_JOB_KIND
from omni_rag.ingest import INGEST_JOB_KIND, refresh_index_status
from omni_rag.jobs import mark_failed_attempt
from omni_rag.worker.enqueue import enqueue_ingest_job

logger = logging.getLogger(__name__)

JOB_TIMEOUT_SECONDS = 900
# Longer than the longest retry backoff (300 s), so a job waiting for its retry
# is not picked up early.
QUEUED_STALE_AFTER = timedelta(minutes=30)
RUNNING_STALE_AFTER = timedelta(seconds=JOB_TIMEOUT_SECONDS + 120)
# Far longer than any retry backoff, and long enough to sit out an ordinary
# backlog: a generation job still `queued` after this was lost on its way to
# the queue (or its retry was), and nothing will ever pick it up.
GENERATION_QUEUED_STALE_AFTER = timedelta(hours=2)


async def sweep_workspace(
    pool: asyncpg.Pool,
    redis: Any,
    workspace_id: UUID,
    *,
    queued_stale_after: timedelta = QUEUED_STALE_AFTER,
    running_stale_after: timedelta = RUNNING_STALE_AFTER,
    generation_queued_stale_after: timedelta = GENERATION_QUEUED_STALE_AFTER,
) -> dict[str, int]:
    """Returns how many jobs were re-enqueued and how many were failed for good."""
    async with workspace_tx(pool, workspace_id) as conn:
        stuck = await conn.fetch(
            "select id, payload->>'config_id' as config_id from jobs"
            " where kind = $1 and status = 'running' and started_at < now() - $2::interval",
            INGEST_JOB_KIND,
            running_stale_after,
        )
        # Eval generation keeps its progress in the job payload and is not
        # re-run by the sweeper: a run whose worker died, or a job that never
        # reached the queue, is failed for good. A new generate request picks up
        # the passages it had not covered. (While such a job is still counted as
        # active it also blocks new requests for its eval set.)
        dead_generation = await conn.fetch(
            "update jobs set status = 'failed', finished_at = now(), error = case status"
            "  when 'running' then 'worker stopped responding (no result recorded)'"
            "  else 'never picked up by a worker (lost on its way to the queue)' end"
            " where kind = $1 and ("
            "  (status = 'running' and started_at < now() - $2::interval)"
            "  or (status = 'queued'"
            "      and coalesce(finished_at, created_at) < now() - $3::interval))"
            " returning id",
            GENERATE_JOB_KIND,
            running_stale_after,
            generation_queued_stale_after,
        )
    released: list[UUID] = []  # back to queued; known not to be running
    failed = len(dead_generation)
    for row in stuck:
        final = await mark_failed_attempt(
            pool, workspace_id, row["id"], "worker stopped responding (no result recorded)"
        )
        if final:
            failed += 1
        else:
            released.append(row["id"])

    async with workspace_tx(pool, workspace_id) as conn:
        # Stale since the last attempt ended, or since creation if it never ran.
        stale = await conn.fetch(
            "select id, attempts, payload->>'document_id' as document_id,"
            " payload->>'config_id' as config_id from jobs"
            " where kind = $1 and status = 'queued'"
            " and (id = any($3::uuid[])"
            "  or coalesce(finished_at, created_at) < now() - $2::interval)",
            INGEST_JOB_KIND,
            queued_stale_after,
            released,
        )
    for row in stale:
        # A fresh queue id per attempt: the queue would ignore the original id
        # while it still remembers that job's result.
        await enqueue_ingest_job(
            redis,
            row["id"],
            workspace_id,
            UUID(row["document_id"]),
            UUID(row["config_id"]),
            queue_id=f"{row['id']}:sweep{row['attempts']}",
        )
    for config_id in {r["config_id"] for r in stuck} | {r["config_id"] for r in stale}:
        try:
            await refresh_index_status(pool, workspace_id, UUID(config_id))
        except LookupError:  # the config was deleted; its jobs fail on their own
            logger.info("sweeper: config %s no longer exists", config_id)
        except Exception:
            # For example its vector store is unreachable. One config must not
            # stop the sweep; the status is recomputed on the next read.
            logger.exception("sweeper: could not refresh index status for config %s", config_id)
    return {"requeued": len(stale), "failed": failed}


async def sweep_stale_jobs(pool: asyncpg.Pool, redis: Any) -> dict[str, int]:
    """Sweep every workspace that has queued or running jobs.

    The app role cannot list other tenants' rows, so the list of workspaces comes
    from the SECURITY DEFINER function `workspaces_with_active_jobs()`, which
    returns ids only. Everything else runs under row-level security.
    """
    async with pool.acquire() as conn:
        workspace_ids = [
            r["workspace_id"]
            for r in await conn.fetch("select workspaces_with_active_jobs() as workspace_id")
        ]
    total = {"requeued": 0, "failed": 0}
    for workspace_id in workspace_ids:
        try:
            result = await sweep_workspace(pool, redis, workspace_id)
        except Exception:
            logger.exception("sweep failed for workspace %s", workspace_id)
            continue
        total = {k: total[k] + result[k] for k in total}
    if any(total.values()):
        logger.warning("sweeper: %s", total)
    return total


async def sweep_task(ctx: dict[str, Any]) -> dict[str, int]:
    return await sweep_stale_jobs(ctx["pool"], ctx["redis"])
