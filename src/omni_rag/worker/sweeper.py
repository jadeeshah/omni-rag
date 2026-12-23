"""Recover jobs the queue lost (ingest, eval generation and eval runs).

Two ways a job row can be stranded:
- `queued` but nothing in the queue will run it (the process died between
  committing the row and enqueueing, or a job timed out and went back to
  `queued`; the queue does not retry timeouts);
- `running` but its worker died without recording an outcome.

The sweeper runs on a schedule inside the worker, turns stale `running` rows
into a failed attempt (ingest) or a failed job (eval generation), and
re-enqueues stale `queued` rows. Re-enqueueing a row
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
from omni_rag.jobs import fail_job, mark_failed_attempt
from omni_rag.worker.enqueue import enqueue_ingest_job
from omni_rag.worker.evalgen import GENERATE_TASK
from omni_rag.worker.evalrun import EVAL_RUN_RUNNING_STALE_AFTER, sweep_eval_runs

logger = logging.getLogger(__name__)

JOB_TIMEOUT_SECONDS = 900
# Longer than the longest retry backoff (300 s), so a job waiting for its retry
# is not picked up early.
QUEUED_STALE_AFTER = timedelta(minutes=30)
RUNNING_STALE_AFTER = timedelta(seconds=JOB_TIMEOUT_SECONDS + 120)
# A generation job still `queued` after this was lost on its way to the queue
# (or its retry was). Longer than the task's longest retry backoff (300 s), so a
# job waiting for its retry is left alone; short, because while the job counts
# as active it blocks new generate requests for its eval set. Such a job is put
# back on the queue: it is safe to deliver twice (`start_attempt` claims a
# queued row once, and the job resumes from its stored plan). After
# GENERATION_MAX_SWEEPS tries with no worker picking it up, it is failed.
GENERATION_QUEUED_STALE_AFTER = timedelta(minutes=10)
GENERATION_MAX_SWEEPS = 3


async def sweep_workspace(
    pool: asyncpg.Pool,
    redis: Any,
    workspace_id: UUID,
    *,
    queued_stale_after: timedelta = QUEUED_STALE_AFTER,
    running_stale_after: timedelta = RUNNING_STALE_AFTER,
    generation_queued_stale_after: timedelta = GENERATION_QUEUED_STALE_AFTER,
    eval_run_running_stale_after: timedelta = EVAL_RUN_RUNNING_STALE_AFTER,
) -> dict[str, int]:
    """Returns how many jobs were re-enqueued and how many were failed for good."""
    async with workspace_tx(pool, workspace_id) as conn:
        stuck = await conn.fetch(
            "select id, payload->>'config_id' as config_id from jobs"
            " where kind = $1 and status = 'running' and started_at < now() - $2::interval",
            INGEST_JOB_KIND,
            running_stale_after,
        )
        # A generation run whose worker died is failed for good: it keeps its
        # progress in the job payload, and a new generate request picks up the
        # passages it had not covered.
        dead_generation = await conn.fetch(
            "update jobs set status = 'failed', finished_at = now(),"
            " error = 'worker stopped responding (no result recorded)'"
            " where kind = $1 and status = 'running' and started_at < now() - $2::interval"
            " returning id",
            GENERATE_JOB_KIND,
            running_stale_after,
        )
        # Stale since it was created, last attempted, or last swept.
        lost_generation = await conn.fetch(
            "select id, coalesce((payload->>'sweeps')::int, 0) as sweeps from jobs"
            " where kind = $1 and status = 'queued' and greatest("
            "  coalesce(finished_at, created_at),"
            "  coalesce((payload->>'swept_at')::timestamptz, '-infinity')"
            " ) < now() - $2::interval",
            GENERATE_JOB_KIND,
            generation_queued_stale_after,
        )
    released: list[UUID] = []  # back to queued; known not to be running
    failed = len(dead_generation)
    requeued_generation = 0
    for row in lost_generation:
        if row["sweeps"] >= GENERATION_MAX_SWEEPS:
            await fail_job(
                pool,
                workspace_id,
                row["id"],
                f"never picked up by a worker (re-queued {row['sweeps']} times)",
            )
            failed += 1
            continue
        sweep = row["sweeps"] + 1
        async with workspace_tx(pool, workspace_id) as conn:
            await conn.execute(
                "update jobs set payload = payload || jsonb_build_object("
                " 'sweeps', $2::int, 'swept_at', now()::text) where id = $1 and status = 'queued'",
                row["id"],
                sweep,
            )
        try:
            # A fresh queue id: the queue would ignore the original one while it
            # still remembers that job.
            await redis.enqueue_job(
                GENERATE_TASK,
                str(row["id"]),
                str(workspace_id),
                _job_id=f"{row['id']}:sweep{sweep}",
            )
        except Exception:
            # Counted as a sweep all the same, so a queue that stays down ends
            # in a failed job rather than an eval set blocked for ever.
            logger.exception("sweeper: could not re-queue generation job %s", row["id"])
            continue
        requeued_generation += 1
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
    # Eval runs have their own, longer timeout and so their own threshold.
    eval_runs = await sweep_eval_runs(
        pool, redis, workspace_id, running_stale_after=eval_run_running_stale_after
    )
    return {
        "requeued": len(stale) + requeued_generation + eval_runs["requeued"],
        "failed": failed + eval_runs["failed"],
    }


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
