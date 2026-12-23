"""Worker task, enqueue and sweeping for eval runs.

The job row and the run row move together: the run is `queued` while its job
waits (or waits to retry), `running` while a worker has it, and ends `succeeded`
with its summary or `failed` with the job's error. A run can always be resumed:
results are stored per case, and finished cases are never paid for twice.

Eval runs are long. They get their own job timeout, and an attempt that was cut
off after scoring at least one new case does not use up one of the job's tries:
a large run that keeps making progress is never failed for running out of
attempts. Only an attempt that got nowhere counts.
"""

import asyncio
import logging
from datetime import timedelta
from typing import Any
from uuid import UUID

import asyncpg
from arq import Retry

from omni_rag.db import workspace_tx
from omni_rag.evals.runner import (
    EVAL_RUN_JOB_KIND,
    NotFound,
    RunFailed,
    public_error,
    run_eval,
)
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.jobs import fail_job, mark_failed_attempt, mark_succeeded, start_attempt
from omni_rag.settings import get_settings

logger = logging.getLogger(__name__)

EVAL_RUN_TASK = "eval_run_task"
# How long one attempt of an eval run may take (setting `eval_run_timeout_seconds`).
EVAL_RUN_TIMEOUT_SECONDS = int(getattr(get_settings(), "eval_run_timeout_seconds", 7200))
# A `running` job older than this has no worker any more: past the timeout, with a margin.
EVAL_RUN_RUNNING_STALE_AFTER = timedelta(seconds=EVAL_RUN_TIMEOUT_SECONDS + 120)
# A queued run job older than this was lost on its way to the queue, or is a
# cancelled attempt waiting to be picked up again. Longer than the task's longest
# retry backoff (300 s), so a job waiting for its retry is left alone.
EVAL_RUN_QUEUED_STALE_AFTER = timedelta(minutes=10)
EVAL_RUN_MAX_SWEEPS = 3


async def set_run_status(
    pool: asyncpg.Pool, workspace_id: UUID, run_id: UUID, status: str, error: str | None = None
) -> None:
    """Mirror the job's state on the run. A finished run is never changed."""
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute(
            "update eval_runs set status = $2, error = $3,"
            " finished_at = case when $2 = 'failed' then now() end"
            " where id = $1 and status <> 'succeeded'",
            run_id,
            status,
            error,
        )


async def enqueue_eval_run(
    pool: asyncpg.Pool, redis: Any, workspace_id: UUID, run_id: UUID, job_id: UUID
) -> None:
    """Queue a run whose job row `create_run` already wrote. Raises RuntimeError
    when the queue refuses; job and run are then marked failed."""
    try:
        await redis.enqueue_job(EVAL_RUN_TASK, str(job_id), str(workspace_id), _job_id=str(job_id))
    except Exception as exc:
        logger.warning("eval run %s could not be queued", run_id, exc_info=exc)
        # The class only: a queue error can name hosts, and job errors are returned.
        error = f"could not be queued: {type(exc).__name__}"
        await fail_job(pool, workspace_id, job_id, error)
        await set_run_status(pool, workspace_id, run_id, "failed", "the job queue was unavailable")
        raise RuntimeError("job queue unavailable") from exc


def _backoff_seconds(attempt: int) -> int:
    return int(min(5 * 2 ** max(attempt - 1, 0), 300))


async def _job(pool: asyncpg.Pool, workspace_id: UUID, job_id: UUID) -> tuple[UUID, int]:
    """(run id, max attempts) of an eval-run job."""
    async with workspace_tx(pool, workspace_id) as conn:
        row = await conn.fetchrow(
            "select payload->>'run_id' as run_id, max_attempts from jobs where id = $1", job_id
        )
    if row is None or row["run_id"] is None:
        raise LookupError(f"job {job_id} not found in workspace {workspace_id}")
    return UUID(row["run_id"]), int(row["max_attempts"])


async def _scored(pool: asyncpg.Pool, workspace_id: UUID, run_id: UUID) -> tuple[int, int]:
    """(cases answered, judge calls still failed): what an attempt can move."""
    async with workspace_tx(pool, workspace_id) as conn:
        row = await conn.fetchrow(
            "select count(*) filter (where error is null) as answered,"
            " coalesce(sum((select count(*) from jsonb_each(scores_json->'judge') j"
            "  where j.value ? 'error')) filter (where error is null), 0) as unjudged"
            " from eval_results where run_id = $1",
            run_id,
        )
    return int(row["answered"]), int(row["unjudged"])


def _progressed(before: tuple[int, int], after: tuple[int, int]) -> bool:
    return after[0] > before[0] or after[1] < before[1]


async def _attempt_failed(
    pool: asyncpg.Pool,
    ws: UUID,
    job: UUID,
    run: UUID,
    error: str,
    *,
    before: tuple[int, int] | None = None,
) -> bool:
    """Record a failed attempt on job and run. True when it will not run again.
    With `before` (what was scored when the attempt began), an attempt that
    scored something new is not counted against the job's attempts."""
    count = True
    if before is not None:
        count = not _progressed(before, await _scored(pool, ws, run))
    final = await mark_failed_attempt(pool, ws, job, error, count=count)
    await set_run_status(pool, ws, run, "failed" if final else "queued", error)
    return final


async def eval_run_task(ctx: dict[str, Any], job_id: str, workspace_id: str) -> str:
    """Run (or resume) one eval run. Returns the job's final status."""
    pool = ctx["pool"]
    job, ws = UUID(job_id), UUID(workspace_id)

    attempt = await start_attempt(pool, ws, job)
    if attempt is None:
        return "skipped"  # duplicate delivery
    run, max_attempts = await _job(pool, ws, job)
    before = await _scored(pool, ws, run)
    try:
        # Tests inject model stand-ins; production resolves them from the config
        # and the run's judge spec.
        await run_eval(
            pool,
            ws,
            run,
            judge=ctx.get("eval_judge"),
            llm=ctx.get("eval_llm"),
            embedder=ctx.get("eval_embedder"),
            reranker=ctx.get("eval_reranker"),
            # While attempts remain, failed cases are left for the next one.
            final_attempt=attempt >= max_attempts,
        )
    except RunFailed as exc:
        # The run wrote its own status, error and partial summary. Retrying the
        # job as it is cannot help; POST /eval-runs/{id}/retry starts it again.
        await fail_job(pool, ws, job, public_error(exc))
        return "failed"
    except (ProviderNotConfigured, NotFound) as exc:
        # Retrying cannot help. Results already stored are kept.
        logger.warning("eval run %s cannot run: %s", run, exc)
        error = public_error(exc)
        await fail_job(pool, ws, job, error)
        await set_run_status(pool, ws, run, "failed", error)
        return "failed"
    except Exception as exc:
        logger.warning("eval run %s: attempt %s failed", run, attempt, exc_info=exc)
        final = await _attempt_failed(pool, ws, job, run, public_error(exc), before=before)
        if not final:
            raise Retry(defer=_backoff_seconds(attempt)) from exc
        return "failed"
    except BaseException as exc:
        # Timed out or shutting down; the queue does not retry that. The attempt
        # is recorded and the job goes back to `queued` (or `failed` when out of
        # attempts); the sweeper re-queues it and the run resumes.
        await asyncio.shield(_attempt_failed(pool, ws, job, run, public_error(exc), before=before))
        raise
    await mark_succeeded(pool, ws, job)
    return "succeeded"


async def sweep_eval_runs(
    pool: asyncpg.Pool,
    redis: Any,
    workspace_id: UUID,
    *,
    queued_stale_after: timedelta = EVAL_RUN_QUEUED_STALE_AFTER,
    running_stale_after: timedelta = EVAL_RUN_RUNNING_STALE_AFTER,
) -> dict[str, int]:
    """Recover eval-run jobs the queue lost. A `running` job whose worker died
    becomes a failed attempt; a stale `queued` job is put back on the queue (safe
    to deliver twice: `start_attempt` claims a queued row once), up to
    EVAL_RUN_MAX_SWEEPS times before it is failed for good."""
    async with workspace_tx(pool, workspace_id) as conn:
        dead = await conn.fetch(
            "select id, payload->>'run_id' as run_id from jobs"
            " where kind = $1 and status = 'running' and started_at < now() - $2::interval",
            EVAL_RUN_JOB_KIND,
            running_stale_after,
        )
    failed = requeued = 0
    released: list[UUID] = []
    for row in dead:
        final = await _attempt_failed(
            pool,
            workspace_id,
            row["id"],
            UUID(row["run_id"]),
            "worker stopped responding (no result recorded)",
        )
        if final:
            failed += 1
        else:
            released.append(row["id"])
    async with workspace_tx(pool, workspace_id) as conn:
        # Stale since it was created, last attempted, or last swept.
        lost = await conn.fetch(
            "select id, payload->>'run_id' as run_id,"
            " coalesce((payload->>'sweeps')::int, 0) as sweeps from jobs"
            " where kind = $1 and status = 'queued' and (id = any($3::uuid[]) or greatest("
            "  coalesce(finished_at, created_at),"
            "  coalesce((payload->>'swept_at')::timestamptz, '-infinity')"
            " ) < now() - $2::interval)",
            EVAL_RUN_JOB_KIND,
            queued_stale_after,
            released,
        )
    for row in lost:
        if row["sweeps"] >= EVAL_RUN_MAX_SWEEPS:
            error = f"never picked up by a worker (re-queued {row['sweeps']} times)"
            await fail_job(pool, workspace_id, row["id"], error)
            await set_run_status(pool, workspace_id, UUID(row["run_id"]), "failed", error)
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
            # A fresh queue id: the queue ignores one it still remembers.
            await redis.enqueue_job(
                EVAL_RUN_TASK,
                str(row["id"]),
                str(workspace_id),
                _job_id=f"{row['id']}:sweep{sweep}",
            )
        except Exception:
            # Counted as a sweep all the same, so a queue that stays down ends in
            # a failed run rather than one queued for ever.
            logger.exception("sweeper: could not re-queue eval run job %s", row["id"])
            continue
        requeued += 1
    return {"requeued": requeued, "failed": failed}
