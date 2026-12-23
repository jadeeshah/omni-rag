"""Worker task and enqueue for eval case generation."""

import asyncio
import json
import logging
from typing import Any
from uuid import UUID

import asyncpg
from arq import Retry

from omni_rag.db import workspace_tx
from omni_rag.evalsets.generate import (
    GENERATE_JOB_KIND,
    EvalSetFrozen,
    NothingToGenerate,
    run_generation,
)
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.jobs import fail_job, insert_job, mark_failed_attempt, start_attempt

logger = logging.getLogger(__name__)

GENERATE_TASK = "generate_eval_cases_task"


class GenerationAlreadyActive(Exception):
    """The eval set already has a generation job queued or running."""


async def enqueue_generation(
    pool: asyncpg.Pool, redis: Any, workspace_id: UUID, payload: dict[str, Any]
) -> UUID:
    """Create the job row, then queue it. Raises RuntimeError when the queue refuses;
    the job is then marked failed.

    One active job per eval set: two jobs would each plan passages and check for
    duplicate questions on their own. The unique index `jobs_active_evalgen_uidx`
    decides, so concurrent requests cannot both get in."""
    try:
        async with workspace_tx(pool, workspace_id) as conn:
            job_id = await insert_job(conn, workspace_id, GENERATE_JOB_KIND, payload)
    except asyncpg.UniqueViolationError as exc:
        raise GenerationAlreadyActive(payload.get("eval_set_id")) from exc
    try:
        await redis.enqueue_job(GENERATE_TASK, str(job_id), str(workspace_id), _job_id=str(job_id))
    except Exception as exc:
        await fail_job(
            pool, workspace_id, job_id, f"could not be queued: {type(exc).__name__}: {exc}"
        )
        raise RuntimeError("job queue unavailable") from exc
    return job_id


def _backoff_seconds(attempt: int) -> int:
    return int(min(5 * 2 ** max(attempt - 1, 0), 300))


async def _succeed(pool: asyncpg.Pool, ws: UUID, job: UUID, result: dict[str, Any]) -> None:
    async with workspace_tx(pool, ws) as conn:
        await conn.execute(
            "update jobs set status = 'succeeded', error = null, finished_at = now(),"
            " payload = jsonb_set(payload, '{result}', $2::jsonb) where id = $1",
            job,
            json.dumps(result),
        )


async def generate_eval_cases_task(ctx: dict[str, Any], job_id: str, workspace_id: str) -> str:
    """Write synthetic cases for one eval set. Returns the job's final status."""
    pool, storage = ctx["pool"], ctx["storage"]
    job, ws = UUID(job_id), UUID(workspace_id)

    attempt = await start_attempt(pool, ws, job)
    if attempt is None:
        return "skipped"  # duplicate delivery
    try:
        # Tests inject a writer; production resolves it from the job's generator.
        result = await run_generation(pool, storage, ws, job, writer=ctx.get("eval_writer"))
    except NothingToGenerate as exc:
        # Not a success: no case can come of it. The result says why, and a
        # retry would find the same corpus.
        async with workspace_tx(pool, ws) as conn:
            await conn.execute(
                "update jobs set payload = jsonb_set(payload, '{result}', $2::jsonb) where id = $1",
                job,
                json.dumps(exc.result.to_json()),
            )
        await fail_job(pool, ws, job, f"nothing to generate: {exc}")
        return "failed"
    except (EvalSetFrozen, ProviderNotConfigured, LookupError) as exc:
        # Retrying cannot help: fail for good, keeping whatever was already written.
        await fail_job(pool, ws, job, f"{type(exc).__name__}: {exc}")
        return "failed"
    except Exception as exc:
        final = await mark_failed_attempt(pool, ws, job, f"{type(exc).__name__}: {exc}")
        if not final:
            raise Retry(defer=_backoff_seconds(attempt)) from exc
        return "failed"
    except BaseException:
        # Timed out or shutting down. It is failed outright rather than left
        # `queued`, which would block new requests for the set until the sweeper
        # noticed; finished passages are kept and a new generate request does
        # not repeat them.
        await asyncio.shield(
            fail_job(pool, ws, job, "cancelled: job timed out or worker shut down")
        )
        raise
    await _succeed(pool, ws, job, result.to_json())
    return "succeeded"
