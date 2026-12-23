"""arq worker. Run with: `uv run arq omni_rag.worker.settings.WorkerSettings`."""

import asyncio
import logging
from typing import Any, ClassVar
from uuid import UUID

from arq import Retry, cron, func
from arq.connections import RedisSettings

from omni_rag.db import create_pool
from omni_rag.ingest import ingest_document, load_spec, refresh_index_status
from omni_rag.jobs import mark_failed_attempt, mark_succeeded, start_attempt
from omni_rag.settings import get_settings
from omni_rag.worker.evalgen import generate_eval_cases_task
from omni_rag.worker.evalrun import EVAL_RUN_TIMEOUT_SECONDS, eval_run_task
from omni_rag.worker.sweeper import JOB_TIMEOUT_SECONDS, sweep_task

logger = logging.getLogger(__name__)

# arq's own limit stays above our per-job max_attempts: the jobs table decides.
ARQ_MAX_TRIES = 10


def _backoff_seconds(attempt: int) -> int:
    return int(min(5 * 2 ** max(attempt - 1, 0), 300))


async def _record_failure(pool: Any, ws: UUID, job: UUID, cfg: UUID, error: str) -> bool:
    """Returns True when the job will not run again."""
    final = await mark_failed_attempt(pool, ws, job, error)
    try:
        await refresh_index_status(pool, ws, cfg)
    except Exception:
        # Usually the same outage that failed the job (an unreachable vector
        # store). The status is recomputed on the next read or sweep.
        logger.exception("could not refresh index status for config %s", cfg)
    return final


async def ingest_document_task(
    ctx: dict[str, Any], job_id: str, workspace_id: str, document_id: str, config_id: str
) -> str:
    """Ingest one document for one config. Returns the job's final status."""
    pool, storage = ctx["pool"], ctx["storage"]
    job, ws, doc, cfg = UUID(job_id), UUID(workspace_id), UUID(document_id), UUID(config_id)

    attempt = await start_attempt(pool, ws, job)
    if attempt is None:
        return "skipped"  # duplicate delivery: the row is already running or finished
    try:
        from omni_rag.registry import resolve_index_stages

        # Tests inject their own resolver; production resolves from the spec.
        resolve = ctx.get("resolve_stages", resolve_index_stages)
        stages = resolve(await load_spec(pool, ws, cfg))
        await ingest_document(pool, storage, stages, ws, doc, cfg)
    except Exception as exc:
        final = await _record_failure(pool, ws, job, cfg, f"{type(exc).__name__}: {exc}")
        if not final:
            raise Retry(defer=_backoff_seconds(attempt)) from exc
        return "failed"
    except BaseException:
        # Cancelled: the job timed out or the worker is shutting down. The queue
        # does not retry a timeout, so record the attempt (the row goes back to
        # `queued` for the sweeper, or to `failed` if attempts ran out) and let
        # the cancellation continue. Shielded so the bookkeeping itself finishes.
        await asyncio.shield(
            _record_failure(pool, ws, job, cfg, "cancelled: job timed out or worker shut down")
        )
        raise
    await mark_succeeded(pool, ws, job)
    await refresh_index_status(pool, ws, cfg)
    return "succeeded"


async def on_startup(ctx: dict[str, Any]) -> None:
    from omni_rag.storage import get_storage

    settings = get_settings()
    ctx["pool"] = await create_pool(settings.database_url)
    ctx["storage"] = get_storage(settings)


async def on_shutdown(ctx: dict[str, Any]) -> None:
    await ctx["pool"].close()


class WorkerSettings:
    functions: ClassVar[list[Any]] = [
        func(ingest_document_task, max_tries=ARQ_MAX_TRIES),
        func(generate_eval_cases_task, max_tries=ARQ_MAX_TRIES),
        # Long by nature; an attempt cut off after making progress is not counted.
        func(eval_run_task, max_tries=ARQ_MAX_TRIES, timeout=EVAL_RUN_TIMEOUT_SECONDS),
    ]
    cron_jobs: ClassVar[list[Any]] = [
        cron(sweep_task, minute=set(range(0, 60, 5)), run_at_startup=True)
    ]
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    on_startup = on_startup
    on_shutdown = on_shutdown
    job_timeout = JOB_TIMEOUT_SECONDS
    max_jobs = 8
