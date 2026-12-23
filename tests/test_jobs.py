"""Job table helpers: attempts, retries, final failure, tenant isolation."""

from uuid import uuid4

import pytest

from omni_rag.db import workspace_tx
from omni_rag.jobs import (
    create_job,
    fail_job,
    get_job,
    insert_ingest_job,
    mark_failed_attempt,
    mark_succeeded,
    start_attempt,
)


async def test_job_lifecycle_success(pool, workspace):
    job_id = await create_job(pool, workspace.id, "ingest_document", {"document_id": "d1"})
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "queued" and job["attempts"] == 0
    assert job["payload"] == {"document_id": "d1"}

    assert await start_attempt(pool, workspace.id, job_id) == 1
    assert (await get_job(pool, workspace.id, job_id))["status"] == "running"

    await mark_succeeded(pool, workspace.id, job_id)
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "succeeded" and job["finished_at"] is not None


async def test_failed_attempts_requeue_then_fail_for_good(pool, workspace):
    job_id = await create_job(pool, workspace.id, "ingest_document", {})
    finals = []
    for n in (1, 2, 3):
        await start_attempt(pool, workspace.id, job_id)
        finals.append(await mark_failed_attempt(pool, workspace.id, job_id, f"boom {n}"))
        expected = "failed" if n == 3 else "queued"
        assert (await get_job(pool, workspace.id, job_id))["status"] == expected
    assert finals == [False, False, True]
    job = await get_job(pool, workspace.id, job_id)
    assert job["attempts"] == 3 and job["error"] == "boom 3" and job["finished_at"] is not None


async def test_success_after_a_failed_attempt_clears_the_error(pool, workspace):
    job_id = await create_job(pool, workspace.id, "ingest_document", {})
    await start_attempt(pool, workspace.id, job_id)
    await mark_failed_attempt(pool, workspace.id, job_id, "transient")
    await start_attempt(pool, workspace.id, job_id)
    await mark_succeeded(pool, workspace.id, job_id)
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "succeeded" and job["attempts"] == 2 and job["error"] is None


async def test_jobs_are_invisible_to_other_workspaces(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    job_id = await create_job(pool, a.id, "ingest_document", {})
    assert await get_job(pool, b.id, job_id) is None
    with pytest.raises(LookupError):
        await start_attempt(pool, b.id, job_id)
    with pytest.raises(LookupError):
        await mark_failed_attempt(pool, b.id, job_id, "x")
    await mark_succeeded(pool, b.id, job_id)  # no-op across tenants
    assert (await get_job(pool, a.id, job_id))["status"] == "queued"


async def test_only_a_queued_job_can_be_started(pool, workspace):
    job_id = await create_job(pool, workspace.id, "ingest_document", {})
    assert await start_attempt(pool, workspace.id, job_id) == 1
    # A second delivery while it runs, or after it finished, claims nothing.
    assert await start_attempt(pool, workspace.id, job_id) is None
    await mark_succeeded(pool, workspace.id, job_id)
    assert await start_attempt(pool, workspace.id, job_id) is None
    assert (await get_job(pool, workspace.id, job_id))["attempts"] == 1


async def test_failed_attempt_records_when_the_attempt_ended(pool, workspace):
    job_id = await create_job(pool, workspace.id, "ingest_document", {})
    await start_attempt(pool, workspace.id, job_id)
    assert await mark_failed_attempt(pool, workspace.id, job_id, "boom") is False
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "queued" and job["finished_at"] is not None
    # Not running any more: a late failure report changes nothing and asks for no retry.
    await start_attempt(pool, workspace.id, job_id)
    await mark_succeeded(pool, workspace.id, job_id)
    assert await mark_failed_attempt(pool, workspace.id, job_id, "late") is True
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "succeeded" and job["error"] is None


async def test_fail_job_is_final_whatever_attempts_remain(pool, workspace):
    job_id = await create_job(pool, workspace.id, "ingest_document", {})
    await fail_job(pool, workspace.id, job_id, "could not be queued")
    job = await get_job(pool, workspace.id, job_id)
    assert job["status"] == "failed" and job["attempts"] == 0
    assert job["error"] == "could not be queued"
    assert await start_attempt(pool, workspace.id, job_id) is None


async def test_one_active_ingest_job_per_document_and_config(pool, workspace):
    doc, cfg, other_cfg = uuid4(), uuid4(), uuid4()
    async with workspace_tx(pool, workspace.id) as conn:
        first = await insert_ingest_job(conn, workspace.id, doc, cfg)
        assert first is not None
        assert await insert_ingest_job(conn, workspace.id, doc, cfg) is None
        assert await insert_ingest_job(conn, workspace.id, doc, other_cfg) is not None
    # Once the first one is finished, the pair can be queued again.
    await fail_job(pool, workspace.id, first, "x")
    async with workspace_tx(pool, workspace.id) as conn:
        assert await insert_ingest_job(conn, workspace.id, doc, cfg) is not None
