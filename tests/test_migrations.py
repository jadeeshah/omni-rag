"""Data-fixing statements in migrations, run against rows the fresh test database never has."""

import json
from pathlib import Path
from uuid import uuid4

MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"


async def test_0003_keeps_a_running_generation_job_over_a_newer_queued_one(admin_conn):
    """Before the one-active-job index existed a set could have several active
    generation jobs. The migration fails all but one: a running job is kept over
    a queued one (it has progress to lose), the newest among equals."""
    sql = (MIGRATIONS / "0003_one_generation_job_per_set.sql").read_text()
    fix, create_index = sql.split("create unique index", 1)
    assert fix.lstrip("-\n ").strip() and "update jobs" in fix

    tx = admin_conn.transaction()
    await tx.start()
    try:
        # Recreate the pre-migration state: no index, duplicates present.
        await admin_conn.execute("drop index jobs_active_evalgen_uidx")
        ws = await admin_conn.fetchval("insert into workspaces (name) values ('m') returning id")

        async def job(eval_set: str, status: str, age_minutes: int, kind="generate_eval_cases"):
            return await admin_conn.fetchval(
                "insert into jobs (workspace_id, kind, payload, status, created_at)"
                " values ($1, $2, $3::jsonb, $4, now() - make_interval(mins => $5)) returning id",
                ws,
                kind,
                json.dumps({"eval_set_id": eval_set}),
                status,
                age_minutes,
            )

        a, b, c, d = (str(uuid4()) for _ in range(4))
        expected = {
            # Set a: an older running job beats two newer queued ones.
            await job(a, "running", 60): "running",
            await job(a, "queued", 10): "failed",
            await job(a, "queued", 1): "failed",
            # Set b: only queued jobs, the newest stays.
            await job(b, "queued", 30): "failed",
            await job(b, "queued", 5): "queued",
            # Set c: two running, the newest stays.
            await job(c, "running", 30): "failed",
            await job(c, "running", 5): "running",
            # Set d: a single active job, and finished ones, are left alone.
            await job(d, "queued", 5): "queued",
            await job(d, "succeeded", 50): "succeeded",
            await job(d, "failed", 40): "failed",
            # Other kinds of job are none of its business.
            await job(a, "queued", 3, kind="ingest_document"): "queued",
            await job(a, "queued", 2, kind="ingest_document"): "queued",
        }
        await admin_conn.execute(fix)
        rows = await admin_conn.fetch(
            "select id, status, error from jobs where workspace_id = $1", ws
        )
        assert {r["id"]: r["status"] for r in rows} == expected
        superseded = [r for r in rows if r["error"] and "superseded" in r["error"]]
        assert len(superseded) == 4
        # With the duplicates gone, the index the migration creates next can be built.
        await admin_conn.execute("create unique index" + create_index)
    finally:
        await tx.rollback()
    # Rolled back: the real index is still in place.
    assert await admin_conn.fetchval("select to_regclass('jobs_active_evalgen_uidx') is not null")
