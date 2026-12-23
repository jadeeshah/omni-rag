"""Status of long-running work (ingestion, index builds, eval runs)."""

import json
from typing import Any
from uuid import UUID

from fastapi import APIRouter

from omni_rag.api.deps import Auth, Pool, not_found, record
from omni_rag.db import workspace_tx

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}")
async def get_job(job_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(
            "select id, kind, status, attempts, max_attempts, error,"
            " payload->'result' as result, created_at, started_at, finished_at"
            " from jobs where id = $1",
            job_id,
        )
    if row is None:
        raise not_found("job")
    job = record(row)
    job["result"] = json.loads(job["result"]) if job["result"] is not None else None
    return job
