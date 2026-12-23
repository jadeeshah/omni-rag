"""Pipeline configs are immutable: the same spec always resolves to the same row."""

import json
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, Field

from omni_rag.api.deps import Auth, Pool, not_found
from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx

router = APIRouter(prefix="/configs", tags=["configs"])

COLUMNS = "id, name, spec_json, spec_hash, created_at"


class ConfigCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    spec: PipelineSpec = PipelineSpec()


def _config(row: Any) -> dict[str, Any]:
    spec = PipelineSpec.model_validate(json.loads(row["spec_json"]))
    return {
        "id": row["id"],
        "name": row["name"],
        "spec": spec.canonical(),
        "spec_hash": row["spec_hash"],
        "parser_config_hash": spec.parser_config_hash,
        "chunk_config_hash": spec.chunk_config_hash,
        "created_at": row["created_at"],
    }


@router.post("")
async def create_config(
    body: ConfigCreate, response: Response, auth: Auth, pool: Pool
) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(
            "insert into pipeline_configs (workspace_id, name, spec_json, spec_hash)"
            " values ($1, $2, $3::jsonb, $4)"
            f" on conflict (workspace_id, spec_hash) do nothing returning {COLUMNS}",
            auth.workspace_id,
            body.name,
            json.dumps(body.spec.canonical()),
            body.spec.spec_hash,
        )
        if row is not None:
            response.status_code = status.HTTP_201_CREATED
        else:
            row = await conn.fetchrow(
                f"select {COLUMNS} from pipeline_configs where spec_hash = $1",
                body.spec.spec_hash,
            )
    return _config(row)


@router.get("")
async def list_configs(auth: Auth, pool: Pool) -> list[dict[str, Any]]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        rows = await conn.fetch(
            f"select {COLUMNS} from pipeline_configs order by created_at desc, id"
        )
    return [_config(r) for r in rows]


@router.get("/{config_id}")
async def get_config(config_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(
            f"select {COLUMNS} from pipeline_configs where id = $1", config_id
        )
    if row is None:
        raise not_found("config")
    return _config(row)
