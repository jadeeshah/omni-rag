"""Build an index for a config, and ask it questions (the playground)."""

import dataclasses
import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from omni_rag.api.deps import Auth, Pool, not_found, record
from omni_rag.db import workspace_tx
from omni_rag.embedders._http import ProviderError
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.ingest import document_states, load_spec, refresh_index_status
from omni_rag.pipeline import InvalidQuestion, answer, clean_question
from omni_rag.vectorstores import VectorStoreNotConfigured, VectorStoreUnavailable
from omni_rag.worker.enqueue import EnqueueError, enqueue_index_build

router = APIRouter(prefix="/configs", tags=["pipeline"])
logger = logging.getLogger(__name__)


# A provider or store the server is not set up for, or a store that did not answer.
_Unavailable = (ProviderNotConfigured, VectorStoreUnavailable)


def _not_available(
    config_id: UUID, exc: ProviderNotConfigured | VectorStoreUnavailable
) -> HTTPException:
    """503 naming which provider or vector store, nothing about keys, hosts or settings."""
    logger.warning("config %s cannot be served: %s", config_id, exc, exc_info=exc)
    if isinstance(exc, VectorStoreUnavailable):
        detail = f"vector store {exc.provider!r} is unavailable; try again"
    elif isinstance(exc, VectorStoreNotConfigured):
        detail = f"vector store {exc.provider!r} is not available on this server"
    else:
        detail = f"model provider {exc.provider!r} is not available on this server"
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail)


class QueryBody(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def _usable(cls, value: str) -> str:
        # Rejected here, before a config is loaded or a model is paid for.
        return clean_question(value)


@router.post("/{config_id}/index", status_code=status.HTTP_202_ACCEPTED)
async def build_index(config_id: UUID, request: Request, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Queue work for every document that still needs it. `job_ids` lists only
    the jobs this call created; documents already ready or in flight get none."""
    redis = request.app.state.redis
    if redis is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is not configured")
    try:
        job_ids = await enqueue_index_build(pool, redis, auth.workspace_id, config_id)
    except LookupError:
        raise not_found("config") from None
    except EnqueueError as exc:
        logger.exception("could not enqueue index build for config %s", config_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is unavailable; try again"
        ) from exc
    except _Unavailable as exc:
        raise _not_available(config_id, exc) from exc
    try:
        index_state = await refresh_index_status(pool, auth.workspace_id, config_id)
    except _Unavailable as exc:
        raise _not_available(config_id, exc) from exc
    return {"config_id": config_id, "status": index_state, "job_ids": job_ids}


@router.get("/{config_id}/index")
async def index_status(config_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Index state for this config, recomputed from the tables on every read, so
    a document uploaded after the last build shows up as `pending` here."""
    try:
        await refresh_index_status(pool, auth.workspace_id, config_id)
        states = await document_states(pool, auth.workspace_id, config_id)
    except LookupError:
        raise not_found("config") from None
    except _Unavailable as exc:
        raise _not_available(config_id, exc) from exc
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(
            "select config_id, status, chunk_count, built_at from indexes where config_id = $1",
            config_id,
        )
        counts = await conn.fetch(
            "select status, count(*) as n from jobs"
            " where kind = 'ingest_document' and payload->>'config_id' = $1 group by status",
            str(config_id),
        )
    if row is None:
        raise not_found("config")
    return {
        **record(row),
        "jobs": {r["status"]: r["n"] for r in counts},
        "documents": [dataclasses.asdict(s) for s in states],
    }


@router.post("/{config_id}/query")
async def query_config(config_id: UUID, body: QueryBody, auth: Auth, pool: Pool) -> dict[str, Any]:
    try:
        spec = await load_spec(pool, auth.workspace_id, config_id)
    except LookupError:
        raise not_found("config") from None
    try:
        result = await answer(pool, auth.workspace_id, body.question, spec, config_id=config_id)
    except InvalidQuestion as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except _Unavailable as exc:
        raise _not_available(config_id, exc) from exc
    except ProviderError as exc:
        # Upstream URLs and response bodies stay in the server log.
        logger.exception("model provider call failed for config %s", config_id)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "the model provider returned an error"
        ) from exc
    return {
        "answer": result.text,
        "transformed_query": result.transformed_query,
        "refused": result.refused,
        "has_valid_citation": result.has_valid_citation,
        "citations": [dataclasses.asdict(c) for c in result.citations],
        "retrieved": [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "filename": r.filename,
                "score": r.score,
                "vector_rank": r.vector_rank,
                "keyword_rank": r.keyword_rank,
                "rerank_score": r.rerank_score,
                "page_start": r.page_start,
                "page_end": r.page_end,
                "heading_path": r.heading_path,
                "text": r.text,
            }
            for r in result.retrieved
        ],
        "latency_ms": result.latency_ms,
        "stage_latency_ms": result.stage_latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "trace_id": result.trace_id,
        "query_log_id": result.query_log_id,
    }
