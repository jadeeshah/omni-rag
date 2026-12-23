"""Eval sets: create, generate cases, review them, freeze, and start a new version.

A set is versioned. Cases can be changed until the set is frozen; after that
the set and its cases are immutable and runs can pin it.
"""

import json
import logging
from typing import Any, Literal
from uuid import UUID

import asyncpg
from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator

from omni_rag.api.deps import Auth, Pool, not_found, record
from omni_rag.config_spec import GeneratorSpec, ParserSpec
from omni_rag.db import workspace_tx
from omni_rag.evalsets.evidence import EvidenceError, EvidenceItem, validate_evidence
from omni_rag.evalsets.generate import GENERATE_JOB_KIND, get_writer
from omni_rag.evalsets.sampling import DEFAULT_PASSAGE_WORDS
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.textcheck import checked_text, has_visible_text
from omni_rag.worker.evalgen import GenerationAlreadyActive, enqueue_generation

router = APIRouter(prefix="/eval-sets", tags=["eval sets"])
cases_router = APIRouter(prefix="/eval-cases", tags=["eval sets"])
logger = logging.getLogger(__name__)

ReviewStatus = Literal["pending", "accepted", "rejected"]
Source = Literal["synthetic", "human", "production_trace"]
SET_COLUMNS = "id, name, version, frozen_at, created_at"
CASE_COLUMNS = (
    "id, eval_set_id, question, reference_answer, gold_evidence_json, source,"
    " review_status, metadata_json, created_at"
)


def _stored(what: str) -> Any:
    """Validator for a text field that ends up in Postgres: no NUL, no lone surrogate."""

    def check(value: str | None) -> str | None:
        return None if value is None else checked_text(value, what)

    return check


def _clean_question(value: str | None) -> str | None:
    """Strip first, then validate: a question of spaces is no question."""
    if value is None:
        return None
    value = checked_text(value, "question").strip()
    if not has_visible_text(value):
        raise ValueError("question is empty")
    return value


def _clean_name(value: str) -> str:
    value = checked_text(value, "name").strip()
    if not has_visible_text(value):
        raise ValueError("name is empty")
    return value


class EvalSetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)

    _name = field_validator("name")(_clean_name)


class GenerateBody(BaseModel):
    n_passages: int = Field(default=50, ge=1, le=500)
    questions_per_passage: int = Field(default=1, ge=1, le=2)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    passage_words: int = Field(default=DEFAULT_PASSAGE_WORDS, ge=40, le=400)
    parser: ParserSpec = ParserSpec()
    generator: GeneratorSpec


class CaseCreate(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    reference_answer: str | None = Field(default=None, max_length=8000)
    gold_evidence: list[EvidenceItem] = Field(default_factory=list, max_length=20)
    unanswerable: bool = False

    _question = field_validator("question")(_clean_question)
    _answer = field_validator("reference_answer")(_stored("reference_answer"))


class CasePatch(BaseModel):
    question: str | None = Field(default=None, min_length=1, max_length=2000)
    reference_answer: str | None = Field(default=None, max_length=8000)
    gold_evidence: list[EvidenceItem] | None = Field(default=None, max_length=20)
    review_status: ReviewStatus | None = None

    _question = field_validator("question")(_clean_question)
    _answer = field_validator("reference_answer")(_stored("reference_answer"))


def _case(row: Any) -> dict[str, Any]:
    out = record(row)
    out["gold_evidence"] = json.loads(out.pop("gold_evidence_json"))
    out["metadata"] = json.loads(out.pop("metadata_json"))
    return out


def _frozen() -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, "eval set is frozen")


def _unprocessable(message: str) -> HTTPException:
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, message)


async def _get_set(conn: asyncpg.Connection, eval_set_id: UUID, *, lock: bool = False) -> Any:
    row = await conn.fetchrow(
        f"select {SET_COLUMNS} from eval_sets where id = $1" + (" for update" if lock else ""),
        eval_set_id,
    )
    if row is None:
        raise not_found("eval set")
    return row


async def _checked_evidence(
    conn: asyncpg.Connection, items: list[EvidenceItem]
) -> list[dict[str, Any]]:
    try:
        return await validate_evidence(conn, items)
    except EvidenceError as exc:
        raise _unprocessable(str(exc)) from exc


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_eval_set(body: EvalSetCreate, auth: Auth, pool: Pool) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(
            "insert into eval_sets (workspace_id, name, version) values ($1, $2, 1)"
            f" on conflict (workspace_id, name, version) do nothing returning {SET_COLUMNS}",
            auth.workspace_id,
            body.name,
        )
    if row is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "an eval set with this name already exists")
    return record(row)


@router.get("")
async def list_eval_sets(auth: Auth, pool: Pool) -> list[dict[str, Any]]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        rows = await conn.fetch(
            "select s.id, s.name, s.version, s.frozen_at, s.created_at,"
            " count(c.id) as cases,"
            " count(c.id) filter (where c.review_status = 'accepted') as accepted"
            " from eval_sets s left join eval_cases c on c.eval_set_id = s.id"
            " group by s.id order by s.name, s.version"
        )
    return [record(r) for r in rows]


@router.get("/{eval_set_id}")
async def get_eval_set(eval_set_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        out = record(await _get_set(conn, eval_set_id))
        by_status = await conn.fetch(
            "select review_status, count(*) as n from eval_cases where eval_set_id = $1"
            " group by review_status",
            eval_set_id,
        )
        by_source = await conn.fetch(
            "select source, count(*) as n from eval_cases where eval_set_id = $1 group by source",
            eval_set_id,
        )
        last = await conn.fetchrow(
            "select id, status, error, payload->'result' as result, created_at, finished_at"
            " from jobs where kind = $1 and payload->>'eval_set_id' = $2"
            " order by created_at desc limit 1",
            GENERATE_JOB_KIND,
            str(eval_set_id),
        )
    out["by_review_status"] = {"pending": 0, "accepted": 0, "rejected": 0} | {
        r["review_status"]: r["n"] for r in by_status
    }
    out["by_source"] = {r["source"]: r["n"] for r in by_source}
    out["last_generation"] = None
    if last is not None:
        result = json.loads(last["result"]) if last["result"] else None
        out["last_generation"] = {
            "job_id": last["id"],
            "status": last["status"],
            "error": last["error"],
            # Why the job planned no passages at all, when that is what happened.
            "no_passages_reason": (result or {}).get("no_passages_reason"),
            "result": result,
            "created_at": last["created_at"],
            "finished_at": last["finished_at"],
        }
    return out


@router.post("/{eval_set_id}/generate", status_code=status.HTTP_202_ACCEPTED)
async def generate_cases(
    eval_set_id: UUID, body: GenerateBody, request: Request, auth: Auth, pool: Pool
) -> dict[str, Any]:
    """Queue a job that samples passages and has a model write questions about
    them. The cases arrive as `pending` and count for nothing until accepted."""
    redis = request.app.state.redis
    if redis is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is not configured")
    async with workspace_tx(pool, auth.workspace_id) as conn:
        if (await _get_set(conn, eval_set_id))["frozen_at"] is not None:
            raise _frozen()
    try:
        get_writer(body.generator)  # fail now, not in the worker, when the provider is unusable
    except ProviderNotConfigured as exc:
        logger.warning("eval generation refused for set %s: %s", eval_set_id, exc)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            f"model provider {exc.provider!r} is not available on this server",
        ) from exc
    payload = {
        "eval_set_id": str(eval_set_id),
        "n_passages": body.n_passages,
        "questions_per_passage": body.questions_per_passage,
        "seed": body.seed,
        "passage_words": body.passage_words,
        "parser": body.parser.model_dump(mode="json"),
        "generator": body.generator.model_dump(mode="json"),
    }
    try:
        job_id = await enqueue_generation(pool, redis, auth.workspace_id, payload)
    except GenerationAlreadyActive as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "a generation job is already queued or running for this eval set",
        ) from exc
    except RuntimeError as exc:
        logger.exception("could not enqueue eval generation for set %s", eval_set_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is unavailable; try again"
        ) from exc
    return {"eval_set_id": eval_set_id, "job_id": job_id}


@router.get("/{eval_set_id}/cases")
async def list_cases(
    eval_set_id: UUID,
    auth: Auth,
    pool: Pool,
    review_status: ReviewStatus | None = None,
    source: Source | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        await _get_set(conn, eval_set_id)
        where = (
            "eval_set_id = $1 and ($2::text is null or review_status = $2)"
            " and ($3::text is null or source = $3)"
        )
        total = await conn.fetchval(
            f"select count(*) from eval_cases where {where}", eval_set_id, review_status, source
        )
        rows = await conn.fetch(
            f"select {CASE_COLUMNS} from eval_cases where {where}"
            " order by created_at, id limit $4 offset $5",
            eval_set_id,
            review_status,
            source,
            limit,
            offset,
        )
    return {"total": total, "items": [_case(r) for r in rows]}


@router.post("/{eval_set_id}/cases", status_code=status.HTTP_201_CREATED)
async def add_case(eval_set_id: UUID, body: CaseCreate, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Add a hand-written case (multi-passage, table lookup, unanswerable...).
    It is accepted as written. An unanswerable case carries no evidence."""
    if body.unanswerable and body.gold_evidence:
        raise _unprocessable("an unanswerable case cannot carry gold evidence")
    async with workspace_tx(pool, auth.workspace_id) as conn:
        if (await _get_set(conn, eval_set_id, lock=True))["frozen_at"] is not None:
            raise _frozen()
        evidence = await _checked_evidence(conn, body.gold_evidence)
        row = await conn.fetchrow(
            "insert into eval_cases (workspace_id, eval_set_id, question, reference_answer,"
            " gold_evidence_json, source, review_status, metadata_json)"
            " values ($1, $2, $3, $4, $5::jsonb, 'human', 'accepted', $6::jsonb)"
            f" returning {CASE_COLUMNS}",
            auth.workspace_id,
            eval_set_id,
            body.question,
            body.reference_answer,
            json.dumps(evidence),
            json.dumps({"unanswerable": body.unanswerable}),
        )
    return _case(row)


@cases_router.get("/{case_id}")
async def get_case(case_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(f"select {CASE_COLUMNS} from eval_cases where id = $1", case_id)
    if row is None:
        raise not_found("eval case")
    return _case(row)


@cases_router.patch("/{case_id}")
async def review_case(case_id: UUID, body: CasePatch, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Edit a case and/or accept or reject it. Only fields present in the body change."""
    sent = body.model_fields_set
    if "question" in sent and body.question is None:
        raise _unprocessable("question cannot be null")
    if "gold_evidence" in sent and body.gold_evidence is None:
        raise _unprocessable("gold_evidence cannot be null; send [] to clear it")
    if "review_status" in sent and body.review_status is None:
        raise _unprocessable("review_status cannot be null")
    async with workspace_tx(pool, auth.workspace_id) as conn:
        case = await conn.fetchrow(
            f"select {CASE_COLUMNS} from eval_cases where id = $1 for update", case_id
        )
        if case is None:
            raise not_found("eval case")
        if (await _get_set(conn, case["eval_set_id"], lock=True))["frozen_at"] is not None:
            raise _frozen()

        question = case["question"]
        answer = case["reference_answer"]
        evidence_json = case["gold_evidence_json"]
        metadata = json.loads(case["metadata_json"])
        edited = False
        if "question" in sent and body.question is not None:
            edited |= body.question != question
            question = body.question
        if "reference_answer" in sent:
            edited |= body.reference_answer != answer
            answer = body.reference_answer
        if "gold_evidence" in sent and body.gold_evidence is not None:
            if metadata.get("unanswerable") and body.gold_evidence:
                raise _unprocessable("an unanswerable case cannot carry gold evidence")
            new_json = json.dumps(await _checked_evidence(conn, body.gold_evidence))
            edited |= json.loads(new_json) != json.loads(evidence_json)
            evidence_json = new_json
        if edited:
            metadata["edited"] = True
        row = await conn.fetchrow(
            "update eval_cases set question = $2, reference_answer = $3,"
            " gold_evidence_json = $4::jsonb, review_status = $5, metadata_json = $6::jsonb"
            f" where id = $1 returning {CASE_COLUMNS}",
            case_id,
            question,
            answer,
            evidence_json,
            body.review_status or case["review_status"],
            json.dumps(metadata),
        )
    return _case(row)


@router.post("/{eval_set_id}/freeze")
async def freeze_eval_set(eval_set_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Make the set immutable so runs can pin it. Needs at least one accepted case."""
    async with workspace_tx(pool, auth.workspace_id) as conn:
        if (await _get_set(conn, eval_set_id, lock=True))["frozen_at"] is not None:
            raise _frozen()
        accepted = await conn.fetchval(
            "select count(*) from eval_cases where eval_set_id = $1 and review_status = 'accepted'",
            eval_set_id,
        )
        if not accepted:
            raise HTTPException(
                status.HTTP_409_CONFLICT, "an eval set needs at least one accepted case to freeze"
            )
        row = await conn.fetchrow(
            f"update eval_sets set frozen_at = now() where id = $1 returning {SET_COLUMNS}",
            eval_set_id,
        )
    return {**record(row), "accepted": accepted}


@router.post("/{eval_set_id}/new-version", status_code=status.HTTP_201_CREATED)
async def new_version(eval_set_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Start the next version of this set: unfrozen, with copies of the accepted
    cases. Pending and rejected cases are left behind."""
    async with workspace_tx(pool, auth.workspace_id) as conn:
        source = await _get_set(conn, eval_set_id)
        # Serialise version numbering for this name.
        await conn.execute(
            "select pg_advisory_xact_lock(hashtext($1))",
            f"eval-set:{auth.workspace_id}:{source['name']}",
        )
        version = await conn.fetchval(
            "select max(version) + 1 from eval_sets where name = $1", source["name"]
        )
        row = await conn.fetchrow(
            "insert into eval_sets (workspace_id, name, version) values ($1, $2, $3)"
            f" returning {SET_COLUMNS}",
            auth.workspace_id,
            source["name"],
            version,
        )
        copied = await conn.execute(
            "insert into eval_cases (workspace_id, eval_set_id, question, reference_answer,"
            " gold_evidence_json, source, review_status, metadata_json)"
            " select workspace_id, $2, question, reference_answer, gold_evidence_json, source,"
            " 'accepted', metadata_json || jsonb_build_object('copied_from', id::text)"
            " from eval_cases where eval_set_id = $1 and review_status = 'accepted'"
            " order by created_at, id",
            eval_set_id,
            row["id"],
        )
    return {**record(row), "copied_from": eval_set_id, "cases_copied": int(copied.split()[-1])}
