"""Eval runs: start one, read its results, compare runs, and label answers by hand."""

import dataclasses
import json
import logging
from typing import Annotated, Any, Literal
from uuid import UUID

import asyncpg
from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator

from omni_rag.api.deps import Auth, Pool, not_found, record
from omni_rag.db import workspace_tx
from omni_rag.evals.compare import (
    default_flip_metrics,
    flip_direction,
    flipped_cases,
    mismatches,
    paired_differences,
    unlabelled_metrics,
    values_by_case,
)
from omni_rag.evals.judges import get_judge
from omni_rag.evals.runner import (
    JUDGED_METRICS,
    RESULT_COLUMNS,
    NotFound,
    RunParams,
    RunRejected,
    create_run,
    cutoffs,
    resolve_stages,
    restart_run,
    summarise,
)
from omni_rag.evals.stats import agreement
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.ingest import load_spec
from omni_rag.textcheck import checked_text
from omni_rag.vectorstores import VectorStoreNotConfigured, VectorStoreUnavailable
from omni_rag.worker.evalrun import enqueue_eval_run

router = APIRouter(prefix="/eval-runs", tags=["eval runs"])
logger = logging.getLogger(__name__)

RUN_COLUMNS = (
    "r.id, r.config_id, c.name as config_name, r.eval_set_id, s.name as eval_set_name,"
    " s.version as eval_set_version, r.status, r.error, r.job_id, r.total_cases,"
    " r.params_json, r.summary_json, r.corpus_json, r.created_at, r.started_at, r.finished_at"
)
RUN_FROM = (
    " from eval_runs r join pipeline_configs c on c.id = r.config_id"
    " join eval_sets s on s.id = r.eval_set_id"
)
MIN_LABELS_FOR_AGREEMENT = 30
Metric = Literal["faithfulness", "correctness"]


class RunCreate(RunParams):
    config_id: UUID
    eval_set_id: UUID


class LabelBody(BaseModel):
    passed: bool
    note: str | None = Field(default=None, max_length=2000)

    @field_validator("note")
    @classmethod
    def _storable(cls, value: str | None) -> str | None:
        return None if value is None else checked_text(value, "note")


def _unavailable(exc: ProviderNotConfigured | VectorStoreUnavailable) -> HTTPException:
    """503 naming which provider or store, nothing about keys, hosts or settings."""
    logger.warning("eval run cannot be served: %s", exc, exc_info=exc)
    if isinstance(exc, VectorStoreUnavailable):
        detail = f"vector store {exc.provider!r} is unavailable; try again"
    elif isinstance(exc, VectorStoreNotConfigured):
        detail = f"vector store {exc.provider!r} is not available on this server"
    else:
        detail = f"model provider {exc.provider!r} is not available on this server"
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail)


def _unprocessable(message: str) -> HTTPException:
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, message)


def _run(row: Any) -> dict[str, Any]:
    out = record(row)
    out["params"] = json.loads(out.pop("params_json"))
    summary = out.pop("summary_json")
    out["summary"] = json.loads(summary) if summary else None
    corpus = out.pop("corpus_json")
    out["corpus"] = json.loads(corpus) if corpus else None
    return out


async def _get_run(conn: asyncpg.Connection, run_id: UUID) -> dict[str, Any]:
    row = await conn.fetchrow(f"select {RUN_COLUMNS}{RUN_FROM} where r.id = $1", run_id)
    if row is None:
        raise not_found("eval run")
    return _run(row)


async def _results(conn: asyncpg.Connection, run_id: UUID) -> list[Any]:
    return list(
        await conn.fetch(f"select {RESULT_COLUMNS} from eval_results where run_id = $1", run_id)
    )


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def start_run(body: RunCreate, request: Request, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Queue a run of one config against one frozen eval set. The set must be
    frozen and the config's index ready, so every run measures the same thing."""
    redis = request.app.state.redis
    if redis is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is not configured")
    params = RunParams.model_validate(body.model_dump(exclude={"config_id", "eval_set_id"}))
    try:
        # Fail now, not in the worker, when the server lacks a provider or store.
        spec = await load_spec(pool, auth.workspace_id, body.config_id)
        cut = cutoffs(spec, params.ks)
        if not cut.ks:
            raise _unprocessable(
                f"no requested k fits: this config gives the model {cut.context_size} chunks,"
                f" and every k in {params.ks} is larger"
            )
        resolve_stages(spec, pool)
        get_judge(params.judge)
        run_id, job_id = await create_run(
            pool, auth.workspace_id, body.config_id, body.eval_set_id, params
        )
    except NotFound as exc:
        raise not_found(exc.what) from None
    except LookupError:
        raise not_found("config") from None
    except RunRejected as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except (ProviderNotConfigured, VectorStoreUnavailable) as exc:
        raise _unavailable(exc) from exc
    try:
        await enqueue_eval_run(pool, redis, auth.workspace_id, run_id, job_id)
    except RuntimeError as exc:
        logger.exception("could not enqueue eval run %s", run_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is unavailable; try again"
        ) from exc
    # A k larger than the context would only repeat a smaller one, so it is dropped.
    return {"id": run_id, "job_id": job_id, "status": "queued", **cut.as_json()}


@router.get("")
async def list_runs(
    auth: Auth,
    pool: Pool,
    eval_set_id: UUID | None = None,
    config_id: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[dict[str, Any]]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        rows = await conn.fetch(
            f"select {RUN_COLUMNS}{RUN_FROM}"
            " where ($1::uuid is null or r.eval_set_id = $1)"
            " and ($2::uuid is null or r.config_id = $2)"
            " order by r.created_at desc, r.id limit $3 offset $4",
            eval_set_id,
            config_id,
            limit,
            offset,
        )
    return [_run(r) for r in rows]


# Declared before /{run_id} so "compare" and "diff" are not read as run ids.
@router.get("/compare")
async def compare_runs(
    auth: Auth,
    pool: Pool,
    ids: Annotated[str, Query(min_length=1, max_length=400)],
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Finished runs on the same eval set, side by side. The first id is the
    baseline: every other run is compared with it case by case, and a difference
    whose 95% interval includes zero is labelled "no measurable change".

    Runs that did not measure the same thing (another corpus, evidence-match
    threshold or judge) are refused with 422. `allow_mismatch=true` compares
    them anyway: the differences are listed under `warnings` and the metrics
    they spoil are labelled "not_comparable". A metric with a value in only one
    of two runs for some case is "not_comparable" as well, with the dropped
    pairs counted."""
    try:
        run_ids = [UUID(part.strip()) for part in ids.split(",") if part.strip()]
    except ValueError:
        raise _unprocessable("ids must be a comma-separated list of run ids") from None
    if not 2 <= len(run_ids) <= 6 or len(set(run_ids)) != len(run_ids):
        raise _unprocessable("give between 2 and 6 different run ids")
    async with workspace_tx(pool, auth.workspace_id) as conn:
        runs = [await _get_run(conn, run_id) for run_id in run_ids]
        warnings = _comparable(runs, allow_mismatch)
        rows = [{r["case_id"]: r for r in await _results(conn, run_id)} for run_id in run_ids]
    values = [values_by_case(list(r.values())) for r in rows]
    differences = []
    for i in range(1, len(runs)):
        metrics = {m for v in values[i].values() for m in v}
        found = paired_differences(
            values[0],
            values[i],
            baseline_rows=rows[0],
            other_rows=rows[i],
            unlabelled=unlabelled_metrics(warnings[i - 1], metrics),
        )
        differences.append({"run_id": run_ids[i], "warnings": warnings[i - 1], **found})
    return {
        "eval_set": {
            "id": runs[0]["eval_set_id"],
            "name": runs[0]["eval_set_name"],
            "version": runs[0]["eval_set_version"],
        },
        "baseline": run_ids[0],
        "runs": runs,
        "differences": differences,
    }


def _comparable(runs: list[dict[str, Any]], allow_mismatch: bool) -> list[list[dict[str, str]]]:
    """422 unless the runs can be compared. Returns, for each run after the
    first, how it differs from the baseline in what it measured (empty unless
    `allow_mismatch`)."""
    unfinished = [str(r["id"]) for r in runs if r["status"] != "succeeded"]
    if unfinished:
        raise _unprocessable(f"only finished runs can be compared; not finished: {unfinished}")
    if len({r["eval_set_id"] for r in runs}) != 1:
        raise _unprocessable(
            "runs can only be compared on the same eval set version; these used different ones"
        )
    found = [mismatches(runs[0], other) for other in runs[1:]]
    if any(found) and not allow_mismatch:
        what = sorted({m["what"] for per_run in found for m in per_run})
        raise _unprocessable(
            f"these runs did not measure the same thing: they differ in {', '.join(what)}."
            " Pass allow_mismatch=true to compare anyway; the affected metrics are then"
            " not labelled."
        )
    return found


@router.get("/diff")
async def diff_runs(
    auth: Auth,
    pool: Pool,
    a: UUID,
    b: UUID,
    metric: Annotated[
        str | None, Query(pattern=r"^(faithfulness|correctness|hit@\d{1,3})$")
    ] = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Cases whose verdict flipped between run `a` and run `b`, with both answers
    and both sets of retrieved chunks. Without `metric`: faithfulness,
    correctness, and hit@k for the largest k both runs measured. A case one run
    passed and the other could not answer at all is listed too, with `null` on
    the side that failed. The same comparability rules as `compare` apply."""
    if a == b:
        raise _unprocessable("a and b must be different runs")
    async with workspace_tx(pool, auth.workspace_id) as conn:
        run_a, run_b = await _get_run(conn, a), await _get_run(conn, b)
        [warnings] = _comparable([run_a, run_b], allow_mismatch)
        rows_a, rows_b = await _results(conn, a), await _results(conn, b)
        metrics = [metric] if metric else default_flip_metrics(rows_a, rows_b)
        flips = flipped_cases(rows_a, rows_b, metrics)
        by_a = {r["case_id"]: r for r in rows_a}
        by_b = {r["case_id"]: r for r in rows_b}
        shown = [row for case_id, _ in flips for row in (by_a[case_id], by_b[case_id])]
        chunks = await _chunk_texts(conn, shown)
        cases = {
            r["id"]: r
            for r in await conn.fetch(
                "select id, question, reference_answer from eval_cases where id = any($1::uuid[])",
                [case_id for case_id, _ in flips],
            )
        }
    directions = [flip_direction(f) for _, f in flips]
    return {
        "a": a,
        "b": b,
        "metrics": metrics,
        "warnings": warnings,
        "improved": sum(1 for improved, _ in directions if improved),
        "regressed": sum(1 for _, regressed in directions if regressed),
        "cases": [
            {
                "case_id": case_id,
                "question": cases[case_id]["question"] if case_id in cases else None,
                "reference_answer": (
                    cases[case_id]["reference_answer"] if case_id in cases else None
                ),
                "flipped": flipped,
                "a": _result(by_a[case_id], chunks),
                "b": _result(by_b[case_id], chunks),
            }
            for case_id, flipped in flips
        ],
    }


async def _chunk_texts(conn: asyncpg.Connection, rows: list[Any]) -> dict[str, dict[str, Any]]:
    """Text and source of every chunk the given results retrieved. Chunks are
    immutable; one that is gone (its document was deleted) is simply absent."""
    ids = {
        UUID(item["chunk_id"])
        for row in rows
        for column in ("retrieved_json", "candidates_json")
        for item in json.loads(row[column])
    }
    if not ids:
        return {}
    found = await conn.fetch(
        "select ch.id, ch.text, ch.metadata_json, d.filename from chunks ch"
        " join documents d on d.id = ch.document_id where ch.id = any($1::uuid[])",
        list(ids),
    )
    out = {}
    for r in found:
        meta = json.loads(r["metadata_json"])
        out[str(r["id"])] = {
            "text": r["text"],
            "filename": r["filename"],
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
            "heading_path": meta.get("heading_path", []),
        }
    return out


def _result(row: Any, chunks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scores = json.loads(row["scores_json"])
    return {
        "case_id": row["case_id"],
        "answer": row["answer"],
        "error": row["error"],
        "refused": row["refused"],
        "has_valid_citation": row["has_valid_citation"],
        "metrics": scores.get("metrics", {}),
        "passed": scores.get("passed", {}),
        "judge": scores.get("judge", {}),
        "unanswerable": scores.get("unanswerable", False),
        "retrieved": [
            item | chunks.get(item["chunk_id"], {"text": None})
            for item in json.loads(row["retrieved_json"])
        ],
        # What retrieval returned before any reranker chose from it.
        "candidates": [
            item | chunks.get(item["chunk_id"], {"text": None})
            for item in json.loads(row["candidates_json"])
        ],
        "citations": json.loads(row["citations_json"]),
        "latency_ms": row["latency_ms"],
        "stage_latency_ms": json.loads(row["stage_latency_json"]),
        "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"],
        "cost_usd": None if row["cost_usd"] is None else float(row["cost_usd"]),
        "judge_cost_usd": float(row["judge_cost_usd"]),
    }


@router.get("/{run_id}")
async def get_run(run_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Status, progress and summary. While the run is going the summary is
    computed from the cases scored so far, and `summary_final` is false."""
    async with workspace_tx(pool, auth.workspace_id) as conn:
        run = await _get_run(conn, run_id)
        counts = await conn.fetchrow(
            "select count(*) filter (where error is null) as done,"
            " count(*) filter (where error is not null) as failed"
            " from eval_results where run_id = $1",
            run_id,
        )
        partial = None if run["summary"] else await _results(conn, run_id)
    run["progress"] = {
        "done": counts["done"],
        "failed": counts["failed"],
        "total": run["total_cases"],
    }
    run["summary_final"] = run["summary"] is not None
    run["retryable"] = run["status"] == "failed"
    if partial:
        run["summary"] = summarise(partial, total=run["total_cases"])
    return run


@router.post("/{run_id}/retry", status_code=status.HTTP_202_ACCEPTED)
async def retry_run(run_id: UUID, request: Request, auth: Auth, pool: Pool) -> dict[str, Any]:
    """Queue a failed run again. Cases already answered and judged are kept;
    only the failed and unjudged ones are done again. If the corpus is no longer
    the one the run started with, its results (and any labels on them) are
    deleted and it starts from the first case: `restarted_from_scratch` says so.
    409 when the run is not failed or the index is not ready."""
    redis = request.app.state.redis
    if redis is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is not configured")
    try:
        job_id, from_scratch = await restart_run(pool, auth.workspace_id, run_id)
    except NotFound as exc:
        raise not_found(exc.what) from None
    except RunRejected as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except (ProviderNotConfigured, VectorStoreUnavailable) as exc:
        raise _unavailable(exc) from exc
    try:
        await enqueue_eval_run(pool, redis, auth.workspace_id, run_id, job_id)
    except RuntimeError as exc:
        logger.exception("could not enqueue eval run %s", run_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "job queue is unavailable; try again"
        ) from exc
    return {
        "id": run_id,
        "job_id": job_id,
        "status": "queued",
        "restarted_from_scratch": from_scratch,
    }


@router.get("/{run_id}/results")
async def list_results(
    run_id: UUID,
    auth: Auth,
    pool: Pool,
    only: Literal["failed", "refused", "uncited"] | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Per-case results: question, answer, scores, the retrieved chunks with
    their text, and citations. `only` narrows to cases that could not be
    answered, were refused, or carry neither a citation nor a refusal."""
    where = {
        None: "",
        "failed": " and er.error is not null",
        "refused": " and er.refused",
        "uncited": " and er.error is null and er.has_valid_citation = false",
    }[only]
    columns = ", ".join(f"er.{c.strip()}" for c in RESULT_COLUMNS.split(","))
    async with workspace_tx(pool, auth.workspace_id) as conn:
        await _get_run(conn, run_id)
        total = await conn.fetchval(
            f"select count(*) from eval_results er where er.run_id = $1{where}", run_id
        )
        rows = await conn.fetch(
            f"select {columns}, ec.question, ec.reference_answer,"
            " ec.gold_evidence_json from eval_results er"
            " join eval_cases ec on ec.id = er.case_id"
            f" where er.run_id = $1{where} order by ec.created_at, ec.id limit $2 offset $3",
            run_id,
            limit,
            offset,
        )
        chunks = await _chunk_texts(conn, list(rows))
        labels = await conn.fetch(
            "select case_id, metric, passed, note from judge_labels"
            " where run_id = $1 and case_id = any($2::uuid[])",
            run_id,
            [r["case_id"] for r in rows],
        )
    by_case: dict[UUID, dict[str, Any]] = {}
    for label in labels:
        by_case.setdefault(label["case_id"], {})[label["metric"]] = {
            "passed": label["passed"],
            "note": label["note"],
        }
    return {
        "total": total,
        "results": [
            {
                "question": r["question"],
                "reference_answer": r["reference_answer"],
                "gold_evidence": json.loads(r["gold_evidence_json"]),
                "human_labels": by_case.get(r["case_id"], {}),
                **_result(r, chunks),
            }
            for r in rows
        ],
    }


@router.put("/{run_id}/results/{case_id}/labels/{metric}")
async def put_label(
    run_id: UUID, case_id: UUID, metric: Metric, body: LabelBody, auth: Auth, pool: Pool
) -> dict[str, Any]:
    """Record (or change) your own verdict on one answer, to check the judge
    against. Labels do not alter the run's scores."""
    async with workspace_tx(pool, auth.workspace_id) as conn:
        exists = await conn.fetchval(
            "select error is null from eval_results where run_id = $1 and case_id = $2",
            run_id,
            case_id,
        )
        if exists is None:
            raise not_found("eval result")
        if not exists:
            raise HTTPException(
                status.HTTP_409_CONFLICT, "this case has no answer to label: it failed"
            )
        row = await conn.fetchrow(
            "insert into judge_labels (workspace_id, run_id, case_id, metric, passed, note)"
            " values ($1, $2, $3, $4, $5, $6)"
            " on conflict (run_id, case_id, metric) do update set passed = excluded.passed,"
            " note = excluded.note, updated_at = now()"
            " returning run_id, case_id, metric, passed, note, created_at, updated_at",
            auth.workspace_id,
            run_id,
            case_id,
            metric,
            body.passed,
            body.note,
        )
    return record(row)


@router.get("/{run_id}/judge-agreement")
async def judge_agreement(run_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    """How well the judge's pass/fail verdicts match the hand labels, per
    metric, over the answers the judge actually judged. A verdict a rule made
    without the judge (a refused answerable question scores correctness 0) says
    nothing about the judge, so such labels are counted apart."""
    async with workspace_tx(pool, auth.workspace_id) as conn:
        await _get_run(conn, run_id)
        rows = await conn.fetch(
            "select l.metric, l.passed as human, er.scores_json->'passed'->>l.metric as judge,"
            " coalesce(er.scores_json->'judge'->l.metric->>'judged', 'false') = 'true' as judged"
            " from judge_labels l join eval_results er"
            " on er.run_id = l.run_id and er.case_id = l.case_id where l.run_id = $1",
            run_id,
        )
    out: dict[str, Any] = {}
    for metric in JUDGED_METRICS:
        mine = [r for r in rows if r["metric"] == metric]
        pairs = [(r["human"], r["judge"] == "true") for r in mine if r["judged"] and r["judge"]]
        by_rule = sum(1 for r in mine if not r["judged"] and r["judge"] is not None)
        entry: dict[str, Any] = {
            "n": len(pairs),
            # Labelled answers whose verdict a rule made, not the judge: left out.
            "excluded_not_judged": by_rule,
            # Labelled answers with no verdict at all (the judge call failed).
            "labels_without_verdict": len(mine) - len(pairs) - by_rule,
            "agreement": None,
            "warning": None,
        }
        if pairs:
            entry["agreement"] = dataclasses.asdict(
                agreement([h for h, _ in pairs], [j for _, j in pairs])
            )
        if len(pairs) < MIN_LABELS_FOR_AGREEMENT:
            entry["warning"] = (
                f"only {len(pairs)} labelled answers; with fewer than"
                f" {MIN_LABELS_FOR_AGREEMENT} the agreement figure is unreliable"
            )
        out[metric] = entry
    return out
