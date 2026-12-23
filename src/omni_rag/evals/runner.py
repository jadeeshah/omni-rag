"""Run one config against one frozen eval set.

An eval run calls the same `answer()` as production, once per accepted case,
then scores what came back:

- retrieval: the chunks the answer was given, against the case's gold evidence;
- generation: an LLM judge for faithfulness (is the answer supported by those
  chunks?) and correctness (does it agree with the reference answer?);
- refusals: an unanswerable case is right when the answer refuses, and an
  answerable case that is refused scores zero on correctness without a judge;
- cost and latency of answering, kept apart from the cost of judging.

Each case is stored in its own transaction as soon as it is scored, so a run
that is retried or resumed picks up where it stopped and pays for nothing twice.
A case whose answer could not be produced is stored with its error and is tried
again on resume; a case whose judge failed keeps its answer and counts as a
judge error. Problems no retry of a single case can fix (a provider or vector
store the server cannot use, the config or eval set gone) stop the run.
"""

import asyncio
import json
import logging
import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg
from pydantic import BaseModel, ConfigDict, Field, field_validator

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.evals.judges import Judge, JudgeSpec, JudgeVerdict, get_judge
from omni_rag.evals.metrics import DEFAULT_MATCH_THRESHOLD, Evidence, Retrieved, retrieval_scores
from omni_rag.evals.stats import bootstrap_ci
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.ingest import load_spec, refresh_index_status
from omni_rag.jobs import insert_job
from omni_rag.pipeline import Answer, _resolve_embedder, _resolve_llm, _resolve_reranker, answer
from omni_rag.rerank.base import Reranker
from omni_rag.textcheck import strip_unstorable
from omni_rag.types import LLM, Embedder
from omni_rag.vectorstores import VectorStoreUnavailable, get_vector_store

logger = logging.getLogger(__name__)

EVAL_RUN_JOB_KIND = "eval_run"
ANSWER_USAGE_KIND = "eval_answer"
JUDGE_USAGE_KIND = "eval_judge"
JUDGED_METRICS = ("faithfulness", "correctness")
# When the first cases all fail the same way the provider is down, not the cases
# bad: stop instead of walking the whole set.
ABORT_AFTER_FAILURES = 5
MAX_ERROR_CHARS = 2000

# Nothing a single case can do about these; the run stops.
_JOB_LEVEL = (
    ProviderNotConfigured,  # includes a vector store this server is not set up for
    VectorStoreUnavailable,
    LookupError,
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    OSError,
)


class RunParams(BaseModel):
    """Everything besides the config and the eval set that the numbers depend on."""

    model_config = ConfigDict(extra="forbid")

    judge: JudgeSpec
    ks: list[int] = Field(default=[1, 3, 5, 10], min_length=1, max_length=6)
    # Share of a gold passage's tokens a chunk must contain to count as a hit.
    match_threshold: float = Field(default=DEFAULT_MATCH_THRESHOLD, gt=0.0, le=1.0)
    concurrency: int = Field(default=4, ge=1, le=16)

    @field_validator("ks")
    @classmethod
    def _ks(cls, value: list[int]) -> list[int]:
        if any(k < 1 or k > 100 for k in value):
            raise ValueError("each k must be between 1 and 100")
        if len(set(value)) != len(value):
            raise ValueError("ks must not repeat")
        return sorted(value)


class RunRejected(Exception):
    """The run cannot start as things stand (set not frozen, index not ready...)."""


class NotFound(LookupError):
    def __init__(self, what: str) -> None:
        super().__init__(f"{what} not found")
        self.what = what


class RunAborted(RuntimeError):
    """The run was stopped early because nothing was working."""


@dataclass(frozen=True)
class Stages:
    """The config's model clients, resolved once per run rather than per case."""

    llm: LLM
    embedder: Embedder | None
    reranker: Reranker | None


def resolve_stages(
    spec: PipelineSpec,
    pool: asyncpg.Pool,
    *,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> Stages:
    """Raises ProviderNotConfigured when the server lacks a key, package or store
    the config needs. Called when a run is requested and again when it starts."""
    llm = llm if llm is not None else _resolve_llm(spec)
    if spec.reranker is not None and reranker is None:
        reranker = _resolve_reranker(spec)
    if spec.retriever.mode == "keyword":
        embedder = None
    else:
        if embedder is None:
            embedder = _resolve_embedder(spec)
        get_vector_store(spec.vector_store, pool=pool)
    return Stages(llm=llm, embedder=embedder, reranker=reranker)


async def create_run(
    pool: asyncpg.Pool, workspace_id: UUID, config_id: UUID, eval_set_id: UUID, params: RunParams
) -> tuple[UUID, UUID]:
    """Insert the run and its job (one transaction). Returns (run id, job id).

    Raises NotFound for an unknown config or eval set, RunRejected when the set
    is not frozen, has no accepted case, or the config's index is not ready for
    the documents the workspace holds now.
    """
    try:
        await load_spec(pool, workspace_id, config_id)
    except LookupError:
        raise NotFound("config") from None
    index = await refresh_index_status(pool, workspace_id, config_id)
    if index != "ready":
        raise RunRejected(
            f"the index for this config is {index!r}; build it and wait until it is ready"
        )
    async with workspace_tx(pool, workspace_id) as conn:
        eval_set = await conn.fetchrow(
            "select frozen_at from eval_sets where id = $1 for share", eval_set_id
        )
        if eval_set is None:
            raise NotFound("eval set")
        if eval_set["frozen_at"] is None:
            raise RunRejected(
                "the eval set is not frozen; freeze it so every run measures the same cases"
            )
        if not await conn.fetchval("select exists (select 1 from documents)"):
            raise RunRejected("there are no documents to answer from")
        total = await conn.fetchval(
            "select count(*) from eval_cases where eval_set_id = $1 and review_status = 'accepted'",
            eval_set_id,
        )
        if not total:
            raise RunRejected("the eval set has no accepted cases")
        run_id: UUID = await conn.fetchval(
            "insert into eval_runs (workspace_id, config_id, eval_set_id, status, params_json,"
            " total_cases) values ($1, $2, $3, 'queued', $4::jsonb, $5) returning id",
            workspace_id,
            config_id,
            eval_set_id,
            params.model_dump_json(),
            total,
        )
        job_id = await insert_job(conn, workspace_id, EVAL_RUN_JOB_KIND, {"run_id": str(run_id)})
        await conn.execute("update eval_runs set job_id = $2 where id = $1", run_id, job_id)
    return run_id, job_id


@dataclass
class _Progress:
    answered: int = 0
    answer_failures: int = 0
    judged: int = 0
    judge_failures: int = 0
    last_error: str = ""
    fatal: list[BaseException] = field(default_factory=list)
    stop: asyncio.Event = field(default_factory=asyncio.Event)

    def abort(self, exc: BaseException) -> None:
        self.fatal.append(exc)
        self.stop.set()


async def run_eval(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    run_id: UUID,
    *,
    judge: Judge | None = None,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> dict[str, Any]:
    """Score every accepted case the run has not finished yet, then write and
    return the summary. The keyword arguments let tests inject model stand-ins;
    production resolves all of them from the config and the run's judge spec."""
    async with workspace_tx(pool, workspace_id) as conn:
        run = await conn.fetchrow(
            "select config_id, eval_set_id, status, params_json, summary_json"
            " from eval_runs where id = $1",
            run_id,
        )
    if run is None:
        raise NotFound("eval run")
    if run["status"] == "succeeded":  # a finished run is never recomputed
        return dict(json.loads(run["summary_json"] or "{}"))
    params = RunParams.model_validate_json(run["params_json"])
    config_id: UUID = run["config_id"]
    try:
        spec = await load_spec(pool, workspace_id, config_id)
    except LookupError:
        raise NotFound("config") from None
    stages = resolve_stages(spec, pool, llm=llm, embedder=embedder, reranker=reranker)
    if judge is None:
        judge = get_judge(params.judge)

    async with workspace_tx(pool, workspace_id) as conn:
        eval_set = await conn.fetchrow(
            "select name, version, frozen_at from eval_sets where id = $1", run["eval_set_id"]
        )
        if eval_set is None:
            raise NotFound("eval set")
        cases = await conn.fetch(
            "select id, question, reference_answer, gold_evidence_json, metadata_json"
            " from eval_cases where eval_set_id = $1 and review_status = 'accepted'"
            " order by created_at, id",
            run["eval_set_id"],
        )
        done = {
            r["case_id"]
            for r in await conn.fetch(
                "select case_id from eval_results where run_id = $1 and error is null", run_id
            )
        }
        await conn.execute(
            "update eval_runs set status = 'running', started_at = coalesce(started_at, now()),"
            " error = null, total_cases = $2 where id = $1",
            run_id,
            len(cases),
        )

    progress = _Progress()
    gate = asyncio.Semaphore(params.concurrency)

    async def one(case: asyncpg.Record) -> None:
        async with gate:
            if progress.stop.is_set():
                return
            try:
                await _evaluate_case(
                    pool, workspace_id, run_id, config_id, spec, params, stages, judge, case,
                    progress,
                )  # fmt: skip
            except BaseException as exc:
                # Job-level by nature, or unexpected: either way the run cannot
                # vouch for its numbers, so it stops and the attempt fails.
                progress.abort(exc)
                if not isinstance(exc, Exception):
                    raise

    await asyncio.gather(*(one(c) for c in cases if c["id"] not in done))
    if progress.fatal:
        raise progress.fatal[0]

    summary = await summarise_run(pool, workspace_id, run_id, spec, params, dict(eval_set))
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute(
            "update eval_runs set status = 'succeeded', finished_at = now(), error = null,"
            " summary_json = $2::jsonb where id = $1 and status <> 'succeeded'",
            run_id,
            json.dumps(summary),
        )
    return summary


def _evidence(case: asyncpg.Record) -> list[Evidence]:
    return [
        Evidence(document_id=UUID(str(e["document_id"])), passage=e["passage"], page=e.get("page"))
        for e in json.loads(case["gold_evidence_json"])
    ]


async def _evaluate_case(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    run_id: UUID,
    config_id: UUID,
    spec: PipelineSpec,
    params: RunParams,
    stages: Stages,
    judge: Judge,
    case: asyncpg.Record,
    progress: _Progress,
) -> None:
    case_id: UUID = case["id"]
    metadata = json.loads(case["metadata_json"])
    unanswerable = bool(metadata.get("unanswerable"))
    try:
        result = await answer(
            pool,
            workspace_id,
            case["question"],
            spec,
            config_id=config_id,
            llm=stages.llm,
            embedder=stages.embedder,
            reranker=stages.reranker,
            log=False,  # no production query log for an eval question
            usage_kind=ANSWER_USAGE_KIND,
        )
    except _JOB_LEVEL:
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
        logger.warning("eval run %s: case %s could not be answered: %s", run_id, case_id, error)
        await _store_failure(pool, workspace_id, run_id, case_id, unanswerable, error)
        progress.answer_failures += 1
        progress.last_error = error
        if progress.answered == 0 and progress.answer_failures >= ABORT_AFTER_FAILURES:
            raise RunAborted(
                f"the first {progress.answer_failures} cases could not be answered;"
                f" last error: {error}"
            ) from exc
        return
    progress.answered += 1

    metrics: dict[str, float] = {}
    evidence = _evidence(case)
    if evidence:
        retrieved = [
            Retrieved(chunk_id=c.chunk_id, document_id=c.document_id, text=c.text)
            for c in result.retrieved
        ]
        metrics.update(
            retrieval_scores(
                evidence, retrieved, ks=tuple(params.ks), threshold=params.match_threshold
            )
        )
    metrics["cited"] = 1.0 if result.has_valid_citation else 0.0
    if unanswerable:
        metrics["refusal_accuracy"] = 1.0 if result.refused else 0.0
    else:
        metrics["wrongly_refused"] = 1.0 if result.refused else 0.0

    passed: dict[str, bool] = {}
    judged: dict[str, dict[str, Any]] = {}
    reference = case["reference_answer"]
    calls: dict[str, Any] = {}
    if not result.refused:
        # A refusal makes no claim, so there is nothing to check against the sources.
        calls["faithfulness"] = judge.faithfulness(
            case["question"], result.text, [c.text for c in result.retrieved]
        )
    if reference and not unanswerable:
        if result.refused:
            metrics["correctness"] = 0.0
            passed["correctness"] = False
            judged["correctness"] = {"reason": "refused an answerable question", "judged": False}
        else:
            calls["correctness"] = judge.correctness(case["question"], result.text, reference)
    verdicts = await asyncio.gather(*calls.values(), return_exceptions=True)
    spent: list[JudgeVerdict] = []
    for metric, verdict in zip(calls, verdicts, strict=True):
        if isinstance(verdict, BaseException):
            if isinstance(verdict, _JOB_LEVEL) or not isinstance(verdict, Exception):
                raise verdict  # a judge the server cannot use, or cancellation
            judged[metric] = {"error": f"{type(verdict).__name__}: {verdict}"[:MAX_ERROR_CHARS]}
            continue
        spent.append(verdict)
        info: dict[str, Any] = {
            "reason": strip_unstorable(verdict.reason or "")[:MAX_ERROR_CHARS],
            "cost_usd": verdict.cost_usd,
        }
        if verdict.error:
            info["error"] = strip_unstorable(str(verdict.error))[:MAX_ERROR_CHARS]
        else:
            metrics[metric] = float(verdict.score)
            passed[metric] = bool(verdict.passed)
        judged[metric] = info
    judge_cost = sum(v.cost_usd for v in spent)
    if spent:
        async with workspace_tx(pool, workspace_id) as conn:
            await conn.executemany(
                "insert into usage_log (workspace_id, kind, model, tokens, cost_usd, config_id)"
                " values ($1, $2, $3, $4, $5, $6)",
                [
                    (
                        workspace_id,
                        JUDGE_USAGE_KIND,
                        judge.model,
                        v.input_tokens + v.output_tokens,
                        _money(v.cost_usd),
                        config_id,
                    )
                    for v in spent
                ],
            )

    await _store_result(
        pool,
        workspace_id,
        run_id,
        case_id,
        result,
        {"metrics": metrics, "passed": passed, "judge": judged, "unanswerable": unanswerable},
        judge_cost,
    )

    failures = sum(1 for info in judged.values() if "error" in info)
    if calls:
        progress.judged += len(calls) - failures
        progress.judge_failures += failures
        if progress.judged == 0 and progress.judge_failures >= ABORT_AFTER_FAILURES:
            last = next(info["error"] for info in judged.values() if "error" in info)
            raise RunAborted(
                f"the judge failed on its first {progress.judge_failures} calls; last error: {last}"
            )


_UPSERT = (
    "insert into eval_results (run_id, case_id, workspace_id, retrieved_chunk_ids, answer,"
    " scores_json, latency_ms, cost_usd, retrieved_json, citations_json, refused,"
    " has_valid_citation, stage_latency_json, input_tokens, output_tokens, judge_cost_usd, error)"
    " values ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9::jsonb, $10::jsonb, $11, $12, $13::jsonb,"
    " $14, $15, $16, $17)"
    # Only a case that failed before is ever written again.
    " on conflict (run_id, case_id) do update set"
    " retrieved_chunk_ids = excluded.retrieved_chunk_ids, answer = excluded.answer,"
    " scores_json = excluded.scores_json, latency_ms = excluded.latency_ms,"
    " cost_usd = excluded.cost_usd, retrieved_json = excluded.retrieved_json,"
    " citations_json = excluded.citations_json, refused = excluded.refused,"
    " has_valid_citation = excluded.has_valid_citation,"
    " stage_latency_json = excluded.stage_latency_json, input_tokens = excluded.input_tokens,"
    " output_tokens = excluded.output_tokens, judge_cost_usd = excluded.judge_cost_usd,"
    " error = excluded.error, created_at = now()"
    " where eval_results.error is not null"
)


async def _write(pool: asyncpg.Pool, workspace_id: UUID, args: tuple[Any, ...]) -> None:
    try:
        async with workspace_tx(pool, workspace_id) as conn:
            await conn.execute(_UPSERT, *args)
    except asyncpg.ForeignKeyViolationError as exc:
        raise NotFound("eval run or case") from exc  # deleted while the run was going


async def _store_failure(
    pool: asyncpg.Pool, ws: UUID, run_id: UUID, case_id: UUID, unanswerable: bool, error: str
) -> None:
    scores = {"metrics": {}, "passed": {}, "judge": {}, "unanswerable": unanswerable}
    await _write(
        pool,
        ws,
        (run_id, case_id, ws, [], None, json.dumps(scores), None, None, "[]", "[]", None, None,
         "{}", 0, 0, _money(0.0), strip_unstorable(error)),
    )  # fmt: skip


async def _store_result(
    pool: asyncpg.Pool,
    ws: UUID,
    run_id: UUID,
    case_id: UUID,
    result: Answer,
    scores: dict[str, Any],
    judge_cost: float,
) -> None:
    retrieved = [
        {
            "rank": rank,
            "chunk_id": str(c.chunk_id),
            "document_id": str(c.document_id),
            "score": c.score,
            "rerank_score": c.rerank_score,
        }
        for rank, c in enumerate(result.retrieved, start=1)
    ]
    citations = [{"n": c.n, "chunk_id": str(c.chunk_id)} for c in result.citations]
    await _write(
        pool,
        ws,
        (
            run_id,
            case_id,
            ws,
            [c.chunk_id for c in result.retrieved],
            strip_unstorable(result.text),  # model output; a NUL would fail the insert
            json.dumps(scores),
            result.latency_ms,
            _money(result.cost_usd),
            json.dumps(retrieved),
            json.dumps(citations),
            result.refused,
            result.has_valid_citation,
            json.dumps(result.stage_latency_ms),
            result.input_tokens,
            result.output_tokens,
            _money(judge_cost),
            None,
        ),
    )


def _money(value: float) -> Decimal:
    return Decimal(str(round(value, 6)))


# --- summary -------------------------------------------------------------------


def case_values(row: Any) -> dict[str, float]:
    """Every per-case number of a stored result, by metric name. A case whose
    answer failed has none, so it drops out of every mean and every paired test."""
    if row["error"] is not None:
        return {}
    scores = row["scores_json"]
    if isinstance(scores, str):
        scores = json.loads(scores)
    values = {k: float(v) for k, v in scores.get("metrics", {}).items()}
    if row["latency_ms"] is not None:
        values["latency_ms"] = float(row["latency_ms"])
    if row["cost_usd"] is not None:
        values["cost_usd"] = float(row["cost_usd"])
    return values


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, q in (0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(q / 100 * len(ordered)), 1) - 1]


def summarise(rows: list[Any], *, total: int) -> dict[str, Any]:
    """Aggregate stored results. Every metric is a mean over the cases where it
    is defined, with a 95% bootstrap interval and that number of cases."""
    per_metric: dict[str, list[float]] = {}
    judge_errors = dict.fromkeys(JUDGED_METRICS, 0)
    answer_cost = judge_cost = 0.0
    failed = refused = uncited = completed = 0
    for row in rows:
        if row["error"] is not None:
            failed += 1
            continue
        completed += 1
        refused += bool(row["refused"])
        uncited += row["has_valid_citation"] is False
        answer_cost += float(row["cost_usd"] or 0)
        judge_cost += float(row["judge_cost_usd"] or 0)
        for name, value in case_values(row).items():
            per_metric.setdefault(name, []).append(value)
        scores = row["scores_json"]
        if isinstance(scores, str):
            scores = json.loads(scores)
        for metric, info in scores.get("judge", {}).items():
            if "error" in info and metric in judge_errors:
                judge_errors[metric] += 1
    metrics = {}
    for name in sorted(per_metric):
        ci = bootstrap_ci(per_metric[name])
        metrics[name] = {"mean": ci.mean, "low": ci.low, "high": ci.high, "n": ci.n}
    latencies = per_metric.get("latency_ms", [])
    return {
        "cases": {
            "total": total,
            "completed": completed,
            "failed": failed,
            "refused": refused,
            "uncited": uncited,
        },
        "metrics": metrics,
        "judge_errors": judge_errors,
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "cost_usd": {
            "answers": round(answer_cost, 6),
            "judge": round(judge_cost, 6),
            "total": round(answer_cost + judge_cost, 6),
            "per_query": round(answer_cost / completed, 6) if completed else None,
        },
    }


RESULT_COLUMNS = (
    "run_id, case_id, answer, scores_json, latency_ms, cost_usd, judge_cost_usd, retrieved_json,"
    " citations_json, refused, has_valid_citation, stage_latency_json, input_tokens,"
    " output_tokens, error, created_at"
)


async def summarise_run(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    run_id: UUID,
    spec: PipelineSpec,
    params: RunParams,
    eval_set: dict[str, Any],
) -> dict[str, Any]:
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch(
            f"select {RESULT_COLUMNS} from eval_results where run_id = $1", run_id
        )
        total = await conn.fetchval("select total_cases from eval_runs where id = $1", run_id)
    summary = summarise(list(rows), total=total or len(rows))
    summary["params"] = params.model_dump(mode="json")
    summary["config"] = {"spec_hash": spec.spec_hash}
    summary["eval_set"] = {"name": eval_set["name"], "version": eval_set["version"]}
    return summary
