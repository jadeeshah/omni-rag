"""Run one config against one frozen eval set.

An eval run calls the same `answer()` as production, once per accepted case,
then scores what came back:

- retrieval: the chunks the answer was given, against the case's gold evidence,
  for every requested k that fits in that list (`recall@10` of a 5-chunk context
  would only repeat `recall@5`, so it is dropped), plus `pool_recall@k` /
  `pool_hit@k` on the list retrieval returned before any reranker chose from it;
- generation: an LLM judge for faithfulness (is the answer supported by those
  chunks?) and correctness (does it agree with the reference answer?);
- refusals: an unanswerable case is right when the answer refuses, and an
  answerable case that is refused scores zero on correctness without a judge;
- cost and latency of answering, kept apart from the cost of judging.

What a run may claim
--------------------
* The numbers describe one corpus. A fingerprint of what was indexed is taken
  when the run starts and checked again on every attempt, during the run and
  before the summary is written. If it moved, the run stops as `failed`.
* A case whose answer could not be produced is not scored on generation, so a
  config could look better by failing on its hard cases. Three things stop
  that: every metric reports how many cases it is missing and why;
  `failure_rate` is a metric of its own; and `faithfulness_strict` /
  `correctness_strict` count a failed answer or a failed judge call as 0.
* A run in which more than `max_failed_share` of the cases could not be
  answered ends `failed`, with its summary kept and marked partial.

Each case is stored in its own transaction as soon as it is scored, so a run
that is retried or resumed picks up where it stopped and pays for nothing
twice: a case whose answer failed is answered again, and a case whose judge
call failed is judged again from its stored answer. Failures are retried on the
job's next attempt while it has attempts left. Problems no retry of a single
case can fix (a provider or vector store the server cannot use, the config or
eval set gone, the corpus changed) stop the run.
"""

import asyncio
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg
from pydantic import BaseModel, ConfigDict, Field, field_validator

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.embedders._http import ProviderError
from omni_rag.evals.judges import Judge, JudgeSpec, JudgeVerdict, get_judge
from omni_rag.evals.metrics import DEFAULT_MATCH_THRESHOLD, Evidence, Retrieved, retrieval_scores
from omni_rag.evals.stats import bootstrap_ci
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.ingest import load_spec, refresh_index_status
from omni_rag.jobs import insert_job
from omni_rag.pipeline import (
    InvalidQuestion,
    _resolve_embedder,
    _resolve_llm,
    _resolve_reranker,
    answer,
    retrieval_before_failure,
)
from omni_rag.rerank.base import Reranker
from omni_rag.retrieval import RetrievedChunk
from omni_rag.textcheck import strip_unstorable
from omni_rag.types import LLM, Embedder
from omni_rag.vectorstores import VectorStoreUnavailable, get_vector_store

logger = logging.getLogger(__name__)

EVAL_RUN_JOB_KIND = "eval_run"
ANSWER_USAGE_KIND = "eval_answer"
JUDGE_USAGE_KIND = "eval_judge"
JUDGED_METRICS = ("faithfulness", "correctness")
STRICT_METRICS = ("faithfulness_strict", "correctness_strict")
# When the first cases all fail the same way the provider is down, not the cases
# bad: stop instead of walking the whole set.
ABORT_AFTER_FAILURES = 5
# The corpus is checked again after every this many cases.
CORPUS_CHECK_EVERY = 20
MAX_ERROR_CHARS = 2000
MISSING_REASONS = ("answer_failed", "judge_error", "not_applicable", "not_run")


class RunRejected(Exception):
    """The run cannot start as things stand (set not frozen, index not ready...)."""


class NotFound(LookupError):
    def __init__(self, what: str) -> None:
        super().__init__(f"{what} not found")
        self.what = what


class RunAborted(RuntimeError):
    """The attempt was stopped early because nothing was working."""


class RunIncomplete(RuntimeError):
    """Some cases failed and the job has attempts left: they are tried again."""


class RunFailed(RuntimeError):
    """The run is over and cannot vouch for its numbers. Retrying the job as it
    is cannot help; `POST /eval-runs/{id}/retry` starts the failed part again."""


class CorpusChanged(RunFailed):
    """The documents or the index changed under the run."""


# Nothing a single case can do about these; the run stops.
_JOB_LEVEL = (
    ProviderNotConfigured,  # includes a vector store this server is not set up for
    VectorStoreUnavailable,
    LookupError,
    RunFailed,
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    OSError,
)
_OWN_ERRORS = (RunAborted, RunIncomplete, RunFailed, RunRejected, NotFound, InvalidQuestion)


def public_error(exc: BaseException) -> str:
    """What is stored and returned for an error: its class and wording of our
    own. Upstream text (provider URLs, response bodies) stays in the server log."""
    name = type(exc).__name__
    if isinstance(exc, _OWN_ERRORS):
        return f"{name}: {exc}"[:MAX_ERROR_CHARS]
    if isinstance(exc, ProviderNotConfigured):
        return f"{name}: provider {exc.provider!r} is not available on this server"
    if isinstance(exc, VectorStoreUnavailable):
        return f"{name}: vector store {exc.provider!r} is unavailable"
    if isinstance(exc, ProviderError):
        return f"{name}: the model provider returned an error"
    if isinstance(exc, TimeoutError):
        return f"{name}: a call timed out"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled: job timed out or worker shut down"
    if isinstance(exc, LookupError):
        return f"{name}: something the run needs no longer exists"
    return f"{name}: unexpected error (details are in the server log)"


class RunParams(BaseModel):
    """Everything besides the config and the eval set that the numbers depend on."""

    model_config = ConfigDict(extra="forbid")

    judge: JudgeSpec
    ks: list[int] = Field(default=[1, 3, 5, 10], min_length=1, max_length=6)
    # Share of a gold passage's tokens a chunk must contain to count as a hit.
    match_threshold: float = Field(default=DEFAULT_MATCH_THRESHOLD, gt=0.0, le=1.0)
    concurrency: int = Field(default=4, ge=1, le=16)
    # A run in which more than this share of the cases could not be answered
    # ends `failed`: its means would describe only the cases that worked.
    max_failed_share: float = Field(default=0.05, ge=0.0, le=1.0)

    @field_validator("ks")
    @classmethod
    def _ks(cls, value: list[int]) -> list[int]:
        if any(k < 1 or k > 100 for k in value):
            raise ValueError("each k must be between 1 and 100")
        if len(set(value)) != len(value):
            raise ValueError("ks must not repeat")
        return sorted(value)


@dataclass(frozen=True)
class Cutoffs:
    """Which k a config can honestly be scored at.

    `context_size` is how many chunks the model is given: the reranker's top_n
    when there is one, else the retriever's top_k. A k beyond it has nothing more
    to look at, so it is dropped rather than reported as a copy of a smaller k.
    `pool_size` is how many chunks retrieval returns before reranking."""

    context_size: int
    ks: list[int]
    dropped_ks: list[int]
    pool_size: int
    pool_ks: list[int]

    def as_json(self) -> dict[str, Any]:
        return {
            "context_size": self.context_size,
            "ks": self.ks,
            "dropped_ks": self.dropped_ks,
            "pool_size": self.pool_size,
            "pool_ks": self.pool_ks,
        }


def cutoffs(spec: PipelineSpec, ks: list[int]) -> Cutoffs:
    pool = spec.retriever.top_k
    context = spec.reranker.top_n if spec.reranker is not None else pool
    return Cutoffs(
        context_size=context,
        ks=[k for k in ks if k <= context],
        dropped_ks=[k for k in ks if k > context],
        pool_size=pool,
        pool_ks=[k for k in ks if k <= pool],
    )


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


# --- corpus fingerprint ----------------------------------------------------------


async def corpus_state(
    pool: asyncpg.Pool, workspace_id: UUID, config_id: UUID, spec: PipelineSpec
) -> tuple[str, dict[str, Any]]:
    """(index status, fingerprint of what is indexed for this config).

    `hash` covers every document id with its content hash, the config's chunk
    hash, its embedder and vector store, and the number of indexed chunks: any
    upload, deletion or rebuild changes it, which is how a run notices that the
    ground moved under it. `documents_hash` covers the documents alone: two
    configs chunk and embed differently by design, and their runs are comparable
    exactly when they answered from the same documents."""
    status = await refresh_index_status(pool, workspace_id, config_id)
    async with workspace_tx(pool, workspace_id) as conn:
        documents = await conn.fetch("select id, content_hash from documents order by id")
        chunk_count = await conn.fetchval(
            "select chunk_count from indexes where config_id = $1", config_id
        )
    keyword_only = spec.retriever.mode == "keyword"
    parts = {
        "documents": [[str(d["id"]), d["content_hash"]] for d in documents],
        "chunk_config_hash": spec.chunk_config_hash,
        "embedder": None if keyword_only else spec.embedder.registry_key,
        "vector_store": None if keyword_only else spec.vector_store.name,
        "chunk_count": int(chunk_count or 0),
    }
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
    documents_digest = hashlib.sha256(json.dumps(parts["documents"]).encode()).hexdigest()[:16]
    fingerprint = {
        "hash": digest,
        "documents_hash": documents_digest,
        "documents": len(documents),
        "chunk_count": parts["chunk_count"],
        "chunk_config_hash": parts["chunk_config_hash"],
        "embedder": parts["embedder"],
        "vector_store": parts["vector_store"],
    }
    return status, fingerprint


_CHANGED_HINT = (
    " Results so far are kept for inspection, but the run cannot be resumed:"
    " rebuild the index, wait until it is ready, then POST /eval-runs/{id}/retry,"
    " which starts the run again from the first case."
)


async def _check_corpus(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    config_id: UUID,
    spec: PipelineSpec,
    expected: dict[str, Any] | None,
) -> dict[str, Any]:
    """The current fingerprint. Raises CorpusChanged when the index is not ready
    or the fingerprint is not the one the run started with."""
    status, fingerprint = await corpus_state(pool, workspace_id, config_id, spec)
    if status != "ready":
        raise CorpusChanged(
            f"corpus changed during the run: the index is now {status!r}." + _CHANGED_HINT
        )
    if expected is not None and expected.get("hash") != fingerprint["hash"]:
        raise CorpusChanged(
            "corpus changed during the run: the documents or the index are not the"
            " ones it started with." + _CHANGED_HINT
        )
    return fingerprint


# --- creating a run -------------------------------------------------------------


async def create_run(
    pool: asyncpg.Pool, workspace_id: UUID, config_id: UUID, eval_set_id: UUID, params: RunParams
) -> tuple[UUID, UUID]:
    """Insert the run and its job (one transaction). Returns (run id, job id).

    Raises NotFound for an unknown config or eval set, RunRejected when the set
    is not frozen, has no accepted case, no requested k fits the config, or the
    config's index is not ready for the documents the workspace holds now.
    """
    try:
        spec = await load_spec(pool, workspace_id, config_id)
    except LookupError:
        raise NotFound("config") from None
    cut = cutoffs(spec, params.ks)
    if not cut.ks:
        raise RunRejected(
            f"no requested k fits: this config gives the model {cut.context_size} chunks,"
            f" and every k in {params.ks} is larger"
        )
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


async def restart_run(pool: asyncpg.Pool, workspace_id: UUID, run_id: UUID) -> tuple[UUID, bool]:
    """Queue a `failed` run again. Returns (new job id, started from scratch).

    Cases that were answered and judged are kept; only failed and unjudged ones
    are done again. When the corpus is no longer the one the run started with,
    nothing it stored is comparable with what comes next, so its results (and
    any labels on them) are deleted and the run starts over. Raises NotFound,
    or RunRejected when the run is not failed or the index is not ready."""
    async with workspace_tx(pool, workspace_id) as conn:
        run = await conn.fetchrow(
            "select config_id, status, corpus_json from eval_runs where id = $1", run_id
        )
    if run is None:
        raise NotFound("eval run")
    if run["status"] != "failed":
        raise RunRejected(f"only a failed run can be retried; this one is {run['status']!r}")
    try:
        spec = await load_spec(pool, workspace_id, run["config_id"])
    except LookupError:
        raise NotFound("config") from None
    status, fingerprint = await corpus_state(pool, workspace_id, run["config_id"], spec)
    if status != "ready":
        raise RunRejected(
            f"the index for this config is {status!r}; build it and wait until it is ready"
        )
    stored = json.loads(run["corpus_json"]) if run["corpus_json"] else None
    from_scratch = stored is not None and stored.get("hash") != fingerprint["hash"]
    async with workspace_tx(pool, workspace_id) as conn:
        claimed = await conn.fetchval(
            "update eval_runs set status = 'queued', error = null, summary_json = null,"
            " finished_at = null, corpus_json = case when $2 then null else corpus_json end"
            " where id = $1 and status = 'failed' returning id",
            run_id,
            from_scratch,
        )
        if claimed is None:
            raise RunRejected("only a failed run can be retried; this one was just restarted")
        if from_scratch:
            await conn.execute("delete from eval_results where run_id = $1", run_id)
        job_id = await insert_job(conn, workspace_id, EVAL_RUN_JOB_KIND, {"run_id": str(run_id)})
        await conn.execute("update eval_runs set job_id = $2 where id = $1", run_id, job_id)
    return job_id, from_scratch


# --- running --------------------------------------------------------------------


@dataclass
class _Progress:
    answered: int = 0
    answer_failures: int = 0
    judged: int = 0
    judge_failures: int = 0
    finished: int = 0
    fatal: list[BaseException] = field(default_factory=list)
    stop: asyncio.Event = field(default_factory=asyncio.Event)

    def abort(self, exc: BaseException) -> None:
        self.fatal.append(exc)
        self.stop.set()


@dataclass(frozen=True)
class _Run:
    """What every case of one attempt shares."""

    pool: asyncpg.Pool
    workspace_id: UUID
    run_id: UUID
    config_id: UUID
    spec: PipelineSpec
    params: RunParams
    cut: Cutoffs
    stages: Stages
    judge: Judge
    progress: _Progress


def _scores(row: Any) -> dict[str, Any]:
    scores = row["scores_json"]
    return dict(json.loads(scores)) if isinstance(scores, str) else dict(scores or {})


def judge_pending(row: Any) -> list[str]:
    """Judged metrics of an answered case whose judge call failed: to be judged again."""
    if row["error"] is not None:
        return []
    return [m for m, info in _scores(row).get("judge", {}).items() if "error" in info]


async def run_eval(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    run_id: UUID,
    *,
    judge: Judge | None = None,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    final_attempt: bool = True,
) -> dict[str, Any]:
    """Score every accepted case the run has not finished yet, then write and
    return the summary. The model keyword arguments let tests inject stand-ins;
    production resolves all of them from the config and the run's judge spec.

    When cases are left failed (or unjudged) and `final_attempt` is false, raises
    RunIncomplete so the job's next attempt tries them again. On the final
    attempt the summary is written either way; the run ends `failed` (RunFailed)
    when more than `max_failed_share` of its cases could not be answered."""
    async with workspace_tx(pool, workspace_id) as conn:
        run = await conn.fetchrow(
            "select config_id, eval_set_id, status, params_json, summary_json, corpus_json"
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
    cut = cutoffs(spec, params.ks)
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
        stored = {
            r["case_id"]: r
            for r in await conn.fetch(
                "select case_id, error, scores_json, answer, refused, retrieved_json"
                " from eval_results where run_id = $1",
                run_id,
            )
        }
        await conn.execute(
            "update eval_runs set status = 'running', started_at = coalesce(started_at, now()),"
            " error = null, total_cases = $2 where id = $1",
            run_id,
            len(cases),
        )
    eval_set_info = dict(eval_set)

    async def fail(exc: RunFailed, fingerprint: dict[str, Any] | None) -> None:
        summary = await summarise_run(
            pool, workspace_id, run_id, spec, params, eval_set_info, fingerprint, partial=True
        )
        await _finish(pool, workspace_id, run_id, "failed", summary, public_error(exc))

    started_with: dict[str, Any] | None = (
        json.loads(run["corpus_json"]) if run["corpus_json"] else None
    )
    try:
        fingerprint = await _check_corpus(pool, workspace_id, config_id, spec, started_with)
    except CorpusChanged as exc:
        await fail(exc, started_with)
        raise
    if started_with is None:
        async with workspace_tx(pool, workspace_id) as conn:
            await conn.execute(
                "update eval_runs set corpus_json = $2::jsonb where id = $1",
                run_id,
                json.dumps(fingerprint),
            )

    # The early-abort rules are about a provider that has never worked for this
    # run. What earlier attempts managed counts: a few cases that keep failing
    # must end in the summary's failure count, not in an abort.
    answered_before = [r for r in stored.values() if r["error"] is None]
    progress = _Progress(
        answered=len(answered_before),
        judged=sum(
            1
            for r in answered_before
            for info in _scores(r).get("judge", {}).values()
            if info.get("judged")
        ),
    )
    ctx = _Run(
        pool, workspace_id, run_id, config_id, spec, params, cut, stages, judge, progress
    )  # fmt: skip
    gate = asyncio.Semaphore(params.concurrency)

    async def one(case: asyncpg.Record) -> None:
        async with gate:
            if progress.stop.is_set():
                return
            try:
                row = stored.get(case["id"])
                if row is None or row["error"] is not None:
                    await _evaluate_case(ctx, case)
                else:
                    await _rejudge_case(ctx, case, row)
                progress.finished += 1
                if progress.finished % CORPUS_CHECK_EVERY == 0:
                    await _check_corpus(pool, workspace_id, config_id, spec, fingerprint)
            except BaseException as exc:
                # Job-level by nature, or unexpected: either way the run cannot
                # vouch for its numbers, so it stops and the attempt fails.
                progress.abort(exc)
                if not isinstance(exc, Exception):
                    raise

    todo = [
        c
        for c in cases
        if c["id"] not in stored
        or stored[c["id"]]["error"] is not None
        or judge_pending(stored[c["id"]])
    ]
    await asyncio.gather(*(one(c) for c in todo))
    try:
        if progress.fatal:
            raise progress.fatal[0]
        # The whole set was answered against one corpus, or the run says so.
        await _check_corpus(pool, workspace_id, config_id, spec, fingerprint)
    except CorpusChanged as exc:
        await fail(exc, fingerprint)
        raise

    summary = await summarise_run(
        pool, workspace_id, run_id, spec, params, eval_set_info, fingerprint, partial=False
    )
    failed = summary["cases"]["failed"]
    unjudged = sum(summary["judge_errors"].values())
    if (failed or unjudged) and not final_attempt:
        raise RunIncomplete(
            f"{failed} of {len(cases)} cases could not be answered and {unjudged} judge"
            " calls failed; they are tried again on the next attempt"
        )
    share = failed / len(cases) if cases else 0.0
    if share > params.max_failed_share:
        error = RunFailed(
            f"{failed} of {len(cases)} cases could not be answered ({share:.0%}), more than the"
            f" {params.max_failed_share:.0%} this run allows. Its summary is kept but is partial:"
            " means cover only the cases that worked. POST /eval-runs/{id}/retry tries the"
            " failed cases again."
        )
        summary["partial"] = True
        await _finish(pool, workspace_id, run_id, "failed", summary, public_error(error))
        raise error
    await _finish(pool, workspace_id, run_id, "succeeded", summary, None)
    return summary


async def _finish(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    run_id: UUID,
    status: str,
    summary: dict[str, Any],
    error: str | None,
) -> None:
    async with workspace_tx(pool, workspace_id) as conn:
        await conn.execute(
            "update eval_runs set status = $2, finished_at = now(), error = $4,"
            " summary_json = $3::jsonb where id = $1 and status <> 'succeeded'",
            run_id,
            status,
            json.dumps(summary),
            error,
        )


def _evidence(case: asyncpg.Record) -> list[Evidence]:
    return [
        Evidence(document_id=UUID(str(e["document_id"])), passage=e["passage"], page=e.get("page"))
        for e in json.loads(case["gold_evidence_json"])
    ]


def _case_info(case: asyncpg.Record) -> dict[str, bool]:
    """What decides which metrics apply to a case, stored with every result so a
    missing value can be told apart from one that never applied."""
    metadata = json.loads(case["metadata_json"])
    return {
        "has_evidence": bool(json.loads(case["gold_evidence_json"])),
        "has_reference": bool(case["reference_answer"]),
        "unanswerable": bool(metadata.get("unanswerable")),
    }


def _as_retrieved(chunks: list[RetrievedChunk]) -> list[Retrieved]:
    return [
        Retrieved(chunk_id=c.chunk_id, document_id=c.document_id, text=c.text, ordinal=c.ordinal)
        for c in chunks
    ]


def _retrieval_metrics(
    run: _Run, evidence: list[Evidence], context: list[RetrievedChunk], pool: list[RetrievedChunk]
) -> dict[str, float]:
    """Scores of the chunks the model was given at every k that fits, and of the
    pre-rerank list as `pool_recall@k` / `pool_hit@k`."""
    if not evidence:
        return {}
    threshold = run.params.match_threshold
    cut = run.cut
    out = dict(
        retrieval_scores(
            evidence,
            _as_retrieved(context),
            ks=tuple(cut.ks),
            threshold=threshold,
            max_k=cut.context_size,
        )
    )
    if cut.pool_ks:
        pooled = retrieval_scores(
            evidence,
            _as_retrieved(pool),
            ks=tuple(cut.pool_ks),
            threshold=threshold,
            max_k=cut.pool_size,
        )
        for name, value in pooled.items():
            if name.startswith(("recall@", "hit@")):
                out[f"pool_{name}"] = value
    return out


def _chunk_list(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "chunk_id": str(c.chunk_id),
            "document_id": str(c.document_id),
            "score": c.score,
            "rerank_score": c.rerank_score,
        }
        for rank, c in enumerate(chunks, start=1)
    ]


async def _evaluate_case(run: _Run, case: asyncpg.Record) -> None:
    case_id: UUID = case["id"]
    info = _case_info(case)
    unanswerable = info["unanswerable"]
    evidence = _evidence(case)
    progress = run.progress
    try:
        result = await answer(
            run.pool,
            run.workspace_id,
            case["question"],
            run.spec,
            config_id=run.config_id,
            llm=run.stages.llm,
            embedder=run.stages.embedder,
            reranker=run.stages.reranker,
            log=False,  # no production query log for an eval question
            usage_kind=ANSWER_USAGE_KIND,
        )
    except _JOB_LEVEL:
        raise
    except Exception as exc:
        error = public_error(exc)
        logger.warning(
            "eval run %s: case %s could not be answered", run.run_id, case_id, exc_info=exc
        )
        # Retrieval may have finished before generation failed; it is still scored.
        partial = retrieval_before_failure(exc)
        candidates, context = partial if partial is not None else ([], [])
        metrics = _retrieval_metrics(run, evidence, context, candidates) if partial else {}
        scores = {"metrics": metrics, "passed": {}, "judge": {}, "case": info,
                  "unanswerable": unanswerable}  # fmt: skip
        await _write(
            run.pool,
            run.workspace_id,
            (run.run_id, case_id, run.workspace_id, [c.chunk_id for c in context], None,
             json.dumps(scores), None, None, json.dumps(_chunk_list(context)), "[]", None, None,
             "{}", 0, 0, _money(0.0), error, json.dumps(_chunk_list(candidates))),
        )  # fmt: skip
        progress.answer_failures += 1
        if progress.answered == 0 and progress.answer_failures >= ABORT_AFTER_FAILURES:
            raise RunAborted(
                f"the first {progress.answer_failures} cases could not be answered;"
                f" last error: {error}"
            ) from exc
        return
    progress.answered += 1

    metrics = _retrieval_metrics(run, evidence, result.retrieved, result.candidates)
    metrics["cited"] = 1.0 if result.has_valid_citation else 0.0
    if unanswerable:
        metrics["refusal_accuracy"] = 1.0 if result.refused else 0.0
    else:
        metrics["wrongly_refused"] = 1.0 if result.refused else 0.0

    passed: dict[str, bool] = {}
    judged: dict[str, dict[str, Any]] = {}
    wanted: list[str] = []
    if not result.refused:
        # A refusal makes no claim, so there is nothing to check against the sources.
        wanted.append("faithfulness")
    if info["has_reference"] and not unanswerable:
        if result.refused:
            metrics["correctness"] = 0.0
            passed["correctness"] = False
            judged["correctness"] = {"reason": "refused an answerable question", "judged": False}
        else:
            wanted.append("correctness")
    judge_cost = await _judge(
        run,
        wanted,
        question=case["question"],
        text=result.text,
        sources=[c.text for c in result.retrieved],
        reference=case["reference_answer"] or "",
        metrics=metrics,
        passed=passed,
        judged=judged,
    )
    await _write(
        run.pool,
        run.workspace_id,
        (
            run.run_id,
            case_id,
            run.workspace_id,
            [c.chunk_id for c in result.retrieved],
            strip_unstorable(result.text),  # model output; a NUL would fail the insert
            json.dumps(
                {
                    "metrics": metrics,
                    "passed": passed,
                    "judge": judged,
                    "case": info,
                    "unanswerable": unanswerable,
                }
            ),  # fmt: skip
            result.latency_ms,
            _money(result.cost_usd),
            json.dumps(_chunk_list(result.retrieved)),
            json.dumps([{"n": c.n, "chunk_id": str(c.chunk_id)} for c in result.citations]),
            result.refused,
            result.has_valid_citation,
            json.dumps(result.stage_latency_ms),
            result.input_tokens,
            result.output_tokens,
            _money(judge_cost),
            None,
            json.dumps(_chunk_list(result.candidates)),
        ),
    )
    _judge_outage(progress, judged, wanted)


async def _rejudge_case(run: _Run, case: asyncpg.Record, row: asyncpg.Record) -> None:
    """Judge a stored answer again where the judge failed before. The answer is
    not produced again, so nothing already paid for is paid twice."""
    scores = _scores(row)
    wanted = judge_pending(row)
    chunk_ids = [UUID(item["chunk_id"]) for item in json.loads(row["retrieved_json"])]
    async with workspace_tx(run.pool, run.workspace_id) as conn:
        texts = {
            r["id"]: r["text"]
            for r in await conn.fetch(
                "select id, text from chunks where id = any($1::uuid[])", chunk_ids
            )
        }
    if len(texts) != len(set(chunk_ids)):
        raise CorpusChanged(
            "corpus changed during the run: chunks an answer was given no longer exist."
            + _CHANGED_HINT
        )
    metrics: dict[str, float] = dict(scores.get("metrics", {}))
    passed: dict[str, bool] = dict(scores.get("passed", {}))
    judged: dict[str, dict[str, Any]] = dict(scores.get("judge", {}))
    judge_cost = await _judge(
        run,
        wanted,
        question=case["question"],
        text=row["answer"] or "",
        sources=[texts[c] for c in chunk_ids],
        reference=case["reference_answer"] or "",
        metrics=metrics,
        passed=passed,
        judged=judged,
    )
    scores |= {"metrics": metrics, "passed": passed, "judge": judged}
    async with workspace_tx(run.pool, run.workspace_id) as conn:
        await conn.execute(
            "update eval_results set scores_json = $3::jsonb,"
            " judge_cost_usd = judge_cost_usd + $4 where run_id = $1 and case_id = $2"
            " and error is null",
            run.run_id,
            case["id"],
            json.dumps(scores),
            _money(judge_cost),
        )
    _judge_outage(run.progress, judged, wanted)


async def _judge(
    run: _Run,
    wanted: list[str],
    *,
    question: str,
    text: str,
    sources: list[str],
    reference: str,
    metrics: dict[str, float],
    passed: dict[str, bool],
    judged: dict[str, dict[str, Any]],
) -> float:
    """Ask the judge for each metric in `wanted` and fold the verdicts into
    `metrics`, `passed` and `judged`. Returns what the judge calls cost; they
    are logged to usage_log here. A metric whose call failed gets an `error`
    entry and no score, and is judged again when the run is resumed."""
    calls: dict[str, Any] = {}
    for metric in wanted:
        if metric == "faithfulness":
            calls[metric] = run.judge.faithfulness(question, text, sources)
        else:
            calls[metric] = run.judge.correctness(question, text, reference)
    verdicts = await asyncio.gather(*calls.values(), return_exceptions=True)
    spent: list[JudgeVerdict] = []
    for metric, verdict in zip(calls, verdicts, strict=True):
        metrics.pop(metric, None)
        passed.pop(metric, None)
        if isinstance(verdict, BaseException):
            if isinstance(verdict, _JOB_LEVEL) or not isinstance(verdict, Exception):
                raise verdict  # a judge the server cannot use, or cancellation
            logger.warning(
                "eval run %s: %s judge call failed", run.run_id, metric, exc_info=verdict
            )
            judged[metric] = {"error": public_error(verdict)}
            continue
        # A verdict that used no tokens came from a rule inside the judge, not from
        # the model: nothing was spent, and it is not the model's opinion.
        called = verdict.input_tokens + verdict.output_tokens > 0 or verdict.cost_usd > 0
        if called:
            spent.append(verdict)
        info: dict[str, Any] = {
            "reason": strip_unstorable(verdict.reason or "")[:MAX_ERROR_CHARS],
            "cost_usd": verdict.cost_usd,
        }
        if verdict.error:
            info["error"] = strip_unstorable(str(verdict.error))[:MAX_ERROR_CHARS]
        else:
            info["judged"] = True
            metrics[metric] = float(verdict.score)
            passed[metric] = bool(verdict.passed)
        judged[metric] = info
    if spent:
        async with workspace_tx(run.pool, run.workspace_id) as conn:
            await conn.executemany(
                "insert into usage_log (workspace_id, kind, model, tokens, cost_usd, config_id)"
                " values ($1, $2, $3, $4, $5, $6)",
                [
                    (
                        run.workspace_id,
                        JUDGE_USAGE_KIND,
                        run.judge.model,
                        v.input_tokens + v.output_tokens,
                        _money(v.cost_usd),
                        run.config_id,
                    )
                    for v in spent
                ],
            )
    return sum(v.cost_usd for v in spent)


def _judge_outage(
    progress: _Progress, judged: dict[str, dict[str, Any]], wanted: list[str]
) -> None:
    """Stop the attempt when the judge has never worked. Called after the case is
    stored, so its answer is kept and only the judging is done again."""
    if not wanted:
        return
    failures = [judged[m]["error"] for m in wanted if "error" in judged.get(m, {})]
    progress.judged += len(wanted) - len(failures)
    progress.judge_failures += len(failures)
    if failures and progress.judged == 0 and progress.judge_failures >= ABORT_AFTER_FAILURES:
        raise RunAborted(
            f"the judge failed on its first {progress.judge_failures} calls;"
            f" last error: {failures[-1]}"
        )


_UPSERT = (
    "insert into eval_results (run_id, case_id, workspace_id, retrieved_chunk_ids, answer,"
    " scores_json, latency_ms, cost_usd, retrieved_json, citations_json, refused,"
    " has_valid_citation, stage_latency_json, input_tokens, output_tokens, judge_cost_usd, error,"
    " candidates_json)"
    " values ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9::jsonb, $10::jsonb, $11, $12, $13::jsonb,"
    " $14, $15, $16, $17, $18::jsonb)"
    # Only a case that failed before is ever written again.
    " on conflict (run_id, case_id) do update set"
    " retrieved_chunk_ids = excluded.retrieved_chunk_ids, answer = excluded.answer,"
    " scores_json = excluded.scores_json, latency_ms = excluded.latency_ms,"
    " cost_usd = excluded.cost_usd, retrieved_json = excluded.retrieved_json,"
    " citations_json = excluded.citations_json, refused = excluded.refused,"
    " has_valid_citation = excluded.has_valid_citation,"
    " stage_latency_json = excluded.stage_latency_json, input_tokens = excluded.input_tokens,"
    " output_tokens = excluded.output_tokens, judge_cost_usd = excluded.judge_cost_usd,"
    " error = excluded.error, candidates_json = excluded.candidates_json, created_at = now()"
    " where eval_results.error is not null"
)


async def _write(pool: asyncpg.Pool, workspace_id: UUID, args: tuple[Any, ...]) -> None:
    try:
        async with workspace_tx(pool, workspace_id) as conn:
            await conn.execute(_UPSERT, *args)
    except asyncpg.ForeignKeyViolationError as exc:
        raise NotFound("eval run or case") from exc  # deleted while the run was going


def _money(value: float) -> Decimal:
    return Decimal(str(round(value, 6)))


# --- summary -------------------------------------------------------------------

_RETRIEVAL = re.compile(r"(recall|hit|ndcg|coverage|pool_recall|pool_hit)@\d+|mrr")


def is_retrieval_metric(name: str) -> bool:
    return _RETRIEVAL.fullmatch(name) is not None


def is_generation_metric(name: str) -> bool:
    return name in JUDGED_METRICS or name in STRICT_METRICS


def _applies(metric: str, info: dict[str, Any] | None) -> bool:
    """Whether a metric can be defined for a case at all. Old rows carry no case
    info; nothing is assumed about them."""
    if info is None:
        return False
    if is_retrieval_metric(metric):
        return bool(info.get("has_evidence"))
    if metric in ("correctness", "correctness_strict"):
        return bool(info.get("has_reference")) and not info.get("unanswerable")
    if metric == "refusal_accuracy":
        return bool(info.get("unanswerable"))
    if metric == "wrongly_refused":
        return not info.get("unanswerable")
    return True


def case_values(row: Any) -> dict[str, float]:
    """Every per-case number of a stored result, by metric name.

    A case whose answer failed has no latency, cost or judged score, so it drops
    out of those means; on its own that would let a config look better by
    failing on its hard cases. So every case also carries:

    - `failure_rate`: 1 when the answer could not be produced, else 0;
    - `faithfulness_strict`: the faithfulness score, 1 for a refusal (it makes
      no claim), and 0 when the answer failed or the judge call failed;
    - `correctness_strict` (cases with a reference answer): the correctness
      score, and 0 when the answer failed or the judge call failed.

    The plain `faithfulness` and `correctness` stay as "quality of the answers
    that were produced and judged"; the strict ones are what to compare runs on.
    Retrieval scores of a failed case are present when retrieval itself had
    finished before the failure."""
    scores = _scores(row)
    info = scores.get("case")
    values = {k: float(v) for k, v in scores.get("metrics", {}).items()}
    failed = row["error"] is not None
    values["failure_rate"] = 1.0 if failed else 0.0
    if failed:
        values["faithfulness_strict"] = 0.0
    else:
        if row["latency_ms"] is not None:
            values["latency_ms"] = float(row["latency_ms"])
        if row["cost_usd"] is not None:
            values["cost_usd"] = float(row["cost_usd"])
        values["faithfulness_strict"] = 1.0 if row["refused"] else values.get("faithfulness", 0.0)
    if _applies("correctness_strict", info):
        values["correctness_strict"] = 0.0 if failed else values.get("correctness", 0.0)
    return values


def missing_reason(row: Any, metric: str) -> str:
    """Why a stored result has no value for a metric."""
    scores = _scores(row)
    if row["error"] is not None:
        return "answer_failed" if _applies(metric, scores.get("case")) else "not_applicable"
    if "error" in scores.get("judge", {}).get(metric, {}):
        return "judge_error"
    return "not_applicable"


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, q in (0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(q / 100 * len(ordered)), 1) - 1]


def summarise(rows: list[Any], *, total: int) -> dict[str, Any]:
    """Aggregate stored results. Every metric is a mean over the cases where it
    is defined, with a 95% bootstrap interval, that number of cases (`n`), and
    how many cases it is missing (`n_missing`) and why: the answer failed, the
    judge call failed, the metric does not apply to the case, or the case has
    not been run yet."""
    values = [case_values(row) for row in rows]
    names = sorted({name for v in values for name in v})
    judge_errors = dict.fromkeys(JUDGED_METRICS, 0)
    answer_cost = judge_cost = 0.0
    failed = refused = uncited = completed = 0
    for row in rows:
        judge_cost += float(row["judge_cost_usd"] or 0)
        if row["error"] is not None:
            failed += 1
            continue
        completed += 1
        refused += bool(row["refused"])
        uncited += row["has_valid_citation"] is False
        answer_cost += float(row["cost_usd"] or 0)
        for metric in judge_pending(row):
            if metric in judge_errors:
                judge_errors[metric] += 1
    not_run = max(total - len(rows), 0)
    metrics: dict[str, dict[str, Any]] = {}
    for name in names:
        present = [v[name] for v in values if name in v]
        missing = dict.fromkeys(MISSING_REASONS, 0)
        missing["not_run"] = not_run
        for row, v in zip(rows, values, strict=True):
            if name not in v:
                missing[missing_reason(row, name)] += 1
        ci = bootstrap_ci(present)
        metrics[name] = {
            "mean": ci.mean,
            "low": ci.low,
            "high": ci.high,
            "n": ci.n,
            "n_missing": sum(missing.values()),
            "missing": missing,
        }
    latencies = [v["latency_ms"] for v in values if "latency_ms" in v]
    return {
        "partial": not_run > 0,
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
    " candidates_json, citations_json, refused, has_valid_citation, stage_latency_json,"
    " input_tokens, output_tokens, error, created_at"
)


async def summarise_run(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    run_id: UUID,
    spec: PipelineSpec,
    params: RunParams,
    eval_set: dict[str, Any],
    fingerprint: dict[str, Any] | None,
    *,
    partial: bool,
) -> dict[str, Any]:
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch(
            f"select {RESULT_COLUMNS} from eval_results where run_id = $1", run_id
        )
        total = await conn.fetchval("select total_cases from eval_runs where id = $1", run_id)
    summary = summarise(list(rows), total=total or len(rows))
    summary["partial"] = bool(summary["partial"] or partial)
    summary |= cutoffs(spec, params.ks).as_json()
    summary["corpus"] = fingerprint
    summary["params"] = params.model_dump(mode="json")
    summary["config"] = {"spec_hash": spec.spec_hash}
    summary["eval_set"] = {"name": eval_set["name"], "version": eval_set["version"]}
    return summary
