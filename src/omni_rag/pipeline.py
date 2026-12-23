"""The query pipeline. `answer()` is the one code path for the playground, eval runs
and production, so what gets measured is what gets served."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field, replace
from decimal import Decimal
from uuid import UUID

import asyncpg

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.embedders._http import ProviderError
from omni_rag.generation.citations import is_refusal, parse_citations
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.generation.prompts import (
    NOT_IN_DOCUMENTS,
    build_user_prompt,
    get_system_prompt,
    new_nonce,
)
from omni_rag.query_transform import transform_query
from omni_rag.rerank.base import Reranker
from omni_rag.retrieval import RetrievedChunk, retrieve
from omni_rag.settings import get_settings
from omni_rag.textcheck import has_visible_text, unstorable_reason
from omni_rag.tracing import Trace, export_to_langfuse
from omni_rag.types import LLM, Embedder, VectorStore
from omni_rag.vectorstores import get_vector_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Citation:
    n: int  # the number the answer cites, 1-based position in the retrieved list
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    refused: bool
    has_valid_citation: bool  # False flags an answer that is neither cited nor a refusal
    retrieved: list[RetrievedChunk]  # the chunks sent to the model, in citation order
    latency_ms: int
    stage_latency_ms: dict[str, float]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    trace_id: str
    query_log_id: UUID | None = None
    # Output of the query transform (rewritten query or HyDE passage); None when
    # the config has no transform or it fell back to the question.
    transformed_query: str | None = None
    trace: dict[str, object] = field(default_factory=dict, repr=False)
    # What retrieval returned before the reranker chose from it. The same list as
    # `retrieved` when the config has no reranker.
    candidates: list[RetrievedChunk] = field(default_factory=list)


def retrieval_before_failure(
    exc: BaseException,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]] | None:
    """(candidates, chunks given to the model) when `answer()` raised after
    retrieval had finished, else None. Lets an eval run still score retrieval
    for a case whose generation failed."""
    found: tuple[list[RetrievedChunk], list[RetrievedChunk]] | None = getattr(
        exc, "_omni_retrieval", None
    )
    return found


class InvalidQuestion(ValueError):
    """The question has nothing to read (empty, or only whitespace, control or
    zero-width characters), or holds a character that cannot be stored (NUL, a
    lone surrogate), so the query could never be logged."""


def clean_question(question: str) -> str:
    """Trimmed question, or InvalidQuestion. Called before anything is spent."""
    reason = unstorable_reason(question)
    if reason is not None:
        raise InvalidQuestion(f"the question contains {reason}")
    cleaned = question.strip()
    if not has_visible_text(cleaned):
        raise InvalidQuestion("the question is empty")
    return cleaned


@dataclass
class _Usage:
    kind: str
    model: str
    tokens: int
    cost_usd: float


async def answer(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    question: str,
    spec: PipelineSpec,
    *,
    config_id: UUID,
    deployment_id: UUID | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    reranker: Reranker | None = None,
    log: bool = True,
    usage_kind: str | None = None,
) -> Answer:
    """`log=False` writes no query log and no usage. An eval run passes
    `log=False, usage_kind="eval_answer"`: still no query log, but every model
    call is recorded in usage_log under that kind, so eval spend is kept and is
    never counted as production query spend."""
    clean_question(question)  # raises before anything is resolved or spent
    # Every stage the config names is resolved before any spend: a missing key or
    # package for the generator, reranker, embedder or vector store fails here.
    generator: LLM = llm if llm is not None else _resolve_llm(spec)
    if spec.reranker is not None and reranker is None:
        reranker = _resolve_reranker(spec)
    store: VectorStore | None = None
    if spec.retriever.mode == "keyword":
        # Keyword retrieval reads Postgres only: no embedder and no vector store at query time.
        embedder = None
    else:
        if embedder is None:
            embedder = _resolve_embedder(spec)
        store = get_vector_store(spec.vector_store, pool=pool)

    usage: list[_Usage] = []
    usage_logged = False
    try:
        result = await _run(
            pool,
            workspace_id,
            question,
            spec,
            embedder,
            generator,
            reranker if spec.reranker is not None else None,
            store,
            usage,
            config_id=config_id,
            deployment_id=deployment_id,
            log=log,
        )
        usage_logged = log  # with log=True, _run wrote usage beside the query log
        return result
    finally:
        # Money spent is recorded whether or not the query got to its end.
        if (log or usage_kind is not None) and usage and not usage_logged:
            try:
                async with workspace_tx(pool, workspace_id) as conn:
                    await _log_usage(conn, workspace_id, config_id, usage, kind=usage_kind)
            except Exception:
                logger.exception("could not record usage for a query")


def _resolve_embedder(spec: PipelineSpec) -> Embedder:
    from omni_rag.registry import resolve_embedder

    try:
        return resolve_embedder(spec)
    except ProviderNotConfigured:
        raise
    except RuntimeError as exc:  # missing key or optional package
        raise ProviderNotConfigured(spec.embedder.provider, str(exc)) from exc


def _resolve_llm(spec: PipelineSpec) -> LLM:
    from omni_rag.registry import resolve_llm

    return resolve_llm(spec)


def _resolve_reranker(spec: PipelineSpec) -> Reranker | None:
    from omni_rag.registry import resolve_reranker

    return resolve_reranker(spec)


async def _log_usage(
    conn: asyncpg.Connection,
    workspace_id: UUID,
    config_id: UUID,
    usage: list[_Usage],
    *,
    kind: str | None = None,
) -> None:
    await conn.executemany(
        "insert into usage_log (workspace_id, kind, model, tokens, cost_usd, config_id)"
        " values ($1, $2, $3, $4, $5, $6)",
        [
            (workspace_id, kind or u.kind, u.model, u.tokens, _money(u.cost_usd), config_id)
            for u in usage
        ],
    )


async def _run(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    question: str,
    spec: PipelineSpec,
    embedder: Embedder | None,
    generator: LLM,
    reranker: Reranker | None,
    store: VectorStore | None,
    usage: list[_Usage],
    *,
    config_id: UUID,
    deployment_id: UUID | None,
    log: bool,
) -> Answer:
    trace = Trace()
    started = time.perf_counter()
    asked = question  # logged exactly as received
    question = question.strip()
    mode = spec.retriever.mode

    # Each DB step is its own short transaction; none stays open across a model call.
    # With no chunks for this config there is nothing to find, so no model is paid
    # for: not the transform, not the query embedding.
    async with workspace_tx(pool, workspace_id) as conn:
        has_chunks = await conn.fetchval(
            "select exists (select 1 from chunks where chunk_config_hash = $1)",
            spec.chunk_config_hash,
        )

    with trace.span("transform", config_hash=spec.spec_hash, mode=spec.query.mode) as span:
        transformed = await transform_query(
            generator, question, spec.query.mode if has_chunks else "none"
        )
        if transformed.result is not None:
            r = transformed.result
            usage.append(
                _Usage(
                    "query_transform", generator.model, r.input_tokens + r.output_tokens, r.cost_usd
                )
            )
            span.set(
                model=generator.model,
                input_tokens=r.input_tokens,
                output_tokens=r.output_tokens,
                cost_usd=r.cost_usd,
            )
        span.set(
            query_chars=len(question),
            transformed=transformed.output is not None,
            output=transformed.output,
            fallback=transformed.fallback_reason,
        )

    chunks: list[RetrievedChunk] = []
    with trace.span(
        "retrieve",
        config_hash=spec.spec_hash,
        mode=mode,
        top_k=spec.retriever.top_k,
        embed_model=embedder.model if embedder else None,
        vector_store=store.name if store else None,
        indexed=bool(has_chunks),
    ) as span:
        if has_chunks:
            vector: list[float] | None = None
            if embedder is not None:
                embedded = await embedder.embed([transformed.embed_text])
                usage.append(
                    _Usage("embed_query", embedder.model, embedded.tokens, embedded.cost_usd)
                )
                vector = embedded.vectors[0]
                span.set(tokens=embedded.tokens, cost_usd=embedded.cost_usd)
            chunks = await retrieve(
                pool, workspace_id, spec, store, vector, query_text=transformed.keyword_text
            )
        span.set(
            chunk_ids=[str(c.chunk_id) for c in chunks],
            scores=[round(c.score, 6) for c in chunks],
            vector_ranks=[c.vector_rank for c in chunks],
            keyword_ranks=[c.keyword_rank for c in chunks],
        )

    candidates = list(chunks)  # what the reranker, if any, chooses from
    if reranker is None or spec.reranker is None or not chunks:
        with trace.span("rerank", skipped=True):
            pass
    else:
        with trace.span(
            "rerank",
            config_hash=spec.spec_hash,
            provider=spec.reranker.provider,
            model=reranker.model,
            candidates=len(chunks),
            top_n=spec.reranker.top_n,
        ) as span:
            # Scored against the user's own question, not the transformed query.
            ranked = await reranker.rerank(question, [c.text for c in chunks])
            usage.append(_Usage("rerank", reranker.model, ranked.units, ranked.cost_usd))
            if len(ranked.scores) != len(chunks):
                raise ProviderError(
                    f"reranker returned {len(ranked.scores)} scores for {len(chunks)} chunks"
                )
            # Best first; ties keep retrieval order. From here on this is the order
            # the model sees, so it is also the order citations number.
            order = sorted(range(len(chunks)), key=lambda i: (-ranked.scores[i], i))
            chunks = [
                replace(chunks[i], rerank_score=ranked.scores[i])
                for i in order[: spec.reranker.top_n]
            ]
            span.set(
                kept=len(chunks),
                chunk_ids=[str(c.chunk_id) for c in chunks],
                scores=[round(c.rerank_score or 0.0, 6) for c in chunks],
                units=ranked.units,
                cost_usd=ranked.cost_usd,
            )

    input_tokens = output_tokens = 0
    with trace.span("generate", config_hash=spec.spec_hash, model=spec.generator.model) as span:
        if not chunks:
            text = NOT_IN_DOCUMENTS  # nothing to ground an answer on: no model call
            span.set(skipped=True, reason="no chunks retrieved")
        else:
            nonce = new_nonce()  # delimits sources so document text cannot forge one
            # The model answers the original question, whatever the transform produced.
            try:
                result = await generator.complete(
                    get_system_prompt(spec.generator.prompt_id, nonce),
                    build_user_prompt(question, chunks, nonce),
                    max_tokens=spec.generator.max_tokens,
                    temperature=spec.generator.temperature,
                )
            except Exception as exc:
                # Retrieval is done and is still worth scoring: see retrieval_before_failure.
                exc._omni_retrieval = (candidates, chunks)  # type: ignore[attr-defined]
                raise
            text = result.text
            input_tokens, output_tokens = result.input_tokens, result.output_tokens
            usage.append(
                _Usage("generate", generator.model, input_tokens + output_tokens, result.cost_usd)
            )
            span.set(
                model=generator.model,
                prompt_id=spec.generator.prompt_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=result.cost_usd,
            )
        cited = parse_citations(text, len(chunks))
        refused = is_refusal(text) and not cited
        span.set(cited=cited, refused=refused, has_valid_citation=refused or bool(cited))

    citations = [
        Citation(
            n=n,
            chunk_id=chunks[n - 1].chunk_id,
            document_id=chunks[n - 1].document_id,
            filename=chunks[n - 1].filename,
            page_start=chunks[n - 1].page_start,
            page_end=chunks[n - 1].page_end,
        )
        for n in cited
    ]
    latency_ms = int((time.perf_counter() - started) * 1000)
    cost_usd = sum(u.cost_usd for u in usage)
    trace_json = trace.to_json()

    query_log_id: UUID | None = None
    if log:
        async with workspace_tx(pool, workspace_id) as conn:
            query_log_id = await conn.fetchval(
                "insert into query_logs (workspace_id, deployment_id, config_id, question, answer,"
                " chunk_ids, latency_ms, cost_usd, trace_id, trace_json)"
                " values ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb) returning id",
                workspace_id,
                deployment_id,
                config_id,
                asked,
                text,
                [c.chunk_id for c in chunks],
                latency_ms,
                _money(cost_usd),
                trace.trace_id,
                json.dumps(trace_json),
            )
            await _log_usage(conn, workspace_id, config_id, usage)
        settings = get_settings()
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            await asyncio.to_thread(export_to_langfuse, trace, settings, input=asked, output=text)

    return Answer(
        text=text,
        citations=citations,
        refused=refused,
        has_valid_citation=refused or bool(citations),
        retrieved=chunks,
        latency_ms=latency_ms,
        stage_latency_ms=trace.stage_latencies(),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        trace_id=trace.trace_id,
        query_log_id=query_log_id,
        transformed_query=transformed.output,
        trace=trace_json,
        candidates=candidates,
    )


def _money(value: float) -> Decimal:
    return Decimal(str(round(value, 6)))
