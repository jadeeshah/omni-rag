"""The query pipeline. `answer()` is the one code path for the playground, eval runs
and production, so what gets measured is what gets served."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from decimal import Decimal
from uuid import UUID

import asyncpg

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.generation.citations import is_refusal, parse_citations
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.generation.prompts import (
    NOT_IN_DOCUMENTS,
    build_user_prompt,
    get_system_prompt,
    new_nonce,
)
from omni_rag.retrieval import RetrievedChunk, retrieve
from omni_rag.settings import get_settings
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
    retrieved: list[RetrievedChunk]
    latency_ms: int
    stage_latency_ms: dict[str, float]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    trace_id: str
    query_log_id: UUID | None = None
    trace: dict[str, object] = field(default_factory=dict, repr=False)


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
    log: bool = True,
) -> Answer:
    # Not built yet: fail before spending anything, indexed or not.
    if spec.retriever.mode != "vector":
        raise NotImplementedError(
            f"retriever mode {spec.retriever.mode!r} arrives in week 3; use 'vector'"
        )
    if spec.query.rewrite:
        raise NotImplementedError("query rewrite arrives in week 3; set query.rewrite to false")
    if spec.reranker is not None:
        raise NotImplementedError("reranking arrives in week 3; remove the reranker from the spec")

    if embedder is None:
        embedder = _resolve_embedder(spec)
    # Resolved before any spend: a generator with no key fails here, not after the embed.
    generator: LLM = llm if llm is not None else _resolve_llm(spec)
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
            store,
            usage,
            config_id=config_id,
            deployment_id=deployment_id,
            log=log,
        )
        usage_logged = True
        return result
    finally:
        # Money spent before a failure is still recorded.
        if log and usage and not usage_logged:
            try:
                async with workspace_tx(pool, workspace_id) as conn:
                    await _log_usage(conn, workspace_id, config_id, usage)
            except Exception:
                logger.exception("could not record usage after a failed query")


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


async def _log_usage(
    conn: asyncpg.Connection, workspace_id: UUID, config_id: UUID, usage: list[_Usage]
) -> None:
    await conn.executemany(
        "insert into usage_log (workspace_id, kind, model, tokens, cost_usd, config_id)"
        " values ($1, $2, $3, $4, $5, $6)",
        [(workspace_id, u.kind, u.model, u.tokens, _money(u.cost_usd), config_id) for u in usage],
    )


async def _run(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    question: str,
    spec: PipelineSpec,
    embedder: Embedder,
    generator: LLM,
    store: VectorStore,
    usage: list[_Usage],
    *,
    config_id: UUID,
    deployment_id: UUID | None,
    log: bool,
) -> Answer:
    trace = Trace()
    started = time.perf_counter()

    with trace.span("transform", config_hash=spec.spec_hash, rewrite=False) as span:
        query = question.strip()
        span.set(query_chars=len(query))

    chunks: list[RetrievedChunk] = []
    with trace.span(
        "retrieve",
        config_hash=spec.spec_hash,
        mode=spec.retriever.mode,
        top_k=spec.retriever.top_k,
        embed_model=embedder.model,
        vector_store=store.name,
    ) as span:
        # Each DB step is its own short transaction; none stays open across a model call.
        # With no chunks for this config there is nothing to find in any store, so
        # the query embedding is not paid for.
        async with workspace_tx(pool, workspace_id) as conn:
            has_chunks = await conn.fetchval(
                "select exists (select 1 from chunks where chunk_config_hash = $1)",
                spec.chunk_config_hash,
            )
        if not has_chunks:
            span.set(indexed=False)
        else:
            embedded = await embedder.embed([query])
            usage.append(_Usage("embed_query", embedder.model, embedded.tokens, embedded.cost_usd))
            chunks = await retrieve(pool, workspace_id, spec, store, embedded.vectors[0])
            span.set(indexed=True, tokens=embedded.tokens, cost_usd=embedded.cost_usd)
        span.set(
            chunk_ids=[str(c.chunk_id) for c in chunks],
            scores=[round(c.score, 4) for c in chunks],
        )

    with trace.span("rerank", skipped=True):
        pass

    input_tokens = output_tokens = 0
    with trace.span("generate", config_hash=spec.spec_hash, model=spec.generator.model) as span:
        if not chunks:
            text = NOT_IN_DOCUMENTS  # nothing to ground an answer on: no model call
            span.set(skipped=True, reason="no chunks retrieved")
        else:
            nonce = new_nonce()  # delimits sources so document text cannot forge one
            result = await generator.complete(
                get_system_prompt(spec.generator.prompt_id, nonce),
                build_user_prompt(query, chunks, nonce),
                max_tokens=spec.generator.max_tokens,
                temperature=spec.generator.temperature,
            )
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
                question,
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
            await asyncio.to_thread(
                export_to_langfuse, trace, settings, input=question, output=text
            )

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
        trace=trace_json,
    )


def _money(value: float) -> Decimal:
    return Decimal(str(round(value, 6)))
