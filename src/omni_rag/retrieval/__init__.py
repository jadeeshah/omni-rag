"""Retrieval: find chunk ids (vector store, Postgres full-text, or both fused),
then read the chunks themselves from Postgres, which stays the system of record."""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import asyncpg

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.types import VectorStore

__all__ = ["RRF_K", "RetrievedChunk", "keyword_search", "retrieve", "rrf_fuse"]

logger = logging.getLogger(__name__)

# Reciprocal rank fusion constant: the usual value from the original paper. A
# larger k flattens the difference between neighbouring ranks.
RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    filename: str
    text: str
    # What the retriever ranked by: cosine similarity (vector), the keyword score
    # (terms matched + ts_rank_cd) or the fused RRF score (hybrid). Higher is better; the three
    # scales are not comparable with each other.
    score: float
    ordinal: int
    page_start: int | None
    page_end: int | None
    heading_path: tuple[str, ...]
    # 1-based position in each underlying list, None when the chunk was not in it.
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None  # set by the rerank stage, if any


@dataclass(frozen=True)
class _Hit:
    chunk_id: UUID
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None


# The question is tokenised by Postgres with the same configuration as `chunks.tsv`,
# and its lexemes are joined with OR: an AND of every word of a natural-language
# question matches almost nothing. The user's text only ever travels as the bound
# parameter $1. Each lexeme is re-quoted for the tsquery parser (quotes doubled,
# backslashes escaped), so punctuation inside a lexeme cannot act as an operator.
# A question with no lexemes (stop words, punctuation) gives a NULL query and no rows.
#
# Score = number of distinct question terms the chunk contains, plus ts_rank_cd
# squashed into [0, 1) (normalisation 32) as the tie-break. ts_rank_cd alone cannot
# tell "matches two of the question's terms" from "repeats one term twice" under
# OR, and covering more of the question is the stronger signal.
_KEYWORD_SQL = r"""
with q as (
  select string_agg(term, ' | ')::tsquery as tsq, array_agg(term) as terms
  from (
    select '''' || replace(replace(lexeme, '\', '\\'), '''', '''''') || '''' as term
    from unnest(to_tsvector('english', $1))
  ) lexemes
)
select c.id,
       (select count(*) from unnest(q.terms) t where c.tsv @@ t::tsquery)
         + ts_rank_cd(c.tsv, q.tsq, 32) as score
from chunks c cross join q
where c.chunk_config_hash = $2 and q.tsq is not null and c.tsv @@ q.tsq
order by score desc, c.id
limit $3
"""


async def keyword_search(
    pool: asyncpg.Pool, workspace_id: UUID, spec: PipelineSpec, query_text: str, limit: int
) -> list[tuple[UUID, float]]:
    """(chunk id, keyword score), best first, ties broken by chunk id. Runs under
    row-level security; needs no embedder and no vector store."""
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch(_KEYWORD_SQL, query_text, spec.chunk_config_hash, limit)
    return [(r["id"], float(r["score"])) for r in rows]


def rrf_fuse(
    vector_hits: list[tuple[UUID, float]],
    keyword_hits: list[tuple[UUID, float]],
    alpha: float,
    k: int = RRF_K,
) -> list[tuple[UUID, float, int | None, int | None]]:
    """Weighted reciprocal rank fusion of two best-first lists.

    score = alpha / (k + vector_rank) + (1 - alpha) / (k + keyword_rank), where a
    chunk missing from a list gets nothing from it. Returns (chunk id, score,
    vector rank, keyword rank), best first, ties broken by chunk id. Chunks whose
    score is zero (only in a list with weight 0) are left out.
    """
    v_rank = {chunk_id: i for i, (chunk_id, _) in enumerate(vector_hits, start=1)}
    k_rank = {chunk_id: i for i, (chunk_id, _) in enumerate(keyword_hits, start=1)}
    fused: list[tuple[UUID, float, int | None, int | None]] = []
    for chunk_id in {**v_rank, **k_rank}:
        vr, kr = v_rank.get(chunk_id), k_rank.get(chunk_id)
        score = (alpha / (k + vr) if vr else 0.0) + ((1 - alpha) / (k + kr) if kr else 0.0)
        if score > 0:
            fused.append((chunk_id, score, vr, kr))
    fused.sort(key=lambda item: (-item[1], str(item[0])))
    return fused


async def retrieve(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    spec: PipelineSpec,
    store: VectorStore | None,
    query_vector: list[float] | None = None,
    *,
    query_text: str = "",
) -> list[RetrievedChunk]:
    """Top-k chunks for one config, best first.

    `vector` needs `store` and `query_vector`; `keyword` needs only `query_text`;
    `hybrid` needs all three and runs the two searches concurrently.
    """
    mode, top_k = spec.retriever.mode, spec.retriever.top_k

    async def vector(limit: int) -> list[tuple[UUID, float]]:
        if store is None or query_vector is None:
            raise ValueError(f"retriever mode {mode!r} needs a vector store and a query vector")
        return await store.search(
            workspace_id,
            spec.embedder.registry_key,
            query_vector,
            chunk_config_hash=spec.chunk_config_hash,
            top_k=limit,
        )

    if mode == "vector":
        hits = [
            _Hit(chunk_id, score, vector_rank=i)
            for i, (chunk_id, score) in enumerate(await vector(top_k), start=1)
        ]
    elif mode == "keyword":
        found = await keyword_search(pool, workspace_id, spec, query_text, top_k)
        hits = [
            _Hit(chunk_id, score, keyword_rank=i) for i, (chunk_id, score) in enumerate(found, 1)
        ]
    else:
        pool_size = max(spec.retriever.candidate_pool, top_k)
        # The vector half goes through whichever store the config names; the
        # keyword half is always Postgres, where the chunk text lives.
        vector_hits, keyword_hits = await asyncio.gather(
            vector(pool_size), keyword_search(pool, workspace_id, spec, query_text, pool_size)
        )
        fused = rrf_fuse(vector_hits, keyword_hits, spec.retriever.alpha)
        hits = [_Hit(*item) for item in fused[:top_k]]
    source = "keyword search" if store is None else f"vector store {store.name}"
    return await _hydrate(pool, workspace_id, spec, hits, source=source)


async def _hydrate(
    pool: asyncpg.Pool, workspace_id: UUID, spec: PipelineSpec, hits: list[_Hit], *, source: str
) -> list[RetrievedChunk]:
    """Read the chunks for `hits`, keeping their order."""
    if not hits:
        return []
    # Second line of defence: the read runs under row-level security and repeats
    # the config filter, so an id the store should not have returned (another
    # workspace's, another config's, or a chunk deleted since) resolves to nothing.
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch(
            "select c.id, c.document_id, d.filename, c.text, c.ordinal, c.metadata_json"
            " from chunks c join documents d on d.id = c.document_id"
            " where c.id = any($1::uuid[]) and c.chunk_config_hash = $2",
            [h.chunk_id for h in hits],
            spec.chunk_config_hash,
        )
    by_id = {r["id"]: r for r in rows}
    dropped = [h.chunk_id for h in hits if h.chunk_id not in by_id]
    if dropped:
        logger.warning(
            "%s returned %d chunk id(s) not readable in workspace %s; dropped: %s",
            source,
            len(dropped),
            workspace_id,
            ", ".join(str(d) for d in dropped[:5]),
        )
    return [_to_chunk(by_id[h.chunk_id], h) for h in hits if h.chunk_id in by_id]


def _to_chunk(row: Any, hit: _Hit) -> RetrievedChunk:
    meta = row["metadata_json"]
    if isinstance(meta, str):
        meta = json.loads(meta)
    return RetrievedChunk(
        chunk_id=row["id"],
        document_id=row["document_id"],
        filename=row["filename"],
        text=row["text"],
        score=hit.score,
        ordinal=row["ordinal"],
        page_start=meta.get("page_start"),
        page_end=meta.get("page_end"),
        heading_path=tuple(meta.get("heading_path") or ()),
        vector_rank=hit.vector_rank,
        keyword_rank=hit.keyword_rank,
    )
