import json
import secrets
from uuid import UUID

import asyncpg
import pytest

from omni_rag.config_spec import ChunkerSpec, EmbedderSpec, GeneratorSpec, PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.embedders import FakeEmbedder
from omni_rag.retrieval import retrieve
from omni_rag.types import VectorItem
from omni_rag.vectorstores import get_vector_store

FAKE_MODEL = "fake-64"


def make_spec(**overrides) -> PipelineSpec:
    stages = {
        "embedder": EmbedderSpec(provider="fake", model=FAKE_MODEL),
        "generator": GeneratorSpec(provider="fake", model="fake-llm"),
    }
    return PipelineSpec(**{**stages, **overrides})


async def seed_chunks(
    pool: asyncpg.Pool,
    workspace_id: UUID,
    spec: PipelineSpec,
    texts: list[str],
    *,
    filename: str = "doc.txt",
    pages: list[int | None] | None = None,
    embed: bool = True,
) -> list[UUID]:
    """Insert one document with the given chunk texts (and their vectors) for `spec`."""
    embedder = FakeEmbedder(spec.embedder.model)
    vectors = (await embedder.embed(texts)).vectors
    ids: list[UUID] = []
    async with workspace_tx(pool, workspace_id) as conn:
        doc_id = await conn.fetchval(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, $2, 'local://x', 'text/plain', $3, 1) returning id",
            workspace_id,
            filename,
            secrets.token_hex(8),
        )
        parsed_id = await conn.fetchval(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text)"
            " values ($1, $2, $3, $4) returning id",
            workspace_id,
            doc_id,
            spec.parser_config_hash,
            "\n".join(texts),
        )
        for i, text in enumerate(texts):
            page = pages[i] if pages else None
            meta = {"page_start": page, "page_end": page, "heading_path": ["Intro"]}
            chunk_id = await conn.fetchval(
                "insert into chunks (workspace_id, document_id, parsed_doc_id, chunk_config_hash,"
                " ordinal, text, metadata_json, token_count)"
                " values ($1, $2, $3, $4, $5, $6, $7::jsonb, $8) returning id",
                workspace_id,
                doc_id,
                parsed_id,
                spec.chunk_config_hash,
                i,
                text,
                json.dumps(meta),
                len(text.split()),
            )
            ids.append(chunk_id)
    if embed:
        store = get_vector_store(spec.vector_store, pool=pool)
        key = spec.embedder.registry_key
        await store.ensure_collection(workspace_id, key, embedder.dimension)
        await store.upsert(
            workspace_id,
            key,
            [
                VectorItem(c, v, doc_id, spec.chunk_config_hash)
                for c, v in zip(ids, vectors, strict=True)
            ],
        )
    return ids


async def _search(pool, workspace_id, spec, query: str):
    vector = (await FakeEmbedder(spec.embedder.model).embed([query])).vectors[0]
    store = get_vector_store(spec.vector_store, pool=pool)
    return await retrieve(pool, workspace_id, spec, store, vector)


TEXTS = [
    "The warranty covers battery replacement for two years.",
    "Quarterly revenue grew twelve percent on cloud sales.",
    "Battery replacement requires an authorised service centre.",
    "The office is closed on public holidays.",
]


async def test_ranks_by_similarity_and_returns_metadata(pool, workspace):
    spec = make_spec()
    ids = await seed_chunks(
        pool, workspace.id, spec, TEXTS, filename="manual.pdf", pages=[1, 2, 3, 4]
    )
    hits = await _search(pool, workspace.id, spec, "battery replacement warranty")

    assert hits[0].chunk_id == ids[0]
    assert hits[1].chunk_id == ids[2]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert 0 < hits[0].score <= 1.0 + 1e-6
    top = hits[0]
    assert (top.filename, top.ordinal, top.page_start, top.page_end) == ("manual.pdf", 0, 1, 1)
    assert top.heading_path == ("Intro",) and top.text == TEXTS[0]


async def test_top_k_limits_results(pool, workspace):
    from omni_rag.config_spec import RetrieverSpec

    spec = make_spec(retriever=RetrieverSpec(top_k=2))
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    assert len(await _search(pool, workspace.id, spec, "battery")) == 2


async def test_filters_by_chunk_config_hash(pool, workspace):
    spec_a = make_spec()
    spec_b = make_spec(chunker=ChunkerSpec(name="fixed", size=256, overlap=0))
    assert spec_a.chunk_config_hash != spec_b.chunk_config_hash
    ids_a = await seed_chunks(pool, workspace.id, spec_a, ["battery warranty terms"])
    ids_b = await seed_chunks(pool, workspace.id, spec_b, ["battery warranty terms, other chunker"])

    assert [h.chunk_id for h in await _search(pool, workspace.id, spec_a, "battery")] == ids_a
    assert [h.chunk_id for h in await _search(pool, workspace.id, spec_b, "battery")] == ids_b


async def test_filter_still_fills_top_k_when_other_configs_dominate(pool, workspace):
    """Many nearer vectors from another config must not starve this config's results."""
    spec_a = make_spec()
    spec_b = make_spec(chunker=ChunkerSpec(name="fixed", size=128, overlap=0))
    await seed_chunks(pool, workspace.id, spec_b, ["battery warranty"] * 60)
    ids_a = await seed_chunks(
        pool, workspace.id, spec_a, [f"battery warranty note {i} extra words" for i in range(5)]
    )
    hits = await _search(pool, workspace.id, spec_a, "battery warranty")
    assert sorted(h.chunk_id for h in hits) == sorted(ids_a)


async def test_workspaces_are_isolated(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    spec = make_spec()
    ids_a = await seed_chunks(pool, a.id, spec, ["battery warranty for workspace a"])
    await seed_chunks(pool, b.id, spec, ["battery warranty for workspace b"])
    hits = await _search(pool, a.id, spec, "battery warranty")
    assert [h.chunk_id for h in hits] == ids_a


async def test_never_indexed_model_returns_nothing(pool, workspace):
    from omni_rag.config_spec import EmbedderSpec

    spec = make_spec(embedder=EmbedderSpec(provider="fake", model="fake-neverindexed"))
    assert await _search(pool, workspace.id, spec, "battery") == []


KEYWORD_TEXTS = [
    "The warranty covers battery replacement for two years.",
    "Battery replacement requires an authorised service centre. Battery packs are recycled.",
    "Quarterly revenue grew twelve percent on cloud sales.",
    "Error code ZX-4471 means the coolant pump has failed.",
]


def _keyword_spec(**retriever) -> PipelineSpec:
    from omni_rag.config_spec import RetrieverSpec

    return make_spec(retriever=RetrieverSpec(mode="keyword", **retriever))


async def _keyword(pool, workspace_id, spec, question: str):
    # No store and no vector: keyword retrieval must not need either.
    return await retrieve(pool, workspace_id, spec, None, query_text=question)


async def test_keyword_ranks_by_term_matches_and_uses_or_semantics(pool, workspace):
    spec = _keyword_spec()
    ids = await seed_chunks(pool, workspace.id, spec, KEYWORD_TEXTS, embed=False)

    # A natural-language question: no chunk contains every word, so an AND would find nothing.
    hits = await _keyword(pool, workspace.id, spec, "How long does the battery warranty last?")
    assert [h.chunk_id for h in hits] == [ids[0], ids[1]]  # two matching terms beat one
    assert [h.keyword_rank for h in hits] == [1, 2]
    assert all(h.vector_rank is None for h in hits)
    assert hits[0].score > hits[1].score > 0

    # Stemming: "batteries" finds "battery"; more occurrences rank higher.
    hits = await _keyword(pool, workspace.id, spec, "batteries")
    assert [h.chunk_id for h in hits] == [ids[1], ids[0]]

    # An exact identifier.
    hits = await _keyword(pool, workspace.id, spec, "what is ZX-4471?")
    assert [h.chunk_id for h in hits] == [ids[3]]


async def test_keyword_top_k_and_deterministic_tie_break(pool, workspace):
    spec = _keyword_spec(top_k=3)
    ids = await seed_chunks(pool, workspace.id, spec, ["coolant pump"] * 6, embed=False)
    first = await _keyword(pool, workspace.id, spec, "coolant")
    assert len(first) == 3 and set(h.chunk_id for h in first) <= set(ids)
    assert [h.chunk_id for h in first] == [
        h.chunk_id for h in await _keyword(pool, workspace.id, spec, "coolant")
    ]
    # Equal scores: ordered by chunk id.
    assert [h.chunk_id for h in first] == sorted(h.chunk_id for h in first)


@pytest.mark.parametrize(
    "question",
    [
        "the of and is a",  # stop words only
        "?!... --- ;;; ()",  # punctuation only
        "",
        "   ",
        "' | & ! ( ) : * <-> \\ \"",  # tsquery operators
        "'; drop table chunks; --",
        "battery' | 'revenue",
        "a:*b & !c | (d",
        "\\'\\' OR 1=1",
        "x" * 4000,
    ],
)
async def test_hostile_and_empty_questions_search_as_plain_words(pool, workspace, question):
    spec = _keyword_spec()
    await seed_chunks(pool, workspace.id, spec, KEYWORD_TEXTS, embed=False)
    hits = await _keyword(pool, workspace.id, spec, question)  # must not raise
    if not any(ch.isalnum() for ch in question) or question.startswith("the of"):
        assert hits == []
    # Quotes, operators and SQL are only ever text: the result is exactly what
    # the question's bare words find (nothing at all for 4000 x's).
    words_only = "".join(ch if ch.isalnum() else " " for ch in question)
    plain = await _keyword(pool, workspace.id, spec, words_only)
    assert [(h.chunk_id, h.score) for h in hits] == [(h.chunk_id, h.score) for h in plain]
    assert bool(hits) == ("battery" in question or "revenue" in question)
    assert len(question) < 4000 or hits == []
    async with workspace_tx(pool, workspace.id) as conn:  # and nothing was dropped
        assert await conn.fetchval("select count(*) from chunks") == len(KEYWORD_TEXTS)


async def test_operator_characters_in_a_question_are_text_not_operators(pool, workspace):
    spec = _keyword_spec()
    ids = await seed_chunks(pool, workspace.id, spec, KEYWORD_TEXTS, embed=False)
    # "!battery" must not negate, "&" must not require both: it is still an OR of words.
    hits = await _keyword(pool, workspace.id, spec, "!battery & revenue")
    assert {h.chunk_id for h in hits} == {ids[0], ids[1], ids[2]}


async def test_keyword_is_isolated_by_workspace_and_config(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    spec = _keyword_spec()
    other = make_spec(
        chunker=ChunkerSpec(name="fixed", size=256, overlap=0), retriever=spec.retriever
    )
    mine = await seed_chunks(pool, a.id, spec, ["battery warranty in workspace a"], embed=False)
    await seed_chunks(pool, b.id, spec, ["battery warranty in workspace b"], embed=False)
    other_ids = await seed_chunks(
        pool, a.id, other, ["battery warranty, other chunker"], embed=False
    )

    assert [h.chunk_id for h in await _keyword(pool, a.id, spec, "battery")] == mine
    assert [h.chunk_id for h in await _keyword(pool, a.id, other, "battery")] == other_ids


async def test_vector_and_hybrid_need_a_store_and_a_vector(pool, workspace):
    from omni_rag.config_spec import RetrieverSpec

    for mode in ("vector", "hybrid"):
        spec = make_spec(retriever=RetrieverSpec(mode=mode))
        with pytest.raises(ValueError, match="needs a vector store"):
            await retrieve(pool, workspace.id, spec, None, query_text="battery")


class _LeakyStore:
    """A store that wrongly returns ids from another workspace and another config."""

    name = "leaky"

    def __init__(self, hits):
        self.hits = hits

    async def search(self, workspace_id, model_key, query_vector, *, chunk_config_hash, top_k):
        return self.hits


async def test_ids_the_workspace_cannot_read_are_dropped_and_logged(pool, make_workspace, caplog):
    a, b = await make_workspace(), await make_workspace()
    spec = make_spec()
    other_config = make_spec(chunker=ChunkerSpec(name="fixed", size=256, overlap=0))
    mine = await seed_chunks(pool, a.id, spec, ["battery warranty for workspace a"])
    foreign = await seed_chunks(pool, b.id, spec, ["secret of workspace b"])
    wrong_config = await seed_chunks(pool, a.id, other_config, ["same workspace, other config"])

    store = _LeakyStore([(foreign[0], 0.99), (mine[0], 0.9), (wrong_config[0], 0.8)])
    with caplog.at_level("WARNING", logger="omni_rag.retrieval"):
        hits = await retrieve(pool, a.id, spec, store, [0.0] * 64)

    assert [(h.chunk_id, h.score) for h in hits] == [(mine[0], 0.9)]
    assert "2 chunk id(s) not readable" in caplog.text


async def test_store_order_is_preserved(pool, workspace):
    spec = make_spec()
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS)
    order = [ids[3], ids[0], ids[2]]
    store = _LeakyStore([(c, 1.0 - i / 10) for i, c in enumerate(order)])
    hits = await retrieve(pool, workspace.id, spec, store, [0.0] * 64)
    assert [h.chunk_id for h in hits] == order
