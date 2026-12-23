import json
from uuid import UUID

import pytest
from test_retrieval import make_spec, seed_chunks

from omni_rag.config_spec import (
    EmbedderSpec,
    QuerySpec,
    RerankerSpec,
    RetrieverSpec,
    VectorStoreSpec,
)
from omni_rag.db import workspace_tx
from omni_rag.embedders import FakeEmbedder
from omni_rag.embedders._http import ProviderError
from omni_rag.generation import NOT_IN_DOCUMENTS, FakeLLM, ProviderNotConfigured
from omni_rag.pipeline import answer, retrieval_before_failure
from omni_rag.rerank import RerankResult
from omni_rag.types import LLMResult

STAGES = ["transform", "retrieve", "rerank", "generate"]
TEXTS = [
    "The warranty covers battery replacement for two years. Keep the receipt.",
    "Quarterly revenue grew twelve percent on cloud sales.",
    "The office is closed on public holidays.",
]


async def _config(pool, workspace_id, spec) -> UUID:
    async with workspace_tx(pool, workspace_id) as conn:
        return await conn.fetchval(
            "insert into pipeline_configs (workspace_id, name, spec_json, spec_hash)"
            " values ($1, 'test', $2::jsonb, $3) returning id",
            workspace_id,
            json.dumps(spec.canonical()),
            spec.spec_hash,
        )


async def _counts(pool, workspace_id) -> tuple[int, int]:
    async with workspace_tx(pool, workspace_id) as conn:
        return (
            await conn.fetchval("select count(*) from query_logs"),
            await conn.fetchval("select count(*) from usage_log"),
        )


class ScriptedLLM:
    model = "scripted"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[str] = []

    async def complete(self, system, user, *, max_tokens, temperature) -> LLMResult:
        self.calls.append(user)
        return LLMResult(text=self.text, input_tokens=40, output_tokens=10, cost_usd=0.002)


async def test_answer_end_to_end_with_citation_logging_and_spans(pool, workspace):
    spec = make_spec()
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS, filename="manual.pdf", pages=[7, 8, 9])
    config_id = await _config(pool, workspace.id, spec)

    ans = await answer(
        pool, workspace.id, "  How long is the battery warranty?  ", spec, config_id=config_id
    )

    assert ans.text == "The warranty covers battery replacement for two years. [1]"
    assert not ans.refused and ans.has_valid_citation
    (cite,) = ans.citations
    assert (cite.n, cite.chunk_id, cite.filename) == (1, ids[0], "manual.pdf")
    assert (cite.page_start, cite.page_end) == (7, 7)
    assert ans.retrieved[0].chunk_id == ids[0]
    assert [s["name"] for s in ans.trace["spans"]] == STAGES
    assert set(ans.stage_latency_ms) == set(STAGES)
    assert ans.latency_ms >= 0 and ans.input_tokens > 0 and ans.output_tokens > 0

    retrieve_span = ans.trace["spans"][1]["attributes"]
    assert retrieve_span["config_hash"] == spec.spec_hash
    assert retrieve_span["chunk_ids"][0] == str(ids[0])
    assert len(retrieve_span["scores"]) == len(retrieve_span["chunk_ids"])
    generate_span = ans.trace["spans"][3]["attributes"]
    assert generate_span["model"] == "fake-llm" and generate_span["cited"] == [1]

    async with workspace_tx(pool, workspace.id) as conn:
        log = await conn.fetchrow("select * from query_logs where id = $1", ans.query_log_id)
        usage = await conn.fetch("select kind, model, config_id from usage_log order by kind")
    assert log["question"] == "  How long is the battery warranty?  "
    assert log["answer"] == ans.text and log["trace_id"] == ans.trace_id
    assert log["config_id"] == config_id and log["deployment_id"] is None
    assert log["chunk_ids"] == [c.chunk_id for c in ans.retrieved]
    assert [s["name"] for s in json.loads(log["trace_json"])["spans"]] == STAGES
    assert [(u["kind"], u["model"]) for u in usage] == [
        ("embed_query", "fake-64"),
        ("generate", "fake-llm"),
    ]
    assert all(u["config_id"] == config_id for u in usage)


async def test_citations_map_to_the_cited_chunks_and_cost_is_summed(pool, workspace):
    spec = make_spec()
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    llm = ScriptedLLM("Closed on holidays [3]. Revenue grew [2][2]. Bogus [9].")

    ans = await answer(pool, workspace.id, "battery warranty", spec, config_id=config_id, llm=llm)

    assert [c.n for c in ans.citations] == [3, 2]
    assert [c.chunk_id for c in ans.citations] == [
        ans.retrieved[2].chunk_id,
        ans.retrieved[1].chunk_id,
    ]
    assert ans.cost_usd == pytest.approx(0.002)
    assert (ans.input_tokens, ans.output_tokens) == (40, 10)
    assert ' n="1" file="doc.txt"' in llm.calls[0] and "\nbattery warranty\n" in llm.calls[0]
    async with workspace_tx(pool, workspace.id) as conn:
        assert float(await conn.fetchval("select cost_usd from query_logs")) == pytest.approx(0.002)


async def test_uncited_answer_is_flagged_and_model_refusal_is_detected(pool, workspace):
    spec = make_spec()
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)

    uncited = await answer(
        pool, workspace.id, "battery", spec, config_id=config_id, llm=ScriptedLLM("Two years.")
    )
    assert not uncited.has_valid_citation and not uncited.refused and uncited.citations == []

    refusal = await answer(
        pool, workspace.id, "battery", spec, config_id=config_id, llm=ScriptedLLM(NOT_IN_DOCUMENTS)
    )
    assert refusal.refused and refusal.has_valid_citation and refusal.citations == []

    # The refusal sentence followed by uncited content must not pass as a refusal.
    hedged = await answer(
        pool,
        workspace.id,
        "battery",
        spec,
        config_id=config_id,
        llm=ScriptedLLM(NOT_IN_DOCUMENTS + " However, from general knowledge it is five years."),
    )
    assert hedged.refused is False and hedged.has_valid_citation is False


async def test_refuses_without_model_calls_when_nothing_was_ever_indexed(pool, workspace):
    spec = make_spec(embedder=EmbedderSpec(provider="fake", model="fake-neverindexed"))
    config_id = await _config(pool, workspace.id, spec)
    llm = ScriptedLLM("should not be called")

    ans = await answer(pool, workspace.id, "anything?", spec, config_id=config_id, llm=llm)

    assert ans.text == NOT_IN_DOCUMENTS and ans.refused and ans.has_valid_citation
    assert ans.retrieved == [] and ans.citations == [] and llm.calls == []
    assert ans.cost_usd == 0 and [s["name"] for s in ans.trace["spans"]] == STAGES
    assert ans.trace["spans"][1]["attributes"]["indexed"] is False
    assert await _counts(pool, workspace.id) == (1, 0)


async def test_refuses_when_retrieval_is_empty_for_this_workspace(pool, make_workspace):
    other, mine = await make_workspace(), await make_workspace()
    spec = make_spec()
    await seed_chunks(pool, other.id, spec, TEXTS)  # the model's table exists, but not my rows
    config_id = await _config(pool, mine.id, spec)
    llm = ScriptedLLM("should not be called")

    # Another workspace's chunks do not count as "indexed" for me: nothing is spent.
    ans = await answer(pool, mine.id, "battery warranty", spec, config_id=config_id, llm=llm)
    assert ans.refused and ans.retrieved == [] and ans.cost_usd == 0
    async with workspace_tx(pool, mine.id) as conn:
        assert await conn.fetchval("select count(*) from usage_log") == 0

    # My chunks exist but none has a vector yet: the query is embedded, nothing is found.
    await seed_chunks(pool, mine.id, spec, TEXTS, embed=False)
    ans = await answer(pool, mine.id, "battery warranty", spec, config_id=config_id, llm=llm)

    assert ans.refused and ans.retrieved == [] and llm.calls == []
    assert ans.trace["spans"][3]["attributes"]["skipped"] is True
    async with workspace_tx(pool, mine.id) as conn:
        kinds = [r["kind"] for r in await conn.fetch("select kind from usage_log")]
    assert kinds == ["embed_query"]


async def test_log_false_writes_nothing(pool, workspace):
    spec = make_spec()
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)

    ans = await answer(
        pool,
        workspace.id,
        "battery warranty",
        spec,
        config_id=config_id,
        embedder=FakeEmbedder("fake-64"),
        llm=FakeLLM(),
        log=False,
    )

    assert ans.citations and ans.query_log_id is None
    assert await _counts(pool, workspace.id) == (0, 0)


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__("fake-64")
        self.calls = 0
        self.texts: list[str] = []

    async def embed(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        return await super().embed(texts)


def _span(ans, name: str) -> dict:
    return next(s for s in ans.trace["spans"] if s["name"] == name)["attributes"]


async def _usage_kinds(pool, workspace_id) -> list[str]:
    async with workspace_tx(pool, workspace_id) as conn:
        rows = await conn.fetch("select kind from usage_log order by created_at, kind")
    return sorted(r["kind"] for r in rows)


async def test_keyword_mode_answers_without_any_embedding_call(pool, workspace, monkeypatch):
    from omni_rag.settings import get_settings

    # Not even a vector store is needed: Qdrant is named but unreachable.
    monkeypatch.setattr(get_settings(), "qdrant_url", None)
    monkeypatch.setattr(get_settings(), "qdrant_location", None)
    spec = make_spec(
        retriever=RetrieverSpec(mode="keyword", top_k=2),
        vector_store=VectorStoreSpec(name="qdrant"),
    )
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS, embed=False)
    config_id = await _config(pool, workspace.id, spec)
    embedder = CountingEmbedder()

    ans = await answer(
        pool,
        workspace.id,
        "How long is the battery warranty?",
        spec,
        config_id=config_id,
        embedder=embedder,
    )

    assert embedder.calls == 0
    assert ans.citations[0].chunk_id == ids[0] and ans.has_valid_citation
    assert [s["name"] for s in ans.trace["spans"]] == STAGES
    retrieve_span = _span(ans, "retrieve")
    assert retrieve_span["mode"] == "keyword" and retrieve_span["indexed"] is True
    assert retrieve_span["embed_model"] is None and retrieve_span["vector_store"] is None
    assert retrieve_span["keyword_ranks"] == [1] and retrieve_span["vector_ranks"] == [None]
    assert await _usage_kinds(pool, workspace.id) == ["generate"]


async def test_keyword_question_with_no_searchable_words_refuses_without_a_model_call(
    pool, workspace
):
    spec = make_spec(retriever=RetrieverSpec(mode="keyword"))
    await seed_chunks(pool, workspace.id, spec, TEXTS, embed=False)
    config_id = await _config(pool, workspace.id, spec)
    llm = ScriptedLLM("should not be called")
    for question in ("the of and?", "?!...", "'; drop table chunks; --"):
        ans = await answer(pool, workspace.id, question, spec, config_id=config_id, llm=llm)
        assert ans.refused and ans.retrieved == [] and ans.text == NOT_IN_DOCUMENTS
    assert llm.calls == [] and await _usage_kinds(pool, workspace.id) == []


async def test_hybrid_embeds_once_and_reports_both_ranks(pool, workspace):
    spec = make_spec(retriever=RetrieverSpec(mode="hybrid", top_k=2, alpha=0.5))
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    embedder = CountingEmbedder()

    ans = await answer(
        pool, workspace.id, "battery warranty", spec, config_id=config_id, embedder=embedder
    )

    assert embedder.calls == 1 and embedder.texts == ["battery warranty"]
    top = ans.retrieved[0]
    assert top.chunk_id == ids[0] and (top.vector_rank, top.keyword_rank) == (1, 1)
    assert top.score == pytest.approx(0.5 / 61 + 0.5 / 61)
    span = _span(ans, "retrieve")
    assert span["mode"] == "hybrid" and span["vector_ranks"][0] == 1
    assert span["keyword_ranks"][0] == 1 and span["vector_store"] == "pgvector"
    assert await _usage_kinds(pool, workspace.id) == ["embed_query", "generate"]


# Bag-of-words cosine favours the short chunk that only repeats one query word;
# the reranker prefers the chunk containing both.
RERANK_TEXTS = [
    "Battery battery battery battery.",
    "Shipping takes five working days.",
    "The battery warranty lasts two years from the date of purchase in most regions.",
    "Battery disposal follows local rules.",
]


async def test_reranker_reorders_truncates_and_citations_follow_the_new_order(pool, workspace):
    spec = make_spec(
        retriever=RetrieverSpec(top_k=4),
        reranker=RerankerSpec(provider="fake", model="fake-rr", top_n=2),
    )
    ids = await seed_chunks(pool, workspace.id, spec, RERANK_TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    llm = ScriptedLLM("Two years [1]. See also [2]. Not a source [3].")
    question = "battery warranty"

    ans = await answer(pool, workspace.id, question, spec, config_id=config_id, llm=llm)

    # Retrieval alone would have put the keyword-stuffed chunk first.
    plain = make_spec(retriever=RetrieverSpec(top_k=4))
    plain_ans = await answer(
        pool, workspace.id, question, plain, config_id=config_id, llm=FakeLLM(), log=False
    )
    assert plain_ans.retrieved[0].chunk_id == ids[0]

    assert [c.chunk_id for c in ans.retrieved][0] == ids[2] and len(ans.retrieved) == 2
    assert ans.retrieved[0].rerank_score > ans.retrieved[1].rerank_score
    # What the reranker chose from is kept too: all four, in retrieval order, unscored.
    assert [c.chunk_id for c in ans.candidates] == [c.chunk_id for c in plain_ans.retrieved]
    assert len(ans.candidates) == 4 and all(c.rerank_score is None for c in ans.candidates)
    assert {c.chunk_id for c in ans.retrieved} < {c.chunk_id for c in ans.candidates}
    # Without a reranker the two lists are the same.
    assert plain_ans.candidates == plain_ans.retrieved
    # Citations number the chunks the model saw: [3] no longer exists.
    assert [(c.n, c.chunk_id) for c in ans.citations] == [
        (1, ans.retrieved[0].chunk_id),
        (2, ans.retrieved[1].chunk_id),
    ]
    assert ' n="1" file="doc.txt"' in llm.calls[0] and ' n="3"' not in llm.calls[0]
    assert RERANK_TEXTS[2] in llm.calls[0].split(' n="2"')[0]

    span = _span(ans, "rerank")
    assert (span["provider"], span["model"]) == ("fake", "fake-rr")
    assert (span["candidates"], span["kept"], span["top_n"]) == (4, 2, 2)
    assert span["scores"] == sorted(span["scores"], reverse=True)
    assert span["chunk_ids"] == [str(c.chunk_id) for c in ans.retrieved]
    assert span["cost_usd"] == 0.0
    assert _span(ans, "retrieve")["chunk_ids"] != span["chunk_ids"]
    assert await _usage_kinds(pool, workspace.id) == ["embed_query", "generate", "rerank"]
    async with workspace_tx(pool, workspace.id) as conn:
        logged = await conn.fetchval("select chunk_ids from query_logs")
    assert logged == [c.chunk_id for c in ans.retrieved]


class PricedReranker:
    model = "priced"

    def __init__(self, scores=None, error: Exception | None = None) -> None:
        self.scores, self.error, self.calls = scores, error, 0

    async def rerank(self, query, documents) -> RerankResult:
        self.calls += 1
        if self.error:
            raise self.error
        scores = self.scores if self.scores is not None else [0.0] * len(documents)
        return RerankResult(scores=scores, units=1, cost_usd=0.002)


async def test_rerank_cost_is_logged_and_ties_keep_retrieval_order(pool, workspace):
    spec = make_spec(
        retriever=RetrieverSpec(top_k=3),
        reranker=RerankerSpec(provider="fake", model="fake", top_n=3),
    )
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    reranker = PricedReranker()  # all scores equal

    ans = await answer(
        pool, workspace.id, "battery warranty", spec, config_id=config_id, reranker=reranker
    )

    assert reranker.calls == 1
    assert _span(ans, "rerank")["chunk_ids"] == _span(ans, "retrieve")["chunk_ids"]
    assert ans.cost_usd == pytest.approx(0.002)
    async with workspace_tx(pool, workspace.id) as conn:
        row = await conn.fetchrow(
            "select model, tokens, cost_usd from usage_log where kind='rerank'"
        )
    assert (row["model"], row["tokens"], float(row["cost_usd"])) == ("priced", 1, 0.002)


async def test_reranker_failure_keeps_earlier_spend_and_bad_score_count_is_an_error(
    pool, workspace
):
    spec = make_spec(reranker=RerankerSpec(provider="fake", model="fake", top_n=2))
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    llm = ScriptedLLM("unused")

    for reranker in (PricedReranker(error=ProviderError("rerank down")), PricedReranker([0.5])):
        with pytest.raises(ProviderError):
            await answer(
                pool,
                workspace.id,
                "battery warranty",
                spec,
                config_id=config_id,
                llm=llm,
                reranker=reranker,
            )
    assert llm.calls == []
    # Query embeddings were paid both times; the second reranker call was paid too.
    assert await _usage_kinds(pool, workspace.id) == ["embed_query", "embed_query", "rerank"]


async def test_reranker_is_skipped_when_nothing_was_retrieved(pool, workspace):
    spec = make_spec(reranker=RerankerSpec(provider="fake", model="fake", top_n=2))
    await seed_chunks(pool, workspace.id, spec, TEXTS, embed=False)
    config_id = await _config(pool, workspace.id, spec)
    reranker = PricedReranker()
    ans = await answer(pool, workspace.id, "battery", spec, config_id=config_id, reranker=reranker)
    assert reranker.calls == 0 and ans.refused and _span(ans, "rerank") == {"skipped": True}


class TransformingLLM:
    """Answers transform prompts with `transform`, answer prompts like the fake."""

    model = "transforming"

    def __init__(self, transform: str | Exception) -> None:
        self.transform = transform
        self.systems: list[str] = []
        self.users: list[str] = []

    async def complete(self, system, user, *, max_tokens, temperature) -> LLMResult:
        self.systems.append(system)
        self.users.append(user)
        if system.startswith("TASK:"):
            if isinstance(self.transform, Exception):
                raise self.transform
            return LLMResult(text=self.transform, input_tokens=20, output_tokens=5, cost_usd=0.001)
        base = await FakeLLM().complete(system, user, max_tokens=max_tokens, temperature=0.0)
        return LLMResult(base.text, base.input_tokens, base.output_tokens, cost_usd=0.004)


QUESTION = "Could you tell me how long the cover on the power cell lasts?"


async def test_rewrite_drives_both_retrievers_and_the_answer_uses_the_original_question(
    pool, workspace
):
    spec = make_spec(
        retriever=RetrieverSpec(mode="hybrid", top_k=1), query=QuerySpec(mode="rewrite")
    )
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    embedder, llm = CountingEmbedder(), TransformingLLM("battery warranty years")

    ans = await answer(
        pool, workspace.id, QUESTION, spec, config_id=config_id, embedder=embedder, llm=llm
    )

    # The question shares no content word with the warranty chunk; the rewrite does.
    assert ans.transformed_query == "battery warranty years"
    assert embedder.texts == ["battery warranty years"]
    assert ans.retrieved[0].chunk_id == ids[0]
    assert (ans.retrieved[0].vector_rank, ans.retrieved[0].keyword_rank) == (1, 1)
    assert llm.systems[0].startswith("TASK: rewrite-query")
    assert f"\n{QUESTION}\n" in llm.users[1] and "battery warranty years" not in llm.users[1]

    span = _span(ans, "transform")
    assert span["mode"] == "rewrite" and span["transformed"] is True
    assert span["output"] == "battery warranty years" and span["fallback"] is None
    assert (span["input_tokens"], span["output_tokens"], span["cost_usd"]) == (20, 5, 0.001)
    assert ans.cost_usd == pytest.approx(0.005)
    assert await _usage_kinds(pool, workspace.id) == ["embed_query", "generate", "query_transform"]
    async with workspace_tx(pool, workspace.id) as conn:
        row = await conn.fetchrow(
            "select model, tokens, cost_usd from usage_log where kind = 'query_transform'"
        )
        assert await conn.fetchval("select question from query_logs") == QUESTION
    assert (row["model"], row["tokens"], float(row["cost_usd"])) == ("transforming", 25, 0.001)


async def test_hyde_embeds_the_passage_while_keyword_search_keeps_the_question(pool, workspace):
    spec = make_spec(retriever=RetrieverSpec(mode="hybrid", top_k=3), query=QuerySpec(mode="hyde"))
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    passage = "The warranty covers battery replacement for two years."
    embedder, llm = CountingEmbedder(), TransformingLLM(passage)

    ans = await answer(
        pool,
        workspace.id,
        "Is the office closed on holidays?",
        spec,
        config_id=config_id,
        embedder=embedder,
        llm=llm,
    )

    assert embedder.texts == [passage] and ans.transformed_query == passage
    by_id = {c.chunk_id: c for c in ans.retrieved}
    assert by_id[ids[0]].vector_rank == 1  # nearest to the passage
    assert by_id[ids[2]].keyword_rank == 1  # matches the question's own words
    assert by_id[ids[0]].keyword_rank is None
    assert (
        "Is the office closed on holidays?" in llm.users[1]
        and passage not in llm.users[1].split("<question-")[1]
    )
    assert _span(ans, "transform")["mode"] == "hyde"


@pytest.mark.parametrize("mode", ["rewrite", "hyde"])
@pytest.mark.parametrize("bad", [ProviderError("llm down"), "   "])
async def test_transform_failure_falls_back_to_the_question_and_still_answers(
    pool, workspace, mode, bad
):
    spec = make_spec(query=QuerySpec(mode=mode))
    ids = await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    embedder, llm = CountingEmbedder(), TransformingLLM(bad)

    ans = await answer(
        pool,
        workspace.id,
        "battery warranty",
        spec,
        config_id=config_id,
        embedder=embedder,
        llm=llm,
    )

    assert embedder.texts == ["battery warranty"] and ans.transformed_query is None
    assert ans.citations[0].chunk_id == ids[0]
    span = _span(ans, "transform")
    assert span["transformed"] is False
    assert span["fallback"] == ("ProviderError" if isinstance(bad, Exception) else "empty")
    expected = ["embed_query", "generate"] + (
        [] if isinstance(bad, Exception) else ["query_transform"]
    )
    assert await _usage_kinds(pool, workspace.id) == sorted(expected)


async def test_no_transform_is_paid_for_when_nothing_is_indexed(pool, workspace):
    spec = make_spec(
        embedder=EmbedderSpec(provider="fake", model="fake-neverindexed"),
        query=QuerySpec(mode="rewrite"),
    )
    config_id = await _config(pool, workspace.id, spec)
    llm = TransformingLLM("should not be asked")
    ans = await answer(pool, workspace.id, "anything?", spec, config_id=config_id, llm=llm)
    assert ans.refused and llm.systems == [] and ans.transformed_query is None
    assert _span(ans, "transform")["transformed"] is False
    assert await _counts(pool, workspace.id) == (1, 0)


async def test_fake_llm_runs_rewrite_and_hyde_end_to_end(pool, workspace):
    await seed_chunks(pool, workspace.id, make_spec(), TEXTS)  # the query stage shares chunks
    for mode in ("rewrite", "hyde"):
        spec = make_spec(query=QuerySpec(mode=mode))
        config_id = await _config(pool, workspace.id, spec)
        ans = await answer(
            pool, workspace.id, "What is the battery warranty?", spec, config_id=config_id
        )
        assert ans.has_valid_citation and "warranty" in ans.transformed_query
        assert ans.text.startswith("The warranty covers battery replacement")


async def test_unconfigured_stages_fail_before_any_spend(pool, workspace, monkeypatch):
    from omni_rag.settings import get_settings

    monkeypatch.setattr(get_settings(), "cohere_api_key", None)
    monkeypatch.setattr(get_settings(), "qdrant_url", None)
    monkeypatch.setattr(get_settings(), "qdrant_location", None)
    base = make_spec()
    await seed_chunks(pool, workspace.id, base, TEXTS)
    config_id = await _config(pool, workspace.id, base)
    cases = {
        "cohere": make_spec(reranker=RerankerSpec(provider="cohere", model="rerank-v3.5")),
        "sentence-transformers": make_spec(
            reranker=RerankerSpec(provider="sentence-transformers", model="BAAI/bge-reranker-base")
        ),
        "qdrant": make_spec(vector_store=VectorStoreSpec(name="qdrant")),
    }
    try:
        import sentence_transformers  # noqa: F401

        del cases["sentence-transformers"]  # installed here: nothing to refuse
    except ImportError:
        pass
    for provider, spec in cases.items():
        embedder, llm = CountingEmbedder(), ScriptedLLM("should not be called")
        with pytest.raises(ProviderNotConfigured) as err:
            await answer(
                pool, workspace.id, "battery", spec, config_id=config_id, embedder=embedder, llm=llm
            )
        assert err.value.provider == provider
        assert embedder.calls == 0 and llm.calls == []
    assert await _counts(pool, workspace.id) == (0, 0)


class FailingLLM:
    model = "failing"

    async def complete(self, system, user, *, max_tokens, temperature) -> LLMResult:
        raise ProviderError("upstream exploded")


async def test_spend_before_a_failure_is_still_recorded(pool, workspace):
    spec = make_spec()
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)

    with pytest.raises(ProviderError):
        await answer(
            pool, workspace.id, "battery warranty", spec, config_id=config_id, llm=FailingLLM()
        )

    async with workspace_tx(pool, workspace.id) as conn:
        rows = await conn.fetch("select kind, config_id from usage_log")
        assert await conn.fetchval("select count(*) from query_logs") == 0
    assert [(r["kind"], r["config_id"]) for r in rows] == [("embed_query", config_id)]

    # log=False stays silent on failure too.
    with pytest.raises(ProviderError):
        await answer(
            pool,
            workspace.id,
            "battery warranty",
            spec,
            config_id=config_id,
            llm=FailingLLM(),
            log=False,
        )
    async with workspace_tx(pool, workspace.id) as conn:
        assert await conn.fetchval("select count(*) from usage_log") == 1


async def test_retrieval_survives_a_generation_failure_for_whoever_wants_to_score_it(
    pool, workspace
):
    spec = make_spec(
        retriever=RetrieverSpec(top_k=4),
        reranker=RerankerSpec(provider="fake", model="fake-rr", top_n=2),
    )
    ids = await seed_chunks(pool, workspace.id, spec, RERANK_TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    with pytest.raises(ProviderError) as caught:
        await answer(
            pool,
            workspace.id,
            "battery warranty",
            spec,
            config_id=config_id,
            llm=FailingLLM(),
            log=False,
        )
    candidates, given = retrieval_before_failure(caught.value)
    assert len(candidates) == 4 and [c.chunk_id for c in given][0] == ids[2] and len(given) == 2
    # A failure before retrieval finished carries nothing.
    assert retrieval_before_failure(ProviderError("embedding failed")) is None


async def test_usage_kind_records_eval_spend_without_a_query_log(pool, workspace):
    spec = make_spec()
    await seed_chunks(pool, workspace.id, spec, TEXTS)
    config_id = await _config(pool, workspace.id, spec)
    await answer(
        pool,
        workspace.id,
        "battery warranty",
        spec,
        config_id=config_id,
        llm=FakeLLM(),
        log=False,
        usage_kind="eval_answer",
    )
    async with workspace_tx(pool, workspace.id) as conn:
        rows = await conn.fetch("select kind, config_id from usage_log")
        assert await conn.fetchval("select count(*) from query_logs") == 0
    assert [r["kind"] for r in rows] == ["eval_answer", "eval_answer"]


@pytest.mark.parametrize(
    "question",
    [
        "",
        "   ",
        "\n",
        "leave\x00policy",
        "leave \ud800 policy",
        "\u200b\u200d",
        "\x07\u200e \ufeff",
    ],
)
async def test_answer_rejects_an_unusable_question_before_any_spend(pool, workspace, question):
    from omni_rag.pipeline import InvalidQuestion

    spec = make_spec()
    await seed_chunks(pool, workspace.id, spec, ["Annual leave is twenty five days."])
    config_id = await _config(pool, workspace.id, spec)
    embedder = CountingEmbedder()
    llm = ScriptedLLM("should never be called")
    with pytest.raises(InvalidQuestion):
        await answer(
            pool, workspace.id, question, spec, config_id=config_id, embedder=embedder, llm=llm
        )
    assert embedder.calls == 0 and llm.calls == []
    assert await _counts(pool, workspace.id) == (0, 0)
