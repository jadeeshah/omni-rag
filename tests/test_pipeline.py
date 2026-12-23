import json
from uuid import UUID

import pytest
from test_retrieval import make_spec, seed_chunks

from omni_rag.config_spec import EmbedderSpec, QuerySpec, RerankerSpec, RetrieverSpec
from omni_rag.db import workspace_tx
from omni_rag.embedders import FakeEmbedder
from omni_rag.embedders._http import ProviderError
from omni_rag.generation import NOT_IN_DOCUMENTS, FakeLLM
from omni_rag.pipeline import answer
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

    async def embed(self, texts):
        self.calls += 1
        return await super().embed(texts)


@pytest.mark.parametrize("indexed", [False, True])
async def test_week_three_features_fail_fast(pool, workspace, indexed):
    """Rejected before any model call, whether or not anything is indexed."""
    base = make_spec()
    if indexed:
        await seed_chunks(pool, workspace.id, base, TEXTS)
    config_id = await _config(pool, workspace.id, base)
    for spec in (
        make_spec(retriever=RetrieverSpec(mode="hybrid")),
        make_spec(retriever=RetrieverSpec(mode="keyword")),
        make_spec(query=QuerySpec(rewrite=True)),
        make_spec(reranker=RerankerSpec(name="bge-reranker-base")),
    ):
        embedder, llm = CountingEmbedder(), ScriptedLLM("should not be called")
        with pytest.raises(NotImplementedError, match="week 3"):
            await answer(
                pool, workspace.id, "q", spec, config_id=config_id, embedder=embedder, llm=llm
            )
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
