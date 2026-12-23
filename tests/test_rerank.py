"""Rerankers: the fake scorer, the Cohere client over mocked HTTP, and dispatch."""

import builtins
import json

import httpx
import pytest

from omni_rag.config_spec import COHERE_RERANK_MODELS, RerankerSpec
from omni_rag.embedders._http import ProviderError
from omni_rag.generation import ProviderNotConfigured
from omni_rag.rerank import CohereReranker, FakeReranker, get_reranker
from omni_rag.rerank.cohere import MODELS
from omni_rag.settings import get_settings

DOCS = [
    "Quarterly revenue grew twelve percent.",
    "The battery warranty lasts two years.",
    "A battery must be recycled.",
]


def test_cohere_allow_list_matches_the_price_table():
    assert set(COHERE_RERANK_MODELS) == set(MODELS)


async def test_fake_reranker_scores_by_share_of_query_words():
    res = await FakeReranker().rerank("battery warranty", DOCS)
    assert res.scores == [0.0, 1.0, 0.5]
    assert (res.units, res.cost_usd) == (0, 0.0)
    assert (await FakeReranker().rerank("?!", DOCS)).scores == [0.0, 0.0, 0.0]
    assert (await FakeReranker().rerank("battery", [])).scores == []


def _cohere(handler) -> CohereReranker:
    return CohereReranker(
        "rerank-v3.5",
        api_key="co-test",
        base_url="https://cohere.test/",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_delay=0,
    )


async def test_cohere_request_shape_scores_in_input_order_and_cost():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                # Cohere answers best first; we need the scores back in input order.
                "results": [
                    {"index": 1, "relevance_score": 0.93},
                    {"index": 2, "relevance_score": 0.41},
                    {"index": 0, "relevance_score": 0.02},
                ],
                "meta": {"billed_units": {"search_units": 2}},
            },
        )

    res = await _cohere(handler).rerank("battery warranty", DOCS)

    body = json.loads(seen[0].content)
    assert seen[0].url == "https://cohere.test/v2/rerank"
    assert seen[0].headers["authorization"] == "Bearer co-test"
    assert body == {
        "model": "rerank-v3.5",
        "query": "battery warranty",
        "documents": DOCS,
        "top_n": 3,
    }
    assert res.scores == [0.02, 0.93, 0.41]
    assert res.units == 2 and res.cost_usd == pytest.approx(2 * MODELS["rerank-v3.5"])


async def test_cohere_retries_then_succeeds_and_defaults_to_one_unit():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, text="slow down")
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    res = await _cohere(handler).rerank("q", ["one doc"])
    assert attempts == 2 and res.scores == [0.5]
    assert res.units == 1 and res.cost_usd == pytest.approx(MODELS["rerank-v3.5"])


@pytest.mark.parametrize(
    "payload",
    [
        {"results": [{"index": 0, "relevance_score": 0.5}]},  # one score for three documents
        {"results": [{"index": 7, "relevance_score": 0.5}]},  # index out of range
        {"results": [{"relevance_score": 0.5}]},
        {"nothing": True},
    ],
)
async def test_cohere_bad_response_shapes_are_provider_errors(payload):
    with pytest.raises(ProviderError):
        await _cohere(lambda request: httpx.Response(200, json=payload)).rerank("q", DOCS)


async def test_cohere_client_error_surfaces_and_empty_input_makes_no_call():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text="bad key")

    reranker = _cohere(handler)
    assert (await reranker.rerank("q", [])).scores == [] and calls == 0
    with pytest.raises(ProviderError, match="401"):
        await reranker.rerank("q", DOCS)
    assert calls == 1  # a 4xx is not retried


def test_unknown_cohere_model_is_rejected_by_the_client_too():
    with pytest.raises(ValueError, match="unknown Cohere rerank model"):
        CohereReranker("rerank-imaginary", api_key="k")


def test_get_reranker_dispatch_and_not_configured_errors(monkeypatch):
    assert isinstance(get_reranker(RerankerSpec(provider="fake", model="fake")), FakeReranker)

    monkeypatch.setenv("COHERE_API_KEY", "co-env")
    get_settings.cache_clear()
    try:
        cohere = get_reranker(RerankerSpec(provider="cohere", model="rerank-v3.5"))
        assert isinstance(cohere, CohereReranker) and cohere.model == "rerank-v3.5"

        monkeypatch.setenv("COHERE_API_KEY", "")
        get_settings.cache_clear()
        with pytest.raises(ProviderNotConfigured, match="COHERE_API_KEY") as err:
            get_reranker(RerankerSpec(provider="cohere", model="rerank-v3.5"))
        assert err.value.provider == "cohere"

        monkeypatch.setenv("ENABLE_FAKE_PROVIDERS", "false")
        get_settings.cache_clear()
        with pytest.raises(ProviderNotConfigured, match="disabled") as err:
            get_reranker(RerankerSpec(provider="fake", model="fake"))
        assert err.value.provider == "fake"
    finally:
        get_settings.cache_clear()


def test_local_reranker_without_the_package_names_the_extra(monkeypatch):
    from omni_rag.rerank import local

    real_import = builtins.__import__

    def no_sentence_transformers(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sentence_transformers)
    local._load.cache_clear()
    spec = RerankerSpec(provider="sentence-transformers", model="BAAI/bge-reranker-base")
    with pytest.raises(ProviderNotConfigured, match="local-embeddings") as err:
        get_reranker(spec)
    assert err.value.provider == "sentence-transformers"
    local._load.cache_clear()


async def test_local_reranker_loads_once_and_scores_pairs(monkeypatch):
    """The CrossEncoder wrapper, with the model class stubbed (the package is optional)."""
    import sys
    import types

    from omni_rag.rerank import local

    loads: list[str] = []

    class StubCrossEncoder:
        def __init__(self, name: str) -> None:
            loads.append(name)

        def predict(self, pairs):
            return [float(len(doc)) for _query, doc in pairs]

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = StubCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    local._load.cache_clear()
    try:
        first = local.CrossEncoderReranker("BAAI/bge-reranker-base")
        second = local.CrossEncoderReranker("BAAI/bge-reranker-base")
        res = await first.rerank("q", ["ab", "abcd"])
        assert res.scores == [2.0, 4.0] and res.cost_usd == 0.0
        assert (await second.rerank("q", [])).scores == []
        assert loads == ["BAAI/bge-reranker-base"]  # loaded once for both
    finally:
        local._load.cache_clear()
