import json
import math

import httpx
import pytest

from omni_rag.config_spec import EmbedderSpec
from omni_rag.embedders import FakeEmbedder, OpenAIEmbedder, get_embedder
from omni_rag.embedders._http import MAX_TRIES, ProviderError


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _openai(handler, model="text-embedding-3-small") -> OpenAIEmbedder:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAIEmbedder(
        model, api_key="sk-test", base_url="https://api.test/v1", client=client, base_delay=0
    )


def _ok(request: httpx.Request) -> httpx.Response:
    inputs = json.loads(request.content)["input"]
    # Returned out of order on purpose: the client must sort by index.
    data = [{"index": i, "embedding": [float(len(t)), 0.0]} for i, t in enumerate(inputs)][::-1]
    return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 10 * len(inputs)}})


async def test_fake_embedder_is_deterministic_normalised_and_similarity_ordered():
    emb = FakeEmbedder()
    texts = [
        "the cat sat on the mat",
        "a cat sat on a mat today",
        "quarterly revenue grew twelve percent",
    ]
    res = await emb.embed(texts)
    again = await emb.embed(texts)
    assert res.vectors == again.vectors and res.cost_usd == 0
    assert all(len(v) == emb.dimension == 64 for v in res.vectors)
    assert all(math.isclose(_cos(v, v), 1.0, rel_tol=1e-9) for v in res.vectors)
    assert _cos(res.vectors[0], res.vectors[1]) > _cos(res.vectors[0], res.vectors[2])


async def test_fake_embedder_handles_empty_text_and_empty_list():
    emb = FakeEmbedder("my-fake")
    assert emb.model == "my-fake"
    (vec,) = (await emb.embed([""])).vectors
    assert math.isclose(_cos(vec, vec), 1.0)
    assert (await emb.embed([])).vectors == []


async def test_openai_batches_keeps_order_and_computes_cost():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _ok(request)

    emb = _openai(handler)
    texts = ["x" * (i % 7 + 1) for i in range(250)]
    res = await emb.embed(texts)

    assert [len(json.loads(c.content)["input"]) for c in calls] == [100, 100, 50]
    assert calls[0].url == "https://api.test/v1/embeddings"
    assert calls[0].headers["authorization"] == "Bearer sk-test"
    assert [v[0] for v in res.vectors] == [float(len(t)) for t in texts]
    assert res.tokens == 2500
    assert res.cost_usd == pytest.approx(2500 * 0.02 / 1_000_000)
    assert emb.dimension == 1536


async def test_openai_retries_429_and_5xx_then_succeeds():
    statuses = iter([429, 503])
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        status = next(statuses, None)
        if status is not None:
            return httpx.Response(status, headers={"retry-after": "0"}, text="slow down")
        return _ok(request)

    res = await _openai(handler).embed(["hello"])
    assert attempts == 3 and len(res.vectors) == 1


async def test_openai_gives_up_after_max_tries():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, text="broken")

    with pytest.raises(ProviderError, match="HTTP 500"):
        await _openai(handler).embed(["hello"])
    assert attempts == MAX_TRIES


async def test_openai_does_not_retry_client_errors():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderError, match="HTTP 401.*bad key"):
        await _openai(handler).embed(["hello"])
    assert attempts == 1


async def test_openai_retries_transport_errors():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("no route")
        return _ok(request)

    assert len((await _openai(handler).embed(["hello"])).vectors) == 1
    assert attempts == 2


async def test_openai_rejects_short_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "usage": {"total_tokens": 1}})

    with pytest.raises(ProviderError, match="asked for 1"):
        await _openai(handler).embed(["hello"])


def test_openai_rejects_unknown_model_and_large_model_dimension():
    with pytest.raises(ValueError, match="unknown OpenAI embedding model"):
        OpenAIEmbedder("text-embedding-9000", api_key="k")
    assert OpenAIEmbedder("text-embedding-3-large", api_key="k").dimension == 3072


def test_get_embedder_dispatch(monkeypatch):
    from omni_rag.settings import get_settings

    assert isinstance(get_embedder(EmbedderSpec(provider="fake", model="fake")), FakeEmbedder)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    get_settings.cache_clear()
    try:
        assert isinstance(get_embedder(EmbedderSpec()), OpenAIEmbedder)
        monkeypatch.setenv("OPENAI_API_KEY", "")
        get_settings.cache_clear()
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            get_embedder(EmbedderSpec())
    finally:
        get_settings.cache_clear()


def test_sentence_transformers_missing_extra_gives_clear_error():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="local-embeddings"):
            get_embedder(
                EmbedderSpec(
                    provider="sentence-transformers", model="sentence-transformers/all-MiniLM-L6-v2"
                )
            )
    else:
        pytest.skip("sentence-transformers is installed; the error path does not apply")
