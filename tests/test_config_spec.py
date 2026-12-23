"""Spec validation: only allow-listed models and sane chunk settings get a config."""

import pytest
from pydantic import ValidationError

from omni_rag.config_spec import (
    OPENAI_EMBEDDING_MODELS,
    ChunkerSpec,
    EmbedderSpec,
    GeneratorSpec,
    PipelineSpec,
    QuerySpec,
    RerankerSpec,
    RetrieverSpec,
)
from omni_rag.embedders import registry_key
from omni_rag.embedders.openai import MODELS


def test_openai_allow_list_matches_the_price_table():
    assert set(OPENAI_EMBEDDING_MODELS) == set(MODELS)


def test_default_spec_is_valid():
    assert PipelineSpec().embedder.registry_key == "openai:text-embedding-3-small"


def test_registry_key_is_provider_qualified():
    spec = EmbedderSpec(provider="fake", model="fake-a1")
    assert registry_key(spec) == spec.registry_key == "fake:fake-a1"


@pytest.mark.parametrize("model", ["fake", "fake-64", "fake-e2e"])
def test_fake_model_names_accepted(model):
    assert EmbedderSpec(provider="fake", model=model).model == model
    assert GeneratorSpec(provider="fake", model=model).model == model


@pytest.mark.parametrize(
    "model",
    [
        "!!!",
        "",
        "f",
        "text-embedding-3-small",
        "fake-",
        "fake-a-b",
        "fake_x",
        "Fake-x",
        "fake-" + "a" * 25,
    ],
)
def test_fake_model_names_rejected(model):
    with pytest.raises(ValidationError):
        EmbedderSpec(provider="fake", model=model)
    with pytest.raises(ValidationError):
        GeneratorSpec(provider="fake", model=model)


@pytest.mark.parametrize("model", ["text-embedding-3-small-x", "text-embedding-ada-002", "fake"])
def test_openai_embedding_model_must_be_known(model):
    with pytest.raises(ValidationError, match="not allowed"):
        EmbedderSpec(provider="openai", model=model)


def test_local_embedding_models_come_from_the_settings_allow_list(monkeypatch):
    from omni_rag.settings import get_settings

    ok = EmbedderSpec(provider="sentence-transformers", model="BAAI/bge-small-en-v1.5")
    assert ok.registry_key == "sentence-transformers:BAAI/bge-small-en-v1.5"
    with pytest.raises(ValidationError, match="not allowed"):
        EmbedderSpec(provider="sentence-transformers", model="someone/anything")

    monkeypatch.setenv("ALLOWED_LOCAL_EMBEDDING_MODELS", '["someone/anything"]')
    get_settings.cache_clear()
    try:
        EmbedderSpec(provider="sentence-transformers", model="someone/anything")
        with pytest.raises(ValidationError):
            EmbedderSpec(provider="sentence-transformers", model="BAAI/bge-small-en-v1.5")
    finally:
        get_settings.cache_clear()


def test_overlap_is_capped_at_half_of_size():
    assert ChunkerSpec(size=64, overlap=32).overlap == 32
    for size, overlap in [(64, 33), (32, 31), (8192, 8191)]:
        with pytest.raises(ValidationError, match="half"):
            ChunkerSpec(size=size, overlap=overlap)


def test_unknown_prompt_id_is_rejected():
    with pytest.raises(ValidationError, match="prompt_id"):
        GeneratorSpec(prompt_id="nope")


def test_fake_embedder_can_be_disabled(monkeypatch):
    from omni_rag.embedders import get_embedder
    from omni_rag.settings import get_settings

    monkeypatch.setenv("ENABLE_FAKE_PROVIDERS", "false")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="disabled"):
            get_embedder(EmbedderSpec(provider="fake", model="fake"))
    finally:
        get_settings.cache_clear()


def test_vector_store_is_part_of_the_spec_hash_but_not_of_the_chunk_hashes():
    from omni_rag.config_spec import VectorStoreSpec

    default, again = PipelineSpec(), PipelineSpec()
    assert default.vector_store.name == "pgvector"
    assert default.canonical() == again.canonical() and default.spec_hash == again.spec_hash
    assert default.spec_hash == PipelineSpec.model_validate(default.canonical()).spec_hash

    qdrant = PipelineSpec(vector_store=VectorStoreSpec(name="qdrant"))
    assert qdrant.spec_hash != default.spec_hash
    assert qdrant.parser_config_hash == default.parser_config_hash
    assert qdrant.chunk_config_hash == default.chunk_config_hash


def test_a_spec_stored_before_vector_stores_existed_loads_as_pgvector():
    old = PipelineSpec().canonical()
    del old["vector_store"]
    assert PipelineSpec.model_validate(old).vector_store.name == "pgvector"


def test_unknown_vector_store_is_rejected():
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        PipelineSpec.model_validate({"vector_store": {"name": "pinecone"}})


def test_retriever_fields_defaults_and_bounds():
    r = RetrieverSpec()
    assert (r.mode, r.top_k, r.alpha, r.candidate_pool) == ("vector", 5, 0.5, 50)
    for bad in (
        {"mode": "semantic"},
        {"top_k": 0},
        {"top_k": 201},
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"candidate_pool": 0},
        {"candidate_pool": 501},
    ):
        with pytest.raises(ValidationError):
            RetrieverSpec(**bad)


def test_query_mode_replaces_the_old_boolean():
    assert QuerySpec().mode == "none"
    assert {QuerySpec(mode=m).mode for m in ("none", "rewrite", "hyde")} == {
        "none",
        "rewrite",
        "hyde",
    }
    with pytest.raises(ValidationError):
        QuerySpec(mode="translate")
    with pytest.raises(ValidationError):
        QuerySpec(mode="rewrite", rewrite=True)  # one or the other, not both


def test_a_spec_stored_with_the_old_query_field_still_loads():
    stored = PipelineSpec().canonical()
    stored["query"] = {"rewrite": False}
    assert PipelineSpec.model_validate(stored).query.mode == "none"
    stored["query"] = {"rewrite": True}
    assert PipelineSpec.model_validate(stored).query.mode == "rewrite"


def test_reranker_models_are_allow_listed_per_provider(monkeypatch):
    from omni_rag.settings import get_settings

    assert RerankerSpec(provider="fake", model="fake-rr").top_n == 5
    assert RerankerSpec(provider="cohere", model="rerank-v3.5")
    assert RerankerSpec(provider="sentence-transformers", model="BAAI/bge-reranker-base")
    for provider, model in [
        ("fake", "rerank-v3.5"),
        ("fake", "bge"),
        ("cohere", "rerank-imaginary"),
        ("cohere", "fake"),
        ("sentence-transformers", "someone/anything"),
        ("openai", "gpt-4.1-mini"),
    ]:
        with pytest.raises(ValidationError):
            RerankerSpec(provider=provider, model=model)
    with pytest.raises(ValidationError):
        RerankerSpec(name="bge-reranker-base")  # the old shape
    for top_n in (0, 101):
        with pytest.raises(ValidationError):
            RerankerSpec(provider="fake", model="fake", top_n=top_n)

    monkeypatch.setenv("ALLOWED_RERANKER_MODELS", '["someone/anything"]')
    get_settings.cache_clear()
    try:
        RerankerSpec(provider="sentence-transformers", model="someone/anything")
        with pytest.raises(ValidationError, match="not allowed"):
            RerankerSpec(provider="sentence-transformers", model="BAAI/bge-reranker-base")
    finally:
        get_settings.cache_clear()


def test_reranker_cannot_keep_more_than_retrieval_returns():
    fake = {"provider": "fake", "model": "fake"}
    PipelineSpec(retriever=RetrieverSpec(top_k=5), reranker=RerankerSpec(**fake, top_n=5))
    with pytest.raises(ValidationError, match="top_n must be at most retriever.top_k"):
        PipelineSpec(retriever=RetrieverSpec(top_k=3), reranker=RerankerSpec(**fake, top_n=4))
    with pytest.raises(ValidationError, match="top_n"):
        PipelineSpec(reranker=RerankerSpec(**fake, top_n=6))  # default top_k is 5


def test_hyde_needs_a_vector_side():
    for mode in ("vector", "hybrid"):
        PipelineSpec(retriever=RetrieverSpec(mode=mode), query=QuerySpec(mode="hyde"))
    with pytest.raises(ValidationError, match="hyde"):
        PipelineSpec(retriever=RetrieverSpec(mode="keyword"), query=QuerySpec(mode="hyde"))
    PipelineSpec(retriever=RetrieverSpec(mode="keyword"), query=QuerySpec(mode="rewrite"))


def test_query_side_stages_change_the_spec_hash_but_not_the_chunk_hashes():
    base = PipelineSpec()
    variants = [
        PipelineSpec(retriever=RetrieverSpec(mode="hybrid")),
        PipelineSpec(retriever=RetrieverSpec(mode="hybrid", alpha=0.7)),
        PipelineSpec(retriever=RetrieverSpec(mode="hybrid", candidate_pool=80)),
        PipelineSpec(query=QuerySpec(mode="rewrite")),
        PipelineSpec(reranker=RerankerSpec(provider="fake", model="fake", top_n=3)),
    ]
    hashes = {v.spec_hash for v in variants} | {base.spec_hash}
    assert len(hashes) == len(variants) + 1
    for v in variants:
        assert v.chunk_config_hash == base.chunk_config_hash
        assert v.parser_config_hash == base.parser_config_hash
        assert PipelineSpec.model_validate(v.canonical()) == v  # survives storage
