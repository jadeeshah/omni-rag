"""Hybrid retrieval: reciprocal rank fusion of the vector and keyword lists."""

from uuid import UUID

import pytest
from test_retrieval import make_spec, seed_chunks

from omni_rag.config_spec import RetrieverSpec, VectorStoreSpec
from omni_rag.embedders import FakeEmbedder
from omni_rag.retrieval import RRF_K, retrieve, rrf_fuse
from omni_rag.vectorstores import get_vector_store

A, B, C, D = (UUID(int=i) for i in (1, 2, 3, 4))


def test_rrf_matches_hand_computed_scores():
    vector = [(A, 0.9), (B, 0.8), (C, 0.7)]
    keyword = [(C, 3.2), (A, 1.1), (D, 0.4)]
    fused = rrf_fuse(vector, keyword, alpha=0.5)

    expected = {
        A: (0.5 / 61 + 0.5 / 62, 1, 2),
        C: (0.5 / 63 + 0.5 / 61, 3, 1),
        B: (0.5 / 62, 2, None),
        D: (0.5 / 63, None, 3),
    }
    assert [item[0] for item in fused] == [A, C, B, D]
    for chunk_id, score, v_rank, k_rank in fused:
        want_score, want_v, want_k = expected[chunk_id]
        assert score == pytest.approx(want_score, rel=1e-12)
        assert (v_rank, k_rank) == (want_v, want_k)
    assert RRF_K == 60


def test_rrf_alpha_weights_the_two_lists():
    vector = [(A, 0.9), (B, 0.8)]
    keyword = [(B, 2.0), (C, 1.0)]

    # alpha 1.0 = vector only: keyword-only chunks drop out, order is the vector order.
    only_vector = rrf_fuse(vector, keyword, alpha=1.0)
    assert [(i, v, k) for i, _, v, k in only_vector] == [(A, 1, None), (B, 2, 1)]
    assert only_vector[0][1] == pytest.approx(1 / 61)

    # alpha 0.0 = keyword only.
    only_keyword = rrf_fuse(vector, keyword, alpha=0.0)
    assert [(i, v, k) for i, _, v, k in only_keyword] == [(B, 2, 1), (C, None, 2)]
    assert only_keyword[1][1] == pytest.approx(1 / 62)

    # B is in both lists, so it leads either way; alpha decides who follows.
    assert [i for i, *_ in rrf_fuse(vector, keyword, alpha=0.8)] == [B, A, C]
    assert [i for i, *_ in rrf_fuse(vector, keyword, alpha=0.2)] == [B, C, A]
    weighted = dict((i, s) for i, s, _, _ in rrf_fuse(vector, keyword, alpha=0.8))
    assert weighted[B] == pytest.approx(0.8 / 62 + 0.2 / 61)


def test_rrf_ties_break_by_chunk_id_and_empty_lists_are_fine():
    # Same rank in one list each, equal weights: identical scores.
    fused = rrf_fuse([(B, 0.5)], [(A, 0.5)], alpha=0.5)
    assert [i for i, *_ in fused] == [A, B]
    assert fused[0][1] == fused[1][1]
    assert rrf_fuse([], [], alpha=0.5) == []
    assert [i for i, *_ in rrf_fuse([], [(A, 1.0)], alpha=0.5)] == [A]
    assert [i for i, *_ in rrf_fuse([(A, 1.0)], [], alpha=0.5)] == [A]


# The question is mostly common words. The bag-of-words vector search ranks the
# chunks that repeat those words above the one chunk holding the identifier;
# full-text search drops the common words and is left with the identifier alone.
TEXTS = [
    "What is it that we have when there is this and that on the other one?",
    "It is what we have when there is that, and this is what there is.",
    "When there is that, we have this; it is what it is on the other.",
    "ZX-4471: coolant pump failure. Replace the impeller.",
    "Quarterly revenue grew twelve percent on cloud sales.",
]
QUESTION = "What is it that we have when there is ZX-4471 on this one?"


async def _run(pool, workspace_id, spec, question=QUESTION):
    vector = (await FakeEmbedder(spec.embedder.model).embed([question])).vectors[0]
    store = get_vector_store(spec.vector_store, pool=pool)
    return await retrieve(pool, workspace_id, spec, store, vector, query_text=question)


@pytest.mark.parametrize("store_name", ["pgvector", "qdrant"])
async def test_hybrid_finds_the_identifier_that_vector_search_misses(
    pool, workspace, qdrant_memory, store_name
):
    def spec(mode, **kw):
        return make_spec(
            vector_store=VectorStoreSpec(name=store_name),
            retriever=RetrieverSpec(mode=mode, top_k=2, **kw),
        )

    ids = await seed_chunks(pool, workspace.id, spec("vector"), TEXTS)
    target = ids[3]

    vector_hits = await _run(pool, workspace.id, spec("vector"))
    assert target not in [h.chunk_id for h in vector_hits]

    keyword_hits = await _run(pool, workspace.id, spec("keyword"))
    assert target in [h.chunk_id for h in keyword_hits]

    # Leaning on keywords, hybrid surfaces it within the same top_k.
    hybrid_hits = await _run(pool, workspace.id, spec("hybrid", alpha=0.2))
    assert len(hybrid_hits) == 2
    found = {h.chunk_id: h for h in hybrid_hits}
    assert target in found
    assert found[target].keyword_rank is not None
    assert found[target].vector_rank is not None and found[target].vector_rank > 2
    assert [h.score for h in hybrid_hits] == sorted((h.score for h in hybrid_hits), reverse=True)
    for h in hybrid_hits:  # the fused score is exactly the documented formula
        want = (0.2 / (60 + h.vector_rank) if h.vector_rank else 0.0) + (
            0.8 / (60 + h.keyword_rank) if h.keyword_rank else 0.0
        )
        assert h.score == pytest.approx(want)

    # Same inputs, same order.
    again = await _run(pool, workspace.id, spec("hybrid", alpha=0.2))
    assert [h.chunk_id for h in again] == [h.chunk_id for h in hybrid_hits]


async def test_hybrid_alpha_extremes_match_the_single_mode_orders(pool, workspace):
    base = make_spec(retriever=RetrieverSpec(mode="vector", top_k=3))
    await seed_chunks(pool, workspace.id, base, TEXTS)

    def order(hits):
        return [h.chunk_id for h in hits]

    vector = await _run(pool, workspace.id, base)
    keyword = await _run(
        pool, workspace.id, make_spec(retriever=RetrieverSpec(mode="keyword", top_k=3))
    )
    all_vector = await _run(
        pool, workspace.id, make_spec(retriever=RetrieverSpec(mode="hybrid", top_k=3, alpha=1.0))
    )
    all_keyword = await _run(
        pool, workspace.id, make_spec(retriever=RetrieverSpec(mode="hybrid", top_k=3, alpha=0.0))
    )
    assert order(all_vector) == order(vector)
    assert order(all_keyword) == order(keyword)


class _RecordingStore:
    name = "recording"

    def __init__(self):
        self.asked: list[int] = []

    async def search(self, workspace_id, model_key, query_vector, *, chunk_config_hash, top_k):
        self.asked.append(top_k)
        return []


async def test_hybrid_fetches_a_candidate_pool_never_smaller_than_top_k(pool, workspace):
    store = _RecordingStore()
    for top_k, pool_size, expected in [(5, 50, 50), (5, 3, 5), (100, 20, 100)]:
        spec = make_spec(
            retriever=RetrieverSpec(mode="hybrid", top_k=top_k, candidate_pool=pool_size)
        )
        await retrieve(pool, workspace.id, spec, store, [0.0] * 64, query_text="battery")
        assert store.asked[-1] == expected


async def test_hybrid_is_isolated_by_workspace(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    spec = make_spec(retriever=RetrieverSpec(mode="hybrid", top_k=5))
    mine = await seed_chunks(pool, a.id, spec, ["battery warranty for workspace a"])
    await seed_chunks(pool, b.id, spec, ["battery warranty for workspace b"])
    hits = await _run(pool, a.id, spec, "battery warranty")
    assert [h.chunk_id for h in hits] == mine
    assert (hits[0].vector_rank, hits[0].keyword_rank) == (1, 1)
