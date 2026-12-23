"""Evidence matching and retrieval metrics. No database: these are pure functions."""

import math
from uuid import UUID, uuid4

import pytest

from omni_rag.evals.metrics import (
    COVERAGE_THRESHOLD,
    Evidence,
    Retrieved,
    evidence_hits,
    match_score,
    match_tokens,
    retrieval_scores,
    tune_threshold,
)

DOC, OTHER = uuid4(), uuid4()

PASSAGE = (
    "Database backups run every night at two in the morning and are copied to a second"
    " region, where they are kept for thirty five days before deletion."
)
FIRST_HALF = "Database backups run every night at two in the morning and are copied"
SECOND_HALF = "to a second region, where they are kept for thirty five days before deletion."


def ev(passage: str, doc: UUID = DOC) -> Evidence:
    return Evidence(document_id=doc, passage=passage)


def ch(text: str, doc: UUID = DOC) -> Retrieved:
    return Retrieved(chunk_id=uuid4(), document_id=doc, text=text)


# --- matching ------------------------------------------------------------------


def test_chunk_holding_the_passage_scores_one_and_an_unrelated_chunk_zero():
    assert match_score(ev(PASSAGE), ch("Intro. " + PASSAGE + " More text follows.")) == 1.0
    assert match_score(ev(PASSAGE), ch("The oncall engineer rotates on Tuesdays.")) == 0.0
    assert match_score(ev(PASSAGE), ch("The oncall engineer rotates every Tuesday.")) < 0.1


def test_chunk_from_another_document_never_hits_even_with_identical_text():
    assert match_score(ev(PASSAGE), ch(PASSAGE, OTHER)) == 0.0
    assert evidence_hits([ev(PASSAGE)], [ch(PASSAGE, OTHER)]) == [[]]


def test_score_is_the_share_of_passage_content_tokens_the_chunk_holds():
    passage = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    assert match_score(ev(passage), ch("alpha bravo charlie delta")) == pytest.approx(0.4)
    assert match_score(ev(passage), ch("juliet india hotel golf foxtrot echo")) == pytest.approx(
        0.6
    )


def test_repeated_tokens_are_counted_as_a_multiset():
    passage = "pump pump pump valve valve sensor gauge motor"  # 8 content tokens
    one_pump = ch("pump valve sensor gauge motor")
    assert match_score(ev(passage), one_pump) == pytest.approx(5 / 8)
    all_of_them = ch("motor gauge sensor valve valve pump pump pump pump")
    assert match_score(ev(passage), all_of_them) == 1.0


def test_function_words_alone_cannot_make_a_hit():
    passage = "The quarterly restore drill is carried out by the platform team on the first Friday"
    filler = ch("It is on the list of the things that are to be done by the end of the day and")
    assert match_score(ev(passage), filler) == 0.0
    assert evidence_hits([ev(passage)], [filler]) == [[]]


def test_parser_differences_in_whitespace_case_and_hyphenation_still_match():
    passage = "Production database access is granted for eight hours through the access portal"
    other_parser = ch(
        "PRODUCTION   data-\nbase access is\ngranted for eight hours\t"
        "through the access por-\n  tal."
    )
    assert match_score(ev(passage), other_parser) == 1.0
    assert match_tokens("exam-\nple state-of-the-art") == ["example", "state", "of", "the", "art"]


def test_composed_and_decomposed_accents_match():
    nfc = (
        "Les sauvegardes sont conserv\u00e9es trente-cinq jours"
        " dans une r\u00e9gion s\u00e9par\u00e9e"
    )
    nfd = (
        "Les sauvegardes sont conserve\u0301es trente-cinq jours"
        " dans une re\u0301gion se\u0301pare\u0301e"
    )
    assert match_score(ev(nfc), ch(nfd)) == 1.0


def test_spaceless_scripts_match_by_character_bigrams():
    passage = "数据库备份每天凌晨两点运行并保留三十五天"
    assert match_score(ev(passage), ch("根据规定，" + passage + "。")) == 1.0
    assert match_score(ev(passage), ch("值班工程师每周二轮换一次并需在十五分钟内确认")) < 0.5


@pytest.mark.parametrize(
    ("passage", "chunk", "hit"),
    [
        ("every Tuesday", "The oncall engineer rotates every Tuesday at ten.", True),
        ("every Tuesday", "Backups run every night. The drill is on Tuesday.", False),
        ("every Tuesday", "It happens every week.", False),
        ("ZX-4417", "The rollback is under error code ZX-4417 in the runbook.", True),
        ("ZX-4417", "The rollback is under error code ZX-4418 in the runbook.", False),
        ("error code ZX-4417", "An error code is shown when the deploy fails.", False),
        ("at two in", "Backups run at two in the morning.", True),
        ("at two in", "Two engineers are in the room at noon.", False),
        ("42%", "Uptime rose by 42% over the year.", True),
        ("东京", "总部设在东京。", True),
    ],
)
def test_short_passages_hit_only_as_a_whole_quote(passage, chunk, hit):
    assert match_score(ev(passage), ch(chunk)) == (1.0 if hit else 0.0)
    assert evidence_hits([ev(passage)], [ch(chunk)], threshold=0.1) == [[0] if hit else []]


def test_passage_split_across_two_chunks_hits_the_chunk_holding_at_least_half():
    hits = evidence_hits([ev(PASSAGE)], [ch(FIRST_HALF), ch(SECOND_HALF)])
    assert hits[0] == [0] or hits[1] == [0]
    small = ch("kept for thirty five days before deletion.")  # well under half
    assert evidence_hits([ev(PASSAGE)], [small]) == [[]]


def test_coverage_credits_a_passage_split_so_that_no_single_chunk_holds_half():
    passage = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    parts = [ch("alpha bravo charlie delta"), ch("echo foxtrot golf"), ch("hotel india juliet")]
    scores = retrieval_scores([ev(passage)], parts, ks=(1, 2, 3))
    assert scores["recall@3"] == 0.0 and scores["hit@3"] == 0.0 and scores["mrr"] == 0.0
    assert scores["coverage@1"] == 0.0
    assert scores["coverage@2"] == 0.0  # 7 of 10 tokens is under the coverage bar
    assert 0.7 < COVERAGE_THRESHOLD and scores["coverage@3"] == 1.0
    # Chunks of another document do not count toward the union.
    elsewhere = [parts[0], ch("echo foxtrot golf", OTHER), ch("hotel india juliet", OTHER)]
    assert retrieval_scores([ev(passage)], elsewhere, ks=(3,))["coverage@3"] == 0.0


def test_evidence_hits_shape_and_threshold():
    passage = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    other = "kilo lima mike november oscar papa quebec romeo sierra tango"
    retrieved = [
        ch("nothing relevant here"),
        ch(passage + " " + other),
        ch("alpha bravo charlie delta"),
    ]
    evidence = [ev(passage), ev(other)]
    assert evidence_hits(evidence, retrieved) == [[], [0, 1], []]
    assert evidence_hits(evidence, retrieved, threshold=0.4) == [[], [0, 1], [0]]
    assert evidence_hits(evidence, []) == []
    assert evidence_hits([], retrieved) == [[], [], []]


# --- metrics -------------------------------------------------------------------

A = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
B = "kilo lima mike november oscar papa quebec romeo sierra tango"
MISS = "uniform victor whiskey xray yankee zulu"


def test_no_evidence_gives_no_metrics():
    assert retrieval_scores([], [ch(A)]) == {}


def test_metrics_against_hand_computation():
    # Evidence A is first hit at rank 2, B at rank 4; rank 3 repeats A.
    retrieved = [ch(MISS), ch(A), ch(A + " again"), ch(B), ch(MISS)]
    scores = retrieval_scores([ev(A), ev(B)], retrieved, ks=(1, 3, 5, 10))
    assert scores["recall@1"] == 0.0 and scores["hit@1"] == 0.0
    assert scores["recall@3"] == 0.5 and scores["hit@3"] == 1.0
    assert scores["recall@5"] == 1.0 and scores["recall@10"] == 1.0
    assert scores["mrr"] == pytest.approx(1 / 2)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    # The repeat of A at rank 3 earns nothing: each evidence item counts once.
    assert scores["ndcg@3"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert scores["ndcg@5"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert scores["ndcg@1"] == 0.0
    assert scores["coverage@5"] == 1.0
    assert set(scores) == {
        f"{name}@{k}" for name in ("recall", "hit", "ndcg", "coverage") for k in (1, 3, 5, 10)
    } | {"mrr"}


def test_perfect_ranking_scores_one_everywhere():
    scores = retrieval_scores([ev(A), ev(B)], [ch(A), ch(B)], ks=(2, 5))
    assert scores["recall@2"] == scores["ndcg@2"] == scores["ndcg@5"] == scores["mrr"] == 1.0


def test_one_chunk_holding_two_evidence_items_is_capped_at_one():
    scores = retrieval_scores([ev(A), ev(B)], [ch(A + " " + B)], ks=(1, 3))
    assert scores["recall@1"] == 1.0 and scores["ndcg@1"] == 1.0 and scores["ndcg@3"] == 1.0


def test_nothing_retrieved_and_nothing_relevant_score_zero():
    for retrieved in ([], [ch(MISS), ch(MISS)]):
        scores = retrieval_scores([ev(A)], retrieved, ks=(1, 5))
        assert all(v == 0.0 for v in scores.values()) and "mrr" in scores


def test_metrics_are_deterministic_and_reject_bad_k():
    retrieved = [ch(MISS), ch(A), ch(B)]
    assert retrieval_scores([ev(A), ev(B)], retrieved) == retrieval_scores(
        [ev(A), ev(B)], retrieved
    )
    with pytest.raises(ValueError):
        retrieval_scores([ev(A)], retrieved, ks=(0,))


# --- threshold tuning ----------------------------------------------------------


def test_tune_threshold_reports_precision_recall_f1_per_candidate():
    labelled = [
        (ev(A), ch(A), True),  # score 1.0
        (ev(A), ch("alpha bravo charlie delta echo foxtrot golf"), True),  # 0.7
        (ev(A), ch("alpha bravo charlie delta"), False),  # 0.4: too little, by hand
        (ev(A), ch("alpha bravo charlie delta echo"), True),  # 0.5
        (ev(A), ch(MISS), False),  # 0.0
    ]
    report = tune_threshold(labelled, candidates=(0.3, 0.5, 0.8))
    by_t = {row.threshold: row for row in report.rows}
    assert (by_t[0.3].tp, by_t[0.3].fp, by_t[0.3].fn) == (3, 1, 0)
    assert by_t[0.3].precision == pytest.approx(0.75) and by_t[0.3].recall == 1.0
    assert (by_t[0.5].tp, by_t[0.5].fp, by_t[0.5].fn) == (3, 0, 0) and by_t[0.5].f1 == 1.0
    assert (by_t[0.8].tp, by_t[0.8].fp, by_t[0.8].fn) == (1, 0, 2)
    assert by_t[0.8].recall == pytest.approx(1 / 3)
    assert report.best == 0.5


def test_tune_threshold_breaks_ties_toward_one_half_then_lower():
    labelled = [(ev(A), ch(A), True), (ev(A), ch(MISS), False)]  # every threshold is perfect
    assert tune_threshold(labelled).best == 0.5
    assert tune_threshold(labelled, candidates=(0.4, 0.6)).best == 0.4
    assert tune_threshold(labelled, candidates=(0.9, 0.7)).best == 0.7
    assert tune_threshold([], candidates=(0.5,)).rows[0].f1 == 0.0
    with pytest.raises(ValueError):
        tune_threshold(labelled, candidates=())
