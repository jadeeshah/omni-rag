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


def ch(
    text: str,
    doc: UUID = DOC,
    *,
    ordinal: int | None = None,
    start: int | None = None,
) -> Retrieved:
    return Retrieved(
        chunk_id=uuid4(),
        document_id=doc,
        text=text,
        ordinal=ordinal,
        char_start=start,
        char_end=None if start is None else start + len(text),
    )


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
    assert match_tokens("exam-\nple state-of-the-art") == [
        "exam",
        "ple",
        "state",
        "of",
        "the",
        "art",
    ]


HYPHEN_FORMS = ["well-known", "well-\nknown", "wellknown", "well\u2010known", "well\u00adknown"]


@pytest.mark.parametrize("in_passage", HYPHEN_FORMS)
@pytest.mark.parametrize("in_chunk", HYPHEN_FORMS)
def test_a_hyphenated_word_matches_however_each_side_wrote_it(in_passage, in_chunk):
    # Long passage: the word is one of several, and the passage must still score 1.0.
    rest = "failure mode of the primary storage controller during scheduled maintenance"
    long_passage = f"This is a {in_passage} {rest}"
    long_chunk = f"Note. This is a {in_chunk} {rest} windows."
    assert match_score(ev(long_passage), ch(long_chunk)) == 1.0
    # Short passage: the quote rule, where the word is most of the quote.
    assert match_score(ev(f"a {in_passage} issue"), ch(f"It is a {in_chunk} issue today.")) == 1.0


def test_hyphen_handling_does_not_invent_matches():
    assert match_score(ev("well-known"), ch("It is well understood and known to all.")) == 0.0
    assert match_score(ev("wellknown"), ch("The well is known to be dry.")) == 0.0
    # A number inside a range is still found, and so is the range itself.
    assert match_score(ev("2019"), ch("Revenue for 2019-2020 rose.")) == 1.0
    assert match_score(ev("2019-2020"), ch("Revenue for 2019-\n2020 rose.")) == 1.0
    assert match_score(ev("2019-2020"), ch("Revenue for 2019 rose; 2020 fell.")) == 0.0
    # The hyphenated word is not counted twice because the chunk offers two forms of it.
    twice = "well-known well-known alpha bravo charlie delta echo foxtrot"
    once = ch("well-known alpha bravo charlie delta echo foxtrot")
    # Split reading: 8 of 10 tokens. Joined reading: 7 of 8. Never the full 1.0.
    assert match_score(ev(twice), once) == pytest.approx(7 / 8)


@pytest.mark.parametrize(
    ("passage", "chunk", "hit"),
    [
        ("京", "总部设在东京。", True),
        ("京", "总部设在上海。", False),
        ("东", "Head office: 东京 (Tokyo).", True),
        ("ก", "สวัสดีครับ ก็ได้", True),
        ("東京都", "本社は東京都にあります。", True),
        ("東京都", "東京と京都に支社があります。", False),
    ],
)
def test_a_passage_shorter_than_one_bigram_is_matched_by_its_characters(passage, chunk, hit):
    assert match_score(ev(passage), ch(chunk)) == (1.0 if hit else 0.0)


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


TEN = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"


def test_coverage_credits_a_passage_split_so_that_no_single_chunk_holds_half():
    parts = [
        ch("alpha bravo charlie delta", ordinal=4),
        ch("echo foxtrot golf", ordinal=5),
        ch("hotel india juliet", ordinal=6),
    ]
    scores = retrieval_scores([ev(TEN)], parts, ks=(1, 2, 3))
    assert scores["recall@3"] == 0.0 and scores["hit@3"] == 0.0 and scores["mrr"] == 0.0
    assert scores["coverage@1"] == 0.0
    assert scores["coverage@2"] == 0.0  # 7 of 10 tokens is under the coverage bar
    assert 0.7 < COVERAGE_THRESHOLD and scores["coverage@3"] == 1.0
    # Rank order does not matter, only position in the document.
    shuffled = [parts[2], parts[0], parts[1]]
    assert retrieval_scores([ev(TEN)], shuffled, ks=(3,))["coverage@3"] == 1.0
    # Chunks of another document do not count.
    elsewhere = [
        parts[0],
        ch("echo foxtrot golf", OTHER, ordinal=5),
        ch("hotel india juliet", OTHER, ordinal=6),
    ]
    assert retrieval_scores([ev(TEN)], elsewhere, ks=(3,))["coverage@3"] == 0.0


def test_coverage_ignores_words_scattered_over_chunks_that_are_not_adjacent():
    # The same three pieces, far apart in the document: coincidence, not a split passage.
    apart = [
        ch("alpha bravo charlie delta", ordinal=2),
        ch("echo foxtrot golf", ordinal=9),
        ch("hotel india juliet", ordinal=30),
    ]
    assert retrieval_scores([ev(TEN)], apart, ks=(3,))["coverage@3"] == 0.0
    # Two of them adjacent hold 7 of 10; the third, elsewhere, must not top it up.
    mixed = [
        ch("alpha bravo charlie delta", ordinal=4),
        ch("echo foxtrot golf", ordinal=5),
        ch("hotel india juliet", ordinal=30),
    ]
    assert retrieval_scores([ev(TEN)], mixed, ks=(3,))["coverage@3"] == 0.0


def test_coverage_of_a_short_passage_needs_the_quote_across_adjacent_chunks():
    # The reviewer's case: both words retrieved, in unrelated chunks.
    scattered = [
        ch("Backups run every night at two.", ordinal=1),
        ch("The restore drill is held on Tuesday.", ordinal=7),
    ]
    scores = retrieval_scores([ev("every Tuesday")], scattered, ks=(2,))
    assert scores["recall@2"] == 0.0 and scores["coverage@2"] == 0.0
    # Adjacent, but the words are not next to each other across the join.
    adjacent_not_quote = [
        ch("Backups run every night at two.", ordinal=1),
        ch("The restore drill is held on Tuesday.", ordinal=2),
    ]
    assert retrieval_scores([ev("every Tuesday")], adjacent_not_quote, ks=(2,))["coverage@2"] == 0.0
    # Split exactly at the chunk boundary: covered, whichever chunk ranked first.
    split = [
        ch("Tuesday at ten in the morning.", ordinal=3),
        ch("The oncall engineer rotates every", ordinal=2),
    ]
    scores = retrieval_scores([ev("every Tuesday")], split, ks=(1, 2))
    assert scores["recall@2"] == 0.0
    assert scores["coverage@1"] == 0.0 and scores["coverage@2"] == 1.0


def test_coverage_counts_overlapping_text_of_adjacent_chunks_once():
    doc_text = "The oncall engineer rotates every Tuesday at ten in the morning."
    # With offsets: chunks overlap by "rotates every", and the second starts mid-word.
    cut = doc_text.index("sday")
    left = ch(doc_text[: doc_text.index("sday")], ordinal=0, start=0)
    right = ch(doc_text[cut - 3 :], ordinal=1, start=cut - 3)
    assert match_score(ev("every Tuesday"), left) == 0.0
    assert match_score(ev("every Tuesday"), right) == 0.0
    assert retrieval_scores([ev("every Tuesday")], [left, right], ks=(2,))["coverage@2"] == 1.0
    # Without offsets the repeated text is found and dropped.
    a = ch("Pages go to the oncall engineer, who rotates every", ordinal=0)
    b = ch("the oncall engineer, who rotates every Tuesday at ten.", ordinal=1)
    quote = "who rotates every Tuesday"
    assert match_score(ev(quote), a) == 0.0 and match_score(ev(quote), b) == 1.0
    # A passage needing a word twice does not get it from the overlap being read twice.
    passage = "oncall engineer rotates every Tuesday and another engineer rotates every Friday too"
    left = ch("alpha oncall engineer rotates every", ordinal=0)
    right = ch("engineer rotates every Tuesday", ordinal=1)
    scores = retrieval_scores([ev(passage)], [left, right], ks=(2,))
    assert scores["coverage@2"] == 0.0  # 5 of 9 content tokens once the overlap is merged


def test_without_ordinals_coverage_equals_recall():
    parts = [ch("alpha bravo charlie delta"), ch("echo foxtrot golf"), ch("hotel india juliet")]
    scores = retrieval_scores([ev(TEN), ev("hotel india")], parts, ks=(3,))
    assert scores["recall@3"] == 0.5 and scores["coverage@3"] == 0.5
    split = [ch("The oncall engineer rotates every"), ch("Tuesday at ten in the morning.")]
    assert retrieval_scores([ev("every Tuesday")], split, ks=(2,))["coverage@2"] == 0.0
    # One placed chunk beside an unplaced one is not a stretch either.
    half = [ch("The oncall engineer rotates every", ordinal=2), ch("Tuesday at ten.")]
    assert retrieval_scores([ev("every Tuesday")], half, ks=(2,))["coverage@2"] == 0.0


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
    # Ten chunks, so every @k below has k chunks to look at.
    # Evidence A is first hit at rank 2, B at rank 7; rank 3 repeats A.
    retrieved = [ch(MISS), ch(A), ch(A + " again"), ch(MISS), ch(MISS), ch(MISS), ch(B)]
    retrieved += [ch(MISS), ch(MISS), ch(MISS)]
    scores = retrieval_scores([ev(A), ev(B)], retrieved, ks=(1, 3, 5, 10))
    assert scores["recall@1"] == 0.0 and scores["hit@1"] == 0.0
    assert scores["recall@3"] == 0.5 and scores["hit@3"] == 1.0
    assert scores["recall@5"] == 0.5 and scores["hit@5"] == 1.0
    assert scores["recall@10"] == 1.0 and scores["hit@10"] == 1.0
    assert scores["mrr"] == pytest.approx(1 / 2)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    # The repeat of A at rank 3 earns nothing: each evidence item counts once.
    assert scores["ndcg@1"] == 0.0
    assert scores["ndcg@3"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert scores["ndcg@5"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert scores["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(8)) / ideal)
    assert scores["coverage@5"] == 0.5 and scores["coverage@10"] == 1.0
    assert set(scores) == {
        f"{name}@{k}" for name in ("recall", "hit", "ndcg", "coverage") for k in (1, 3, 5, 10)
    } | {"mrr"}


def test_max_k_leaves_out_every_k_the_config_could_not_supply():
    # A config that passes 5 chunks to the model: @10 would be @5 under another name.
    retrieved = [ch(MISS), ch(A), ch(MISS), ch(B), ch(MISS)]
    scores = retrieval_scores([ev(A), ev(B)], retrieved, ks=(1, 3, 5, 10), max_k=5)
    assert set(scores) == {
        f"{name}@{k}" for name in ("recall", "hit", "ndcg", "coverage") for k in (1, 3, 5)
    } | {"mrr"}
    assert scores["recall@5"] == 1.0 and scores["recall@3"] == 0.5
    # Nothing is capped or renamed: the kept keys equal the unrestricted ones.
    unrestricted = retrieval_scores([ev(A), ev(B)], retrieved, ks=(1, 3, 5, 10))
    assert {k: v for k, v in unrestricted.items() if k in scores} == scores
    assert unrestricted["recall@10"] == unrestricted["recall@5"]  # the number max_k withholds
    # Every k too large leaves only the rank-free metric; None changes nothing.
    assert retrieval_scores([ev(A)], retrieved, ks=(10, 20), max_k=5) == {"mrr": 0.5}
    assert retrieval_scores([ev(A), ev(B)], retrieved, ks=(1, 3, 5, 10), max_k=None) == unrestricted
    assert retrieval_scores([], retrieved, max_k=5) == {}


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
