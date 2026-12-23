"""Retrieval metrics against gold evidence stored as quoted passages.

Gold evidence is `(document, passage)`, never a chunk id, so the same eval set
scores any parser and chunker. A retrieved chunk *hits* an evidence item when
it comes from the same document and holds enough of the passage:

    score = sum over passage tokens of min(count in passage, count in chunk)
            / number of passage tokens

Tokens come from the eval generator's normaliser (NFC, casefolded, words of
letters, digits and their combining marks; character bigrams for scripts
written without spaces). Function words are left out of the count, so a chunk
cannot hit on "the", "of" and "and". The count is a multiset: a passage that
says a word twice needs it twice. Order is ignored, which is what lets
differently parsed text match.

Hyphens inside a word are read both ways. One parser keeps "well-\\nknown" as
it was printed, another rejoins it to "wellknown" or "well-known", and nothing
here can tell a line-broken word ("infor-\\nmation") from a compound. So each
side is tokenised twice, with such hyphens as a break ("well", "known") and as
a join ("wellknown"); a chunk offers both forms, and a passage matches in
whichever form does better. "well-known", "well-\\nknown" and "wellknown" all
match one another, and "2019" is still found in "2019-2020".

A chunk hits when `score >= threshold` (0.5 by default: the chunk holds at
least half of the passage). Two cases follow from that:

* A passage split across two neighbouring chunks is hit by whichever chunk
  holds at least half of it; with chunk overlap that is often both. When the
  split leaves each side just under half, no single chunk hits and `recall@k`
  stays 0 for it. `coverage@k` reports that case separately: the evidence
  counts as covered when chunks among the top k that are *adjacent in the
  document*, read as one stretch of text, hold at least `COVERAGE_THRESHOLD`
  of the passage. Adjacent means consecutive `Retrieved.ordinal` values in the
  same document; text the chunks share through overlap is counted once (from
  `char_start`/`char_end` when given, else by finding the repeated text).
  Words scattered over unrelated chunks earn nothing. A chunk with no
  `ordinal` cannot be placed, so it only counts through its own hits: without
  ordinals `coverage@k` equals `recall@k`.
* A short passage ("every Tuesday", "ZX-4417": `SHORT_PASSAGE_TOKENS` content
  tokens or fewer) is a quote, not a region. Half of two words is one word,
  which would hit by accident, so a short passage hits only when its whole
  token sequence appears in the chunk in order; its score is 1.0 or 0.0 and
  the threshold does not apply. The same rule holds for coverage: the sequence
  must appear in order in the joined text of adjacent chunks. For this check a
  spaceless script is compared character by character, so a passage of a
  single CJK character is found wherever that character occurs.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from omni_rag.evalsets.generate import IS_SPACELESS, SCRIPT_RUN, STOPWORDS, words

DEFAULT_MATCH_THRESHOLD = 0.5
COVERAGE_THRESHOLD = 0.8
SHORT_PASSAGE_TOKENS = 5
DEFAULT_THRESHOLD_CANDIDATES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# Function words too short for the generator's stopword list (it drops every
# word under three letters, which here would also drop "42" and "ZX").
_SHORT_FUNCTION_WORDS = frozenset(
    "a an of to in on at by is it be as or if so we he me my no do up us am".split()
)
# A hyphen between two word characters, with or without a line break after it.
_WORD_HYPHEN = re.compile(r"(?<=\w)[-\u2010\u2011](?:[ \t]*\r?\n\s*)?(?=\w)")
# A soft hyphen only marks where a word may break: it is never a separator.
_SOFT_HYPHEN = re.compile("\u00ad(?:[ \\t]*\\r?\\n\\s*)?")
# Without offsets, text repeated at a chunk boundary counts as overlap only
# when it is at least this long; shorter repeats are coincidence.
_MIN_TEXT_OVERLAP = 8


@dataclass(frozen=True)
class Evidence:
    document_id: UUID
    passage: str
    page: int | None = None


@dataclass(frozen=True)
class Retrieved:
    chunk_id: UUID
    document_id: UUID
    text: str
    # Position in the document, for `coverage@k`. `ordinal` is the chunk's index
    # within its document; the offsets say where `text` sits in the parsed text.
    ordinal: int | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True)
class ThresholdRow:
    threshold: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


@dataclass(frozen=True)
class ThresholdReport:
    best: float
    rows: list[ThresholdRow]


def _tokens(text: str, *, joined: bool = False, unigrams: bool = False) -> list[str]:
    """Tokens of `text` in order. `joined` reads a hyphen inside a word as a
    join instead of a break; `unigrams` emits spaceless scripts one character
    at a time instead of as bigrams."""
    text = _WORD_HYPHEN.sub("" if joined else " ", _SOFT_HYPHEN.sub("", text))
    tokens: list[str] = []
    for word in words(text):
        for run in SCRIPT_RUN.findall(word):
            if not IS_SPACELESS.match(run):
                tokens.append(run)
            elif unigrams:
                tokens.extend(run)
            else:
                tokens.extend(run[i : i + 2] for i in range(max(len(run) - 1, 1)))
    return tokens


def match_tokens(text: str) -> list[str]:
    """Every token of `text`, in order: words (a hyphenated word as its parts),
    or bigrams for spaceless scripts."""
    return _tokens(text)


def _is_content(token: str) -> bool:
    return token not in STOPWORDS and token not in _SHORT_FUNCTION_WORDS


def _contains_sequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    first = needle[0]
    return any(
        haystack[i] == first and list(haystack[i : i + n]) == list(needle)
        for i in range(len(haystack) - n + 1)
    )


def _forms(text: str, *, unigrams: bool = False) -> list[list[str]]:
    """The token list with word hyphens as breaks and, when it differs, as joins."""
    split = _tokens(text, unigrams=unigrams)
    if not (_WORD_HYPHEN.search(text) or _SOFT_HYPHEN.search(text)):
        return [split]
    joined = _tokens(text, joined=True, unigrams=unigrams)
    return [split] if joined == split else [split, joined]


class _Chunk:
    """A stretch of retrieved text, tokenised once."""

    def __init__(self, text: str) -> None:
        counts: Counter[str] = Counter()
        for form in _forms(text):
            counts |= Counter(form)  # a hyphenated word is present in both forms
        self.counts = counts
        self.sequences = _forms(text, unigrams=True)


class _Passage:
    """An evidence passage, tokenised once."""

    def __init__(self, passage: str) -> None:
        forms = _forms(passage)
        self.tokens = forms[0]
        self.variants = [Counter(t for t in form if _is_content(t)) for form in forms]
        self.n_content = sum(self.variants[0].values())
        self.short = self.n_content <= SHORT_PASSAGE_TOKENS
        self.sequences = _forms(passage, unigrams=True)

    def score(self, chunk: _Chunk) -> float:
        if not self.tokens:
            return 0.0
        if self.short:
            found = any(
                _contains_sequence(haystack, needle)
                for needle in self.sequences
                for haystack in chunk.sequences
            )
            return 1.0 if found else 0.0
        return self.contained(chunk.counts)

    def contained(self, counts: Counter[str]) -> float:
        """Share of the passage's content tokens present in `counts` (multiset),
        in whichever reading of its hyphens fits better."""
        best = 0.0
        for need in self.variants:
            total = sum(need.values())
            if total:
                best = max(best, sum(min(n, counts[t]) for t, n in need.items()) / total)
        return best

    def covered_by(self, chunk: _Chunk) -> bool:
        """Whether a stretch of adjacent chunks, read as one text, holds the passage."""
        if self.short:
            return self.score(chunk) == 1.0
        return self.contained(chunk.counts) >= COVERAGE_THRESHOLD


def _join_adjacent(run: Sequence[Retrieved]) -> str:
    """Text of consecutive chunks as one stretch, with their overlap kept once."""
    text = run[0].text
    end = run[0].char_end
    for chunk in run[1:]:
        if end is not None and chunk.char_start is not None and chunk.char_end is not None:
            overlap = end - chunk.char_start
            # A gap between chunks is whitespace the chunker trimmed.
            text += chunk.text[overlap:] if overlap >= 0 else " " + chunk.text
            end = max(end, chunk.char_end)
            continue
        end = None
        limit = min(len(text), len(chunk.text))
        shared = next(
            (n for n in range(limit, _MIN_TEXT_OVERLAP - 1, -1) if text.endswith(chunk.text[:n])),
            0,
        )
        text += chunk.text[shared:] if shared else " " + chunk.text
    return text


def _adjacent_runs(retrieved: Sequence[Retrieved], k: int, document_id: UUID) -> list[list[int]]:
    """Indices of the top-k chunks of one document, grouped into stretches of
    two or more consecutive ordinals. Chunks without an ordinal are left out."""
    placed: dict[int, int] = {}
    for i, chunk in enumerate(retrieved[:k]):
        if chunk.document_id == document_id and chunk.ordinal is not None:
            placed.setdefault(chunk.ordinal, i)
    runs: list[list[int]] = []
    current: list[int] = []
    previous: int | None = None
    for ordinal in sorted(placed):
        if previous is not None and ordinal != previous + 1:
            runs.append(current)
            current = []
        current.append(placed[ordinal])
        previous = ordinal
    runs.append(current)
    return [run for run in runs if len(run) >= 2]


def match_score(evidence: Evidence, retrieved: Retrieved) -> float:
    """How much of the evidence passage the chunk holds, 0.0 to 1.0. See the module docstring."""
    if evidence.document_id != retrieved.document_id:
        return 0.0
    return _Passage(evidence.passage).score(_Chunk(retrieved.text))


def _score_matrix(
    evidence: Sequence[Evidence], retrieved: Sequence[Retrieved]
) -> tuple[list[_Passage], list[list[float]]]:
    passages = [_Passage(e.passage) for e in evidence]
    chunks = [_Chunk(r.text) for r in retrieved]
    scores = [
        [
            passages[j].score(chunks[i]) if evidence[j].document_id == chunk.document_id else 0.0
            for j in range(len(evidence))
        ]
        for i, chunk in enumerate(retrieved)
    ]
    return passages, scores


def evidence_hits(
    evidence: Sequence[Evidence],
    retrieved: Sequence[Retrieved],
    *,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> list[list[int]]:
    """One entry per retrieved rank: the indices of the evidence items that chunk hits."""
    _, scores = _score_matrix(evidence, retrieved)
    return [[j for j, s in enumerate(row) if s > 0.0 and s >= threshold] for row in scores]


def retrieval_scores(
    evidence: Sequence[Evidence],
    retrieved: Sequence[Retrieved],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    max_k: int | None = None,
) -> dict[str, float]:
    """Metrics for one case. `{}` when the case has no evidence (nothing to find).

    * `recall@k`: share of evidence items hit by at least one of the top k chunks.
    * `hit@k`: 1.0 when any evidence item is hit in the top k.
    * `coverage@k`: share of evidence items that are hit, or held by adjacent
      chunks among the top k read as one text (a passage split at a chunk
      boundary counts here). Needs `Retrieved.ordinal`; see the module docstring.
    * `ndcg@k`: each evidence item earns gain once, at the first rank that hits
      it. The ideal ranking finds one item per rank from the top, and the
      value is capped at 1.0 (one chunk can hold two items).
    * `mrr`: reciprocal rank of the first chunk that hits anything, over the
      whole list; 0.0 when none does.

    `max_k` is the most chunks the config could have supplied (its `top_k`, or
    the reranker's `top_n`). The @k keys for any larger k are left out: with
    five chunks on offer, "recall@10" would only be recall@5 under another name.
    """
    if not evidence:
        return {}
    if any(k < 1 for k in ks):
        raise ValueError("every k must be at least 1")
    if max_k is not None:
        ks = [k for k in ks if k <= max_k]
    passages, score_rows = _score_matrix(evidence, retrieved)
    hits = [[j for j, s in enumerate(row) if s > 0.0 and s >= threshold] for row in score_rows]
    n = len(evidence)

    first_hit_rank: dict[int, int] = {}  # evidence index -> 1-based rank that first hits it
    for rank, row in enumerate(hits, start=1):
        for j in row:
            first_hit_rank.setdefault(j, rank)

    joined: dict[tuple[int, ...], _Chunk] = {}  # adjacent chunks read as one text

    def stretch(run: list[int]) -> _Chunk:
        key = tuple(run)
        if key not in joined:
            joined[key] = _Chunk(_join_adjacent([retrieved[i] for i in run]))
        return joined[key]

    out: dict[str, float] = {}
    for k in ks:
        found = sum(1 for rank in first_hit_rank.values() if rank <= k)
        out[f"recall@{k}"] = found / n
        out[f"hit@{k}"] = 1.0 if found else 0.0

        dcg = sum(1.0 / math.log2(rank + 1) for rank in first_hit_rank.values() if rank <= k)
        ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(n, k) + 1))
        out[f"ndcg@{k}"] = min(dcg / ideal, 1.0)

        covered = 0
        for j, item in enumerate(evidence):
            if first_hit_rank.get(j, k + 1) <= k:
                covered += 1
            elif any(
                passages[j].covered_by(stretch(run))
                for run in _adjacent_runs(retrieved, k, item.document_id)
            ):
                covered += 1
        out[f"coverage@{k}"] = covered / n

    first = min(first_hit_rank.values(), default=0)
    out["mrr"] = 1.0 / first if first else 0.0
    return out


def tune_threshold(
    labelled: Sequence[tuple[Evidence, Retrieved, bool]],
    *,
    candidates: Sequence[float] = DEFAULT_THRESHOLD_CANDIDATES,
) -> ThresholdReport:
    """Precision, recall and F1 of the matcher at each candidate threshold,
    against hand-checked `(evidence, chunk, is_hit)` triples.

    `best` has the highest F1; ties go to the candidate nearest 0.5, then the
    lower one. Short passages score 1.0 or 0.0, so they do not move with the
    threshold: they show how often the quote rule itself is right.
    """
    if not candidates:
        raise ValueError("at least one candidate threshold is needed")
    scored = [(match_score(e, r), bool(label)) for e, r, label in labelled]
    rows: list[ThresholdRow] = []
    for threshold in candidates:
        tp = sum(1 for s, label in scored if label and s > 0.0 and s >= threshold)
        fp = sum(1 for s, label in scored if not label and s > 0.0 and s >= threshold)
        fn = sum(1 for s, label in scored if label and not (s > 0.0 and s >= threshold))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(ThresholdRow(threshold, precision, recall, f1, tp, fp, fn))
    best = min(rows, key=lambda r: (-r.f1, abs(r.threshold - 0.5), r.threshold))
    return ThresholdReport(best=best.threshold, rows=rows)
