"""Retrieval metrics against gold evidence stored as quoted passages.

Gold evidence is `(document, passage)`, never a chunk id, so the same eval set
scores any parser and chunker. A retrieved chunk *hits* an evidence item when
it comes from the same document and holds enough of the passage:

    score = sum over passage tokens of min(count in passage, count in chunk)
            / number of passage tokens

Tokens come from the eval generator's normaliser (NFC, casefolded, words of
letters, digits and their combining marks; character bigrams for scripts
written without spaces), after joining words hyphenated across a line break.
Function words are left out of the count, so a chunk cannot hit on "the", "of"
and "and". The count is a multiset: a passage that says a word twice needs it
twice. Order is ignored, which is what lets differently parsed text match.

A chunk hits when `score >= threshold` (0.5 by default: the chunk holds at
least half of the passage). Two cases follow from that:

* A passage split across two neighbouring chunks is hit by whichever chunk
  holds at least half of it; with chunk overlap that is often both. When the
  split leaves each side just under half, no single chunk hits and `recall@k`
  stays 0 for it. `coverage@k` reports that case separately: the evidence
  counts as covered when the top-k chunks of its document *together* hold at
  least `COVERAGE_THRESHOLD` of the passage.
* A short passage ("every Tuesday", "ZX-4417": `SHORT_PASSAGE_TOKENS` content
  tokens or fewer) is a quote, not a region. Half of two words is one word,
  which would hit by accident, so a short passage hits only when its whole
  token sequence appears in the chunk in order; its score is 1.0 or 0.0 and
  the threshold does not apply.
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
_LINE_HYPHEN = re.compile(r"(?<=\w)-[ \t]*\r?\n\s*(?=\w)")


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


def match_tokens(text: str) -> list[str]:
    """Every token of `text`, in order: words, or bigrams for spaceless scripts."""
    tokens: list[str] = []
    for word in words(_LINE_HYPHEN.sub("", text)):
        for run in SCRIPT_RUN.findall(word):
            if IS_SPACELESS.match(run):
                tokens.extend(run[i : i + 2] for i in range(max(len(run) - 1, 1)))
            else:
                tokens.append(run)
    return tokens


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


class _Passage:
    """An evidence passage, tokenised once."""

    def __init__(self, passage: str) -> None:
        self.tokens = match_tokens(passage)
        self.content = Counter(t for t in self.tokens if _is_content(t))
        self.n_content = sum(self.content.values())
        self.short = self.n_content <= SHORT_PASSAGE_TOKENS

    def score(self, chunk_tokens: Sequence[str], chunk_counts: Counter[str]) -> float:
        if not self.tokens:
            return 0.0
        if self.short:
            return 1.0 if _contains_sequence(chunk_tokens, self.tokens) else 0.0
        return self.contained(chunk_counts)

    def contained(self, counts: Counter[str]) -> float:
        """Share of the passage's content tokens present in `counts` (multiset)."""
        if self.n_content == 0:
            return 0.0
        return sum(min(n, counts[t]) for t, n in self.content.items()) / self.n_content

    def all_tokens_in(self, counts: Counter[str]) -> bool:
        need = Counter(self.tokens)
        return bool(need) and all(counts[t] >= n for t, n in need.items())


def match_score(evidence: Evidence, retrieved: Retrieved) -> float:
    """How much of the evidence passage the chunk holds, 0.0 to 1.0. See the module docstring."""
    if evidence.document_id != retrieved.document_id:
        return 0.0
    tokens = match_tokens(retrieved.text)
    return _Passage(evidence.passage).score(tokens, Counter(tokens))


def _score_matrix(
    evidence: Sequence[Evidence], retrieved: Sequence[Retrieved]
) -> tuple[list[_Passage], list[list[str]], list[Counter[str]], list[list[float]]]:
    passages = [_Passage(e.passage) for e in evidence]
    chunk_tokens = [match_tokens(r.text) for r in retrieved]
    chunk_counts = [Counter(t) for t in chunk_tokens]
    scores = [
        [
            passages[j].score(chunk_tokens[i], chunk_counts[i])
            if evidence[j].document_id == chunk.document_id
            else 0.0
            for j in range(len(evidence))
        ]
        for i, chunk in enumerate(retrieved)
    ]
    return passages, chunk_tokens, chunk_counts, scores


def evidence_hits(
    evidence: Sequence[Evidence],
    retrieved: Sequence[Retrieved],
    *,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> list[list[int]]:
    """One entry per retrieved rank: the indices of the evidence items that chunk hits."""
    _, _, _, scores = _score_matrix(evidence, retrieved)
    return [[j for j, s in enumerate(row) if s > 0.0 and s >= threshold] for row in scores]


def retrieval_scores(
    evidence: Sequence[Evidence],
    retrieved: Sequence[Retrieved],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> dict[str, float]:
    """Metrics for one case. `{}` when the case has no evidence (nothing to find).

    * `recall@k`: share of evidence items hit by at least one of the top k chunks.
    * `hit@k`: 1.0 when any evidence item is hit in the top k.
    * `coverage@k`: share of evidence items held by the top k chunks of their
      document taken together (a passage split across chunks counts here).
    * `ndcg@k`: each evidence item earns gain once, at the first rank that hits
      it. The ideal ranking finds one item per rank from the top, and the
      value is capped at 1.0 (one chunk can hold two items).
    * `mrr`: reciprocal rank of the first chunk that hits anything, over the
      whole list; 0.0 when none does.
    """
    if not evidence:
        return {}
    if any(k < 1 for k in ks):
        raise ValueError("every k must be at least 1")
    passages, _, chunk_counts, score_rows = _score_matrix(evidence, retrieved)
    hits = [[j for j, s in enumerate(row) if s > 0.0 and s >= threshold] for row in score_rows]
    n = len(evidence)

    first_hit_rank: dict[int, int] = {}  # evidence index -> 1-based rank that first hits it
    for rank, row in enumerate(hits, start=1):
        for j in row:
            first_hit_rank.setdefault(j, rank)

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
                continue
            union: Counter[str] = Counter()
            for i in range(min(k, len(retrieved))):
                if retrieved[i].document_id == item.document_id:
                    union.update(chunk_counts[i])
            passage = passages[j]
            if passage.short:
                covered += passage.all_tokens_in(union)
            else:
                covered += passage.contained(union) >= COVERAGE_THRESHOLD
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
