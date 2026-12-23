"""Pick the passages eval questions are written about.

Passages are cut from the parsed text by headings and sentences, measured in
words. Nothing here knows about chunkers or tokenizers, so no pipeline config
gets a head start on the questions written from these passages.
"""

import random
import re
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from omni_rag.types import ParsedDoc

DEFAULT_PASSAGE_WORDS = 120
MIN_PASSAGE_WORDS = 25
# A section shorter than the target is used whole rather than skipped, so a
# corpus of short sections still yields passages. It must still say something:
# fewer words than this is a label or a fragment, not a passage.
MIN_SECTION_WORDS = 8

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n[ \t]*\n\s*")
_WORD = re.compile(r"\S+")
_TOC_LINE = re.compile(r"(\.{3,}|…|\s)\s*\d{1,4}\s*$")


@dataclass(frozen=True)
class Passage:
    document_id: UUID
    char_start: int
    char_end: int
    text: str  # exactly doc.text[char_start:char_end]
    page: int | None
    heading_path: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.document_id}:{self.char_start}:{self.char_end}"


@dataclass(frozen=True)
class _Section:
    start: int
    end: int
    heading_path: tuple[str, ...]


def _sections(doc: ParsedDoc) -> list[_Section]:
    """Text between consecutive headings; the whole document when it has none."""
    n = len(doc.text)
    headings = sorted(
        (h for h in doc.headings if 0 <= h.char_start < n), key=lambda h: h.char_start
    )
    if not headings:
        return [_Section(0, n, ())]
    out: list[_Section] = []
    if headings[0].char_start > 0:
        out.append(_Section(0, headings[0].char_start, ()))
    stack: list[tuple[int, str]] = []
    for i, h in enumerate(headings):
        while stack and stack[-1][0] >= h.level:
            stack.pop()
        stack.append((h.level, h.title))
        end = headings[i + 1].char_start if i + 1 < len(headings) else n
        # The heading line itself is a label, not passage text.
        line_end = doc.text.find("\n", h.char_start, end)
        body_start = end if line_end == -1 else line_end + 1
        out.append(_Section(body_start, end, tuple(title for _, title in stack)))
    return out


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    cuts = [m.end() for m in _SENTENCE_END.finditer(text, start, end) if m.end() < end]
    edges = [start, *cuts, end]
    return [(a, b) for a, b in zip(edges, edges[1:], strict=False) if b > a]


def _word_count(text: str) -> int:
    return sum(1 for _ in _WORD.finditer(text))


def is_boilerplate(text: str, min_words: int = MIN_PASSAGE_WORDS) -> bool:
    """Too short, mostly digits and punctuation, or shaped like a table of contents."""
    if _word_count(text) < min_words:
        return True
    visible = [c for c in text if not c.isspace()]
    if sum(c.isalpha() for c in visible) < 0.6 * len(visible):
        return True
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 3 and sum(bool(_TOC_LINE.search(ln)) for ln in lines) > len(lines) / 2:
        return True
    return False


def _page_at(doc: ParsedDoc, offset: int) -> int | None:
    if not doc.pages:
        return None
    starts = [p.char_start for p in doc.pages]
    return doc.pages[max(bisect_right(starts, offset) - 1, 0)].page


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    piece = text[start:end]
    return start + len(piece) - len(piece.lstrip()), end - (len(piece) - len(piece.rstrip()))


def candidate_passages(
    document_id: UUID, doc: ParsedDoc, *, target_words: int = DEFAULT_PASSAGE_WORDS
) -> list[list[Passage]]:
    """Non-overlapping passages of about `target_words` words, grouped by section.

    A passage is a run of whole sentences inside one section. A section shorter
    than the target is one passage as a whole. Sections with no usable passage
    are left out.
    """
    grouped: list[list[Passage]] = []
    for section in _sections(doc):
        passages: list[Passage] = []
        window_start: int | None = None
        words = 0
        spans = _sentence_spans(doc.text, section.start, section.end)
        for i, (a, b) in enumerate(spans):
            if window_start is None:
                window_start = a
            words += _word_count(doc.text[a:b])
            if words < target_words and i < len(spans) - 1:
                continue
            # One window that is the whole section: the section is shorter than
            # the target, and the lower minimum applies.
            whole_section = window_start == spans[0][0] and i == len(spans) - 1
            min_words = MIN_SECTION_WORDS if whole_section else MIN_PASSAGE_WORDS
            s, e = _trimmed(doc.text, window_start, b)
            window_start, words = None, 0
            if e > s and not is_boilerplate(doc.text[s:e], min_words):
                passages.append(
                    Passage(
                        document_id=document_id,
                        char_start=s,
                        char_end=e,
                        text=doc.text[s:e],
                        page=_page_at(doc, s),
                        heading_path=section.heading_path,
                    )
                )
        if passages:
            grouped.append(passages)
    return grouped


def passage_at(document_id: UUID, doc: ParsedDoc, char_start: int, char_end: int) -> Passage:
    """Rebuild a passage from its offsets (used when a job resumes its plan)."""
    if not 0 <= char_start < char_end <= len(doc.text):
        raise ValueError("passage offsets are outside the parsed text")
    path: tuple[str, ...] = ()
    for section in _sections(doc):
        if section.start <= char_start < max(section.end, section.start + 1):
            path = section.heading_path
    return Passage(
        document_id=document_id,
        char_start=char_start,
        char_end=char_end,
        text=doc.text[char_start:char_end],
        page=_page_at(doc, char_start),
        heading_path=path,
    )


def sample_passages(
    docs: Mapping[UUID, ParsedDoc],
    n: int,
    *,
    seed: int,
    target_words: int = DEFAULT_PASSAGE_WORDS,
    exclude: frozenset[str] = frozenset(),
) -> list[Passage]:
    """Up to `n` passages, spread across documents first, then across sections.

    Round-robin: each pass takes one passage from every document that still has
    some; inside a document each pass moves to its next section. The same
    (seed, corpus, exclude) always gives the same passages in the same order.
    """
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    per_doc: list[list[list[Passage]]] = []
    for document_id in sorted(docs, key=str):
        sections = [
            [p for p in group if p.key not in exclude]
            for group in candidate_passages(
                document_id, docs[document_id], target_words=target_words
            )
        ]
        sections = [group for group in sections if group]
        for group in sections:
            rng.shuffle(group)
        rng.shuffle(sections)
        if sections:
            per_doc.append(sections)
    rng.shuffle(per_doc)

    picked: list[Passage] = []
    turn = 0
    while len(picked) < n and any(any(group for group in doc) for doc in per_doc):
        for sections in per_doc:
            if len(picked) >= n:
                break
            live = [group for group in sections if group]
            if live:
                picked.append(live[turn % len(live)].pop())
        turn += 1
    return picked
