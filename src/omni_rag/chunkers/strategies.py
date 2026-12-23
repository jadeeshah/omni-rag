"""The three chunking strategies.

All of them work on character spans of the parsed text, so every chunk is a
contiguous slice (`doc.text[char_start:char_end]`) and offsets stay exact.
Spans are trimmed of surrounding whitespace before they become chunks.
"""

import re
from bisect import bisect_right

from omni_rag.chunkers.tokens import count_tokens, token_boundaries, use_tokenizer
from omni_rag.types import Chunk, ParsedDoc

Span = tuple[int, int]

# Tried in order; a separator stays attached to the piece before it.
_SEPARATORS = [
    re.compile(r"\n[ \t]*\n\s*"),  # blank line
    re.compile(r"\n\s*"),  # newline
    re.compile(r"(?<=[.!?])\s+"),  # sentence end
    re.compile(r"\s+"),  # space
]


def _token_windows(text: str, span: Span, size: int, overlap: int) -> list[Span]:
    """Windows of at most `size` tokens, consecutive ones sharing ~`overlap` tokens."""
    start, end = span
    bounds = [start + b for b in token_boundaries(text[start:end])]
    out: list[Span] = []
    i, last = 0, len(bounds) - 1
    while i < last:
        j = min(i + size, last)
        # A boundary step can hold more than one token; shrink until it fits.
        while j > i + 1 and count_tokens(text[bounds[i] : bounds[j]]) > size:
            j -= 1
        out.append((bounds[i], bounds[j]))
        if j == last:
            break
        i = max(i + 1, j - overlap)
    return out


def _split(text: str, span: Span, size: int, level: int = 0) -> list[Span]:
    """Break a span into contiguous pieces of at most `size` tokens each."""
    start, end = span
    if count_tokens(text[start:end]) <= size:
        return [span]
    for lvl in range(level, len(_SEPARATORS)):
        cuts = [m.end() for m in _SEPARATORS[lvl].finditer(text, start, end) if m.end() < end]
        if cuts:
            edges = [start, *cuts, end]
            pieces: list[Span] = []
            for a, b in zip(edges, edges[1:], strict=False):
                pieces.extend(_split(text, (a, b), size, lvl + 1))
            return pieces
    return _token_windows(text, span, size, 0)


def _merge(text: str, pieces: list[Span], size: int, overlap: int) -> list[Span]:
    """Greedily pack pieces into spans of at most `size` tokens.

    Overlap is carried as whole pieces: the trailing pieces of a span whose
    combined size is at most `overlap` tokens open the next span. A piece larger
    than `overlap` is therefore never repeated.
    """
    counts = [count_tokens(text[a:b]) for a, b in pieces]

    def fits(i: int, j: int) -> bool:  # pieces[i:j] as one slice
        return count_tokens(text[pieces[i][0] : pieces[j - 1][1]]) <= size

    out: list[Span] = []
    i = 0
    while i < len(pieces):
        j, total = i + 1, counts[i]
        while j < len(pieces) and total + counts[j] <= size:
            total += counts[j]
            j += 1
        while j > i + 1 and not fits(i, j):  # summed counts are only an estimate
            j -= 1
        out.append((pieces[i][0], pieces[j - 1][1]))
        if j == len(pieces):
            break
        k, carried = j, 0
        while k - 1 > i and carried + counts[k - 1] <= overlap:
            k -= 1
            carried += counts[k]
        # The next span must fit the carried pieces plus at least one new piece.
        while k < j and not fits(k, j + 1):
            k += 1
        i = k
    return out


def _recursive_spans(text: str, span: Span, size: int, overlap: int) -> list[Span]:
    if not text[span[0] : span[1]].strip():
        return []
    return _merge(text, _split(text, span, size), size, overlap)


def _trim(text: str, span: Span, size: int) -> Span | None:
    start, end = span
    piece = text[start:end]
    if not piece.strip():
        return None
    s = start + len(piece) - len(piece.lstrip())
    e = end - (len(piece) - len(piece.rstrip()))
    # Trimming almost never adds tokens; if it would break the limit, keep the span.
    return (s, e) if count_tokens(text[s:e]) <= size else (start, end)


def _page_at(doc: ParsedDoc, starts: list[int], offset: int) -> int | None:
    if not doc.pages:
        return None
    return doc.pages[max(bisect_right(starts, offset) - 1, 0)].page


def _build(doc: ParsedDoc, spans: list[tuple[Span, tuple[str, ...]]], size: int) -> list[Chunk]:
    starts = [p.char_start for p in doc.pages]
    chunks: list[Chunk] = []
    for span, path in spans:
        trimmed = _trim(doc.text, span, size)
        if trimmed is None:
            continue
        s, e = trimmed
        if chunks and e <= chunks[-1].char_end:
            continue  # only repeats the previous chunk (its new part was whitespace)
        chunks.append(
            Chunk(
                ordinal=len(chunks),
                text=doc.text[s:e],
                char_start=s,
                char_end=e,
                token_count=count_tokens(doc.text[s:e]),
                page_start=_page_at(doc, starts, s),
                page_end=_page_at(doc, starts, e - 1),
                heading_path=path,
            )
        )
    return chunks


class _Base:
    def __init__(self, size: int, overlap: int, tokenizer: str = "cl100k_base") -> None:
        if not 0 <= overlap < size:
            raise ValueError("overlap must be >= 0 and smaller than size")
        self.size, self.overlap, self.tokenizer = size, overlap, tokenizer

    def chunk(self, doc: ParsedDoc) -> list[Chunk]:
        with use_tokenizer(self.tokenizer):
            return self._chunk(doc)

    def _chunk(self, doc: ParsedDoc) -> list[Chunk]:
        raise NotImplementedError


class FixedChunker(_Base):
    """Token windows of `size` with `overlap` tokens shared between neighbours."""

    def _chunk(self, doc: ParsedDoc) -> list[Chunk]:
        spans = _token_windows(doc.text, (0, len(doc.text)), self.size, self.overlap)
        return _build(doc, [(s, ()) for s in spans], self.size)


class RecursiveChunker(_Base):
    """Split on blank lines, then newlines, sentences and spaces; pack up to `size`."""

    def _chunk(self, doc: ParsedDoc) -> list[Chunk]:
        spans = _recursive_spans(doc.text, (0, len(doc.text)), self.size, self.overlap)
        return _build(doc, [(s, ()) for s in spans], self.size)


class StructureChunker(_Base):
    """Recursive chunking inside each heading section; never across a heading."""

    def _chunk(self, doc: ParsedDoc) -> list[Chunk]:
        n = len(doc.text)
        headings = sorted(
            (h for h in doc.headings if 0 <= h.char_start < n), key=lambda h: h.char_start
        )
        sections: list[tuple[Span, tuple[str, ...]]] = []
        if not headings or headings[0].char_start > 0:
            sections.append(((0, headings[0].char_start if headings else n), ()))
        stack: list[tuple[int, str]] = []
        for i, h in enumerate(headings):
            while stack and stack[-1][0] >= h.level:
                stack.pop()
            stack.append((h.level, h.title))
            end = headings[i + 1].char_start if i + 1 < len(headings) else n
            if end > h.char_start:
                sections.append(((h.char_start, end), tuple(t for _, t in stack)))
        spans = [
            (span, path)
            for section, path in sections
            for span in _recursive_spans(doc.text, section, self.size, self.overlap)
        ]
        return _build(doc, spans, self.size)
