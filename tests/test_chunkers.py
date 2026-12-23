import itertools

import pytest

from omni_rag.chunkers import count_tokens, get_chunker
from omni_rag.chunkers.tokens import token_boundaries, use_tokenizer
from omni_rag.config_spec import ChunkerSpec, ParserSpec
from omni_rag.parsers import get_parser
from omni_rag.types import Chunk, Heading, PageSpan, ParsedDoc


@pytest.fixture(autouse=True)
def _approx_tokenizer():
    """Direct count_tokens calls in these tests use the same tokenizer as the specs."""
    with use_tokenizer("approx"):
        yield


MD = get_parser(ParserSpec())


def md(text: str) -> ParsedDoc:
    return MD.parse(text.encode(), "text/markdown")


def paged(pages: list[str]) -> ParsedDoc:
    spans, parts, off = [], [], 0
    for i, p in enumerate(pages):
        if i:
            off += 2
        spans.append(PageSpan(i + 1, off, off + len(p)))
        parts.append(p)
        off += len(p)
    return ParsedDoc(text="\n\n".join(parts), pages=spans)


SENT = "The quick brown fox jumps over the lazy dog near the riverbank at dawn. "
PARA = SENT * 6
NESTED = (
    "Preamble before any heading.\n\n# Guide\n\n"
    + PARA
    + "\n\n## Install\n\n"
    + PARA * 3
    + "\n\n### Linux\n\n"
    + PARA
    + "\n\n### Mac\n\nShort.\n\n## Usage\n\n"
    + PARA * 2
    + "\n\n# Appendix\n\n"
    + PARA
    + "\n"
)
DOCS: dict[str, ParsedDoc] = {
    "empty": ParsedDoc(text=""),
    "whitespace": ParsedDoc(text="  \n\n\t  \n"),
    "short": ParsedDoc(text="Just one short sentence."),
    "giant_no_separators": ParsedDoc(text="x" * 9000),
    "giant_one_paragraph": ParsedDoc(text=SENT * 120),
    "paragraphs": ParsedDoc(text="\n\n".join(PARA for _ in range(12))),
    "lines": ParsedDoc(text="\n".join(f"line {i}: " + SENT for i in range(150))),
    "multi_page": paged([PARA * 4, "", PARA * 2, "tiny last page"]),
    "nested_headings": md(NESTED),
    "unicode": ParsedDoc(
        text=("Füße über Größe — naïve café. 日本語のテキストです。" * 40)
        + "\n\n"
        + ("Ελληνικά κείμενο 🙂👍🏽 mixed ١٢٣٤٥ عربى. " * 40)
    ),
    "leading_trailing_ws": ParsedDoc(text="\n\n   " + PARA * 5 + "   \n\n"),
}
SPECS = [
    ChunkerSpec(tokenizer="approx", name=name, size=size, overlap=overlap)
    for name in ("fixed", "recursive", "structure")
    for size, overlap in ((32, 0), (48, 12), (128, 32), (512, 64))
]
CASES = list(itertools.product(DOCS, SPECS))


def check_invariants(doc: ParsedDoc, chunks: list[Chunk], spec: ChunkerSpec) -> None:
    covered = [False] * len(doc.text)
    for i, c in enumerate(chunks):
        assert c.ordinal == i
        assert c.text == doc.text[c.char_start : c.char_end]
        assert c.text.strip(), "empty or whitespace-only chunk"
        assert c.token_count == count_tokens(c.text) <= spec.size
        if i:
            assert c.char_start > chunks[i - 1].char_start
            assert c.char_end > chunks[i - 1].char_end
        if doc.pages:
            assert c.page_start is not None and c.page_end is not None
            assert c.page_start <= c.page_end
        else:
            assert c.page_start is None and c.page_end is None
        for k in range(c.char_start, c.char_end):
            covered[k] = True
    missing = [k for k, ch in enumerate(doc.text) if not ch.isspace() and not covered[k]]
    assert not missing, f"uncovered text at {missing[:5]}"


@pytest.mark.parametrize(
    ("doc_name", "spec"), CASES, ids=[f"{d}-{s.name}-{s.size}-{s.overlap}" for d, s in CASES]
)
def test_invariants_and_determinism(doc_name: str, spec: ChunkerSpec):
    doc = DOCS[doc_name]
    chunks = get_chunker(spec).chunk(doc)
    check_invariants(doc, chunks, spec)
    assert get_chunker(spec).chunk(doc) == chunks
    if doc_name in ("empty", "whitespace"):
        assert chunks == []
    if doc_name == "short":
        assert [c.text for c in chunks] == [doc.text]


def overlap_tokens(a: Chunk, b: Chunk, doc: ParsedDoc) -> int:
    return count_tokens(doc.text[b.char_start : a.char_end]) if b.char_start < a.char_end else 0


def test_fixed_windows_are_full_and_overlap_as_asked():
    spec = ChunkerSpec(tokenizer="approx", name="fixed", size=64, overlap=16)
    doc = DOCS["giant_one_paragraph"]
    chunks = get_chunker(spec).chunk(doc)
    assert len(chunks) > 5
    for a, b in itertools.pairwise(chunks):
        assert a.token_count >= spec.size - 2  # trimming may drop a whitespace token
        assert spec.overlap - 2 <= overlap_tokens(a, b, doc) <= spec.overlap + 1
    no_overlap = get_chunker(
        ChunkerSpec(tokenizer="approx", name="fixed", size=64, overlap=0)
    ).chunk(doc)
    assert all(b.char_start >= a.char_end for a, b in itertools.pairwise(no_overlap))


def test_recursive_prefers_paragraph_then_sentence_boundaries():
    doc = DOCS["paragraphs"]
    para_tokens = count_tokens(PARA.strip())
    chunks = get_chunker(
        ChunkerSpec(tokenizer="approx", name="recursive", size=para_tokens + 5, overlap=0)
    ).chunk(doc)
    assert [c.text for c in chunks] == [PARA.strip()] * 12
    # Too small for a paragraph: every chunk is whole sentences.
    chunks = get_chunker(
        ChunkerSpec(tokenizer="approx", name="recursive", size=40, overlap=0)
    ).chunk(doc)
    assert all(c.text.endswith(".") and c.text.startswith("The quick") for c in chunks)


def test_recursive_overlap_is_whole_pieces_within_budget():
    doc = DOCS["giant_one_paragraph"]
    sent_tokens = count_tokens(SENT)
    spec = ChunkerSpec(
        tokenizer="approx", name="recursive", size=sent_tokens * 4, overlap=sent_tokens + 2
    )
    chunks = get_chunker(spec).chunk(doc)
    assert len(chunks) > 5
    for a, b in itertools.pairwise(chunks):
        shared = doc.text[b.char_start : a.char_end]
        assert shared.strip() == SENT.strip()  # exactly one sentence carried over
        assert count_tokens(shared) <= spec.overlap
    # A piece bigger than the overlap budget is never repeated.
    spec = ChunkerSpec(
        tokenizer="approx", name="recursive", size=sent_tokens * 4, overlap=sent_tokens - 3
    )
    chunks = get_chunker(spec).chunk(doc)
    assert all(b.char_start >= a.char_end for a, b in itertools.pairwise(chunks))


def test_recursive_falls_back_to_token_windows_without_separators():
    doc = DOCS["giant_no_separators"]
    chunks = get_chunker(
        ChunkerSpec(tokenizer="approx", name="recursive", size=32, overlap=0)
    ).chunk(doc)
    assert len(chunks) > 1
    assert "".join(c.text for c in chunks) == doc.text


def test_structure_never_crosses_headings_and_sets_paths():
    doc = DOCS["nested_headings"]
    chunks = get_chunker(
        ChunkerSpec(tokenizer="approx", name="structure", size=512, overlap=64)
    ).chunk(doc)
    starts = sorted(h.char_start for h in doc.headings)
    for c in chunks:
        inside = [s for s in starts if c.char_start < s < c.char_end]
        assert not inside, "chunk spans a heading boundary"
    paths = [c.heading_path for c in chunks]
    assert paths[0] == ()
    assert chunks[0].text == "Preamble before any heading."
    for expected in [
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install", "Linux"),
        ("Guide", "Install", "Mac"),
        ("Guide", "Usage"),
        ("Appendix",),
    ]:
        assert expected in paths
    mac = next(c for c in chunks if c.heading_path == ("Guide", "Install", "Mac"))
    assert mac.text == "### Mac\n\nShort."
    # Small sections stay separate even though they would fit together.
    assert not any("### Linux" in c.text and "### Mac" in c.text for c in chunks)
    # No overlap carried across a section boundary.
    for a, b in itertools.pairwise(chunks):
        if a.heading_path != b.heading_path:
            assert b.char_start >= a.char_end


def test_structure_heading_level_jump_and_reset():
    text = "### Deep first\n\na\n\n# Top\n\nb\n\n## Mid\n\nc\n"
    chunks = get_chunker(ChunkerSpec(tokenizer="approx", name="structure")).chunk(md(text))
    assert [c.heading_path for c in chunks] == [("Deep first",), ("Top",), ("Top", "Mid")]


def test_structure_without_headings_equals_recursive():
    for name in ("paragraphs", "multi_page", "unicode"):
        doc = DOCS[name]
        for size, overlap in ((48, 12), (512, 64)):
            s = get_chunker(
                ChunkerSpec(tokenizer="approx", name="structure", size=size, overlap=overlap)
            ).chunk(doc)
            r = get_chunker(
                ChunkerSpec(tokenizer="approx", name="recursive", size=size, overlap=overlap)
            ).chunk(doc)
            assert s == r


def test_structure_ignores_out_of_range_headings():
    doc = ParsedDoc(text="# A\n\nbody\n", headings=[Heading(1, "A", 0), Heading(1, "ghost", 999)])
    chunks = get_chunker(ChunkerSpec(tokenizer="approx", name="structure")).chunk(doc)
    assert [c.heading_path for c in chunks] == [("A",)]


def test_pages_follow_offsets():
    doc = DOCS["multi_page"]
    chunks = get_chunker(
        ChunkerSpec(tokenizer="approx", name="recursive", size=64, overlap=0)
    ).chunk(doc)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 4
    assert chunks[-1].text.endswith("tiny last page")
    for c in chunks:
        for page in doc.pages:
            if page.char_start <= c.char_start < page.char_end:
                assert c.page_start == page.page
    assert {c.page_start for c in chunks} == {1, 3, 4} or {c.page_start for c in chunks} == {1, 3}
    whole = get_chunker(ChunkerSpec(tokenizer="approx", name="fixed", size=8192, overlap=0)).chunk(
        doc
    )
    assert (whole[0].page_start, whole[0].page_end) == (1, 4)


def test_metadata_json_shape():
    c = get_chunker(ChunkerSpec(tokenizer="approx", name="structure")).chunk(
        md("# H\n\nbody text\n")
    )[0]
    assert c.metadata_json() == {
        "char_start": 0,
        "char_end": len("# H\n\nbody text"),
        "page_start": 1,
        "page_end": 1,
        "heading_path": ["H"],
    }


@pytest.mark.parametrize("name", list(DOCS))
def test_token_boundaries_partition_the_text(name: str):
    text = DOCS[name].text
    bounds = token_boundaries(text)
    assert bounds[0] == 0 and bounds[-1] == len(text)
    assert all(b > a for a, b in itertools.pairwise(bounds))
    assert count_tokens("") == 0
    if text:
        assert len(bounds) - 1 <= count_tokens(text)


class _ByteEncoding:
    """Stand-in with tiktoken's interface: one token per UTF-8 byte, so tokens
    that split a character share an offset, as real BPE tokens can."""

    def encode(self, text: str, disallowed_special: object = ()) -> list[int]:
        return list(text.encode("utf-8"))

    def decode_with_offsets(self, tokens: list[int]) -> tuple[str, list[int]]:
        text = bytes(tokens).decode("utf-8")
        offsets = [i for i, ch in enumerate(text) for _ in ch.encode("utf-8")]
        return text, offsets


@pytest.mark.parametrize("name", ["fixed", "recursive", "structure"])
def test_tiktoken_code_path_with_multi_token_characters(monkeypatch, name: str):
    from omni_rag.chunkers import tokens

    monkeypatch.setattr(tokens, "_encoding", lambda: _ByteEncoding())
    with use_tokenizer("cl100k_base"):
        assert count_tokens("é日") == 5 and token_boundaries("é日") == [0, 1, 2]
        for doc_name in ("unicode", "nested_headings", "giant_no_separators", "multi_page"):
            spec = ChunkerSpec(tokenizer="cl100k_base", name=name, size=64, overlap=16)
            check_invariants(DOCS[doc_name], get_chunker(spec).chunk(DOCS[doc_name]), spec)


def test_unavailable_tokenizer_fails_loudly_instead_of_falling_back(monkeypatch):
    import tiktoken

    from omni_rag.chunkers import tokens

    def boom(_name: str):
        raise OSError("offline")

    tokens._encoding.cache_clear()
    monkeypatch.setattr(tiktoken, "get_encoding", boom)
    spec = ChunkerSpec(name="recursive", size=64, overlap=8)  # default tokenizer
    with pytest.raises(RuntimeError, match="approx"):
        get_chunker(spec).chunk(DOCS["multi_page"])
    tokens._encoding.cache_clear()


def test_tokenizer_is_part_of_the_chunk_config_hash():
    from omni_rag.config_spec import PipelineSpec

    a = PipelineSpec(chunker=ChunkerSpec(tokenizer="approx"))
    b = PipelineSpec(chunker=ChunkerSpec(tokenizer="cl100k_base"))
    assert a.chunk_config_hash != b.chunk_config_hash
