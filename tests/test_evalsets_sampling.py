"""Passage sampling: reproducible, spread out, and blind to every chunker."""

import ast
from pathlib import Path
from uuid import UUID

from evalsets_helpers import markdown_doc, parse_markdown

import omni_rag.evalsets.sampling as sampling
from omni_rag.evalsets.sampling import (
    candidate_passages,
    is_boilerplate,
    passage_at,
    sample_passages,
)
from omni_rag.types import ParsedDoc

D1, D2, D3 = (UUID(int=i) for i in (1, 2, 3))


def corpus() -> dict[UUID, ParsedDoc]:
    return {
        d: parse_markdown(markdown_doc(f"Handbook {n}", repeat=3))
        for n, d in enumerate((D1, D2, D3))
    }


def test_passages_are_exact_slices_inside_one_section_with_heading_path():
    doc = parse_markdown(markdown_doc("Handbook", repeat=3))
    groups = candidate_passages(D1, doc, target_words=40)
    assert [g[0].heading_path for g in groups] == [
        ("Handbook", "Backups"),
        ("Handbook", "Oncall"),
        ("Handbook", "Expenses"),
    ]
    flat = [p for g in groups for p in g]
    assert len(flat) >= 6
    for p in flat:
        assert p.text == doc.text[p.char_start : p.char_end]
        assert p.text == p.text.strip() and not p.text.startswith("#")
        assert p.page == 1
        assert 25 <= len(p.text.split()) <= 120
    spans = sorted((p.char_start, p.char_end) for p in flat)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))  # no overlap
    # A section's passages never contain another section's heading.
    assert not any("## " in p.text for p in flat)


def test_passage_size_is_measured_in_words():
    doc = parse_markdown(markdown_doc("Handbook", repeat=6))
    small = [p for g in candidate_passages(D1, doc, target_words=40) for p in g]
    large = [p for g in candidate_passages(D1, doc, target_words=160) for p in g]
    assert len(small) > len(large)
    assert max(len(p.text.split()) for p in small) < min(160, 2 * 40 + 40)


def test_same_seed_same_sample_and_different_seed_differs():
    a = sample_passages(corpus(), 9, seed=11, target_words=40)
    b = sample_passages(corpus(), 9, seed=11, target_words=40)
    c = sample_passages(corpus(), 9, seed=12, target_words=40)
    assert [p.key for p in a] == [p.key for p in b]
    assert [p.key for p in a] != [p.key for p in c]
    assert len({p.key for p in a}) == 9


def test_sample_is_stratified_across_documents_then_sections():
    picked = sample_passages(corpus(), 9, seed=3, target_words=40)
    by_doc: dict[UUID, list] = {}
    for p in picked:
        by_doc.setdefault(p.document_id, []).append(p)
    assert {d: len(ps) for d, ps in by_doc.items()} == {D1: 3, D2: 3, D3: 3}
    for ps in by_doc.values():
        assert {p.heading_path[-1] for p in ps} == {"Backups", "Oncall", "Expenses"}
    # The first pass already touches every document.
    assert {p.document_id for p in picked[:3]} == {D1, D2, D3}


def test_sample_stops_when_the_corpus_runs_out_and_honours_exclude():
    docs = {D1: parse_markdown(markdown_doc("Handbook", repeat=1))}
    everything = sample_passages(docs, 100, seed=1, target_words=40)
    assert 0 < len(everything) < 100
    skip = frozenset({everything[0].key})
    rest = sample_passages(docs, 100, seed=1, target_words=40, exclude=skip)
    assert len(rest) == len(everything) - 1 and everything[0].key not in {p.key for p in rest}
    assert sample_passages({}, 5, seed=1) == []


def test_boilerplate_is_skipped():
    assert is_boilerplate("Too short to ask about.")
    assert is_boilerplate(" ".join(["12.5 | 40% | 2024-01-01 |"] * 20))
    toc = "\n".join(f"Chapter {i} some title words here ........ {i * 7}" for i in range(1, 12))
    assert is_boilerplate(toc)
    prose = " ".join(["The quarterly review covers revenue, hiring and the roadmap."] * 5)
    assert not is_boilerplate(prose)

    text = toc + "\n\n" + prose
    passages = [p for g in candidate_passages(D1, ParsedDoc(text=text), target_words=30) for p in g]
    assert passages and all("........" not in p.text for p in passages)


def test_document_without_headings_is_one_section_and_pages_follow_offsets():
    from omni_rag.types import PageSpan

    para = "The archive room on the second floor stores signed contracts for seven years. " * 6
    text = para + "\f" + para
    doc = ParsedDoc(
        text=text, pages=[PageSpan(1, 0, len(para) + 1), PageSpan(2, len(para) + 1, len(text))]
    )
    groups = candidate_passages(D1, doc, target_words=40)
    assert len(groups) == 1 and all(p.heading_path == () for p in groups[0])
    assert {p.page for p in groups[0]} == {1, 2}


def test_passage_at_rebuilds_the_same_passage():
    doc = parse_markdown(markdown_doc("Handbook", repeat=2))
    for group in candidate_passages(D1, doc, target_words=40):
        for p in group:
            assert passage_at(D1, doc, p.char_start, p.char_end) == p


def test_sampling_module_imports_no_chunker_tokenizer_or_config_code():
    """Import check only. That the sampled passages do not change with the chunks
    that exist is tested as behaviour in test_evalsets_generate.py
    (`test_sampled_passages_are_the_same_whatever_chunks_exist`)."""
    tree = ast.parse(Path(sampling.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not any("chunker" in m or "tiktoken" in m or "config_spec" in m for m in imported)


SHORT_SECTIONS = (
    "# Ops\n\n## Backups\n\nDatabase backups run every night at two in the morning and are kept"
    " for thirty five days in a second region.\n\n## Deploys\n\nDeploys are frozen from Friday"
    " noon until Monday morning. The rollback command is documented under error code ZX-4417 in"
    " the runbook.\n\n## Contact\n\nAsk the platform team.\n\n## Ports\n\n"
    "80 443 5432 6379 8000 8080 9000 9090 9200 9300\n"
)


def test_a_section_shorter_than_the_target_is_one_passage_as_a_whole():
    doc = parse_markdown(SHORT_SECTIONS.encode())
    groups = candidate_passages(D1, doc, target_words=40)
    passages = [p for group in groups for p in group]
    # About twenty words each: below the usual minimum, kept because each is a whole section.
    assert [p.heading_path[-1] for p in passages] == ["Backups", "Deploys"]
    assert all(len(p.text.split()) < sampling.MIN_PASSAGE_WORDS for p in passages)
    assert passages[0].text.startswith("Database backups run") and passages[0].text.endswith(
        "region."
    )
    assert passages[1].text.endswith("in the runbook.")
    # The boilerplate filters still apply to whole sections: a three-word
    # section and a row of numbers are not passages.
    assert sample_passages({D1: doc}, 10, seed=1, target_words=40) and len(passages) == 2


def test_a_short_leftover_at_the_end_of_a_long_section_is_still_dropped():
    sentence = "The operations team reviews every incident report within two working days. "
    doc = ParsedDoc(text=sentence * 9 + "A short tail of nine words ends this section.")
    (group,) = candidate_passages(D1, doc, target_words=40)
    assert all(len(p.text.split()) >= sampling.MIN_PASSAGE_WORDS for p in group)
    assert "short tail" not in " ".join(p.text for p in group)
