from io import BytesIO

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from omni_rag.config_spec import ParserSpec
from omni_rag.parsers import get_parser
from omni_rag.types import ParsedDoc, UnsupportedMimeType

PARSER = get_parser(ParserSpec(name="pypdf"))


def check_layout(doc: ParsedDoc) -> None:
    prev_end = 0
    for i, p in enumerate(doc.pages):
        assert 0 <= p.char_start <= p.char_end <= len(doc.text)
        assert p.char_start >= prev_end
        if i:
            assert p.page > doc.pages[i - 1].page
        prev_end = p.char_end
    for h in doc.headings:
        line = doc.text[h.char_start :].split("\n", 1)[0]
        assert h.title in line
        assert 1 <= h.level <= 6


def make_pdf(pages: list[list[str]]) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for lines in pages:
        y = 720
        for line in lines:
            c.drawString(72, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buf.getvalue()


def test_pypdf_multi_page_offsets_are_exact():
    pdf = make_pdf([["Alpha page one", "second line"], ["Beta page two"], ["Gamma page three"]])
    doc = PARSER.parse(pdf, "application/pdf")
    check_layout(doc)
    assert [p.page for p in doc.pages] == [1, 2, 3]
    assert doc.headings == []
    texts = [doc.text[p.char_start : p.char_end] for p in doc.pages]
    assert "Alpha page one" in texts[0] and "second line" in texts[0]
    assert "Beta page two" in texts[1] and "Gamma page three" in texts[2]
    assert "Beta" not in texts[0]


def test_pypdf_blank_page_keeps_page_numbers():
    doc = PARSER.parse(make_pdf([["First"], [], ["Third"]]), "application/pdf")
    check_layout(doc)
    assert [p.page for p in doc.pages] == [1, 2, 3]
    assert doc.pages[1].char_start == doc.pages[1].char_end
    assert "Third" in doc.text[doc.pages[2].char_start : doc.pages[2].char_end]


def test_markdown_headings_skip_code_fences():
    md = (
        "# Title\n\nIntro.\n\n```python\n# not a heading\n```\n\n"
        "## Section A ##\n\n~~~\n## also not\n~~~\n\n### Deep\ntext\n#hashtag not heading\n"
    )
    doc = PARSER.parse(md.encode(), "text/markdown; charset=utf-8")
    check_layout(doc)
    assert doc.text == md
    assert [(h.level, h.title) for h in doc.headings] == [
        (1, "Title"),
        (2, "Section A"),
        (3, "Deep"),
    ]
    assert doc.pages[0].char_end == len(md)
    assert doc.text[doc.headings[1].char_start :].startswith("## Section A")


def test_plain_text_is_untouched_and_has_no_headings():
    raw = "# looks like a heading\nbut this is plain text\n"
    doc = PARSER.parse(raw.encode(), "text/plain")
    check_layout(doc)
    assert doc.text == raw and doc.headings == []
    assert [(p.page, p.char_start, p.char_end) for p in doc.pages] == [(1, 0, len(raw))]


def test_invalid_utf8_is_replaced_not_raised():
    doc = PARSER.parse(b"ok \xff\xfe end", "text/plain")
    assert doc.text.startswith("ok ") and doc.text.endswith(" end") and "�" in doc.text


def test_html_nested_headings_and_dropped_elements():
    html = """<!doctype html><html><head><title>Tab title</title><style>p{}</style></head>
    <body><nav><a href="/">Home</a></nav><!-- a comment -->
    <h1>Main <em>Title</em></h1><p>First   paragraph<br>continues.</p>
    <div><h2>Sub A</h2><p>Para A.</p><section><h3>Deep</h3><ul><li>one</li><li>two</li></ul>
    </section></div><script>alert('x')</script><h2>Sub B</h2>Loose text</body></html>"""
    doc = PARSER.parse(html.encode(), "text/html")
    check_layout(doc)
    assert [(h.level, h.title) for h in doc.headings] == [
        (1, "Main Title"),
        (2, "Sub A"),
        (3, "Deep"),
        (2, "Sub B"),
    ]
    for h in doc.headings:
        assert doc.text[h.char_start :].startswith(h.title)
    for gone in ("Home", "alert", "Tab title", "a comment", "p{}"):
        assert gone not in doc.text
    assert doc.text.split("\n\n") == [
        "Main Title",
        "First paragraph continues.",
        "Sub A",
        "Para A.",
        "Deep",
        "one",
        "two",
        "Sub B",
        "Loose text",
    ]


def test_empty_inputs():
    for mime in ("text/plain", "text/markdown", "text/html"):
        doc = PARSER.parse(b"", mime)
        check_layout(doc)
        assert doc.text == "" and doc.headings == []


def test_unknown_mime_type_raises():
    with pytest.raises(UnsupportedMimeType):
        PARSER.parse(b"a,b\n1,2\n", "text/csv")


def test_parser_name_only_affects_pdf():
    docling = get_parser(ParserSpec(name="docling"))
    md = b"# T\n\nbody\n"
    assert docling.parse(md, "text/markdown") == PARSER.parse(md, "text/markdown")


def test_docling_missing_dependency_error_is_actionable():
    pytest.importorskip("pypdf")
    try:
        import docling  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("docling is installed")
    with pytest.raises(RuntimeError, match="docling"):
        get_parser(ParserSpec(name="docling")).parse(make_pdf([["x"]]), "application/pdf")


def test_layout_round_trips_through_db_json():
    doc = PARSER.parse(b"# A\n\ntext\n\n## B\n\nmore\n", "text/markdown")
    assert ParsedDoc.from_db(doc.text, doc.layout_json()) == doc


@pytest.mark.parametrize("mime", ["text/plain", "text/markdown", "text/html"])
def test_nul_characters_are_replaced_one_for_one(mime: str):
    raw = "# He\x00ad\n\nbody\x00text\n"
    doc = get_parser(ParserSpec()).parse(raw.encode(), mime)
    assert "\x00" not in doc.text
    assert not any("\x00" in h.title for h in doc.headings)
    if mime != "text/html":
        assert doc.text == raw.replace("\x00", "�")
        assert doc.pages[-1].char_end == len(raw)
