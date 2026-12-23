"""Markdown, plain-text and HTML parsing."""

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from omni_rag.types import Heading, PageSpan, ParsedDoc

_ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def markdown_headings(text: str) -> list[Heading]:
    """ATX headings (`# Title`), skipping anything inside fenced code blocks."""
    headings: list[Heading] = []
    fence: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if m := _FENCE.match(body):
            marker = m.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        elif fence is None and (h := _ATX.match(body)) and h.group(2).strip():
            headings.append(Heading(len(h.group(1)), h.group(2).strip(), offset))
        offset += len(line)
    return headings


def _single_page(text: str) -> list[PageSpan]:
    return [PageSpan(1, 0, len(text))]


def parse_markdown(text: str) -> ParsedDoc:
    return ParsedDoc(text=text, pages=_single_page(text), headings=markdown_headings(text))


def parse_plain(text: str) -> ParsedDoc:
    return ParsedDoc(text=text, pages=_single_page(text))


_DROP = ("script", "style", "nav", "noscript", "head", "template")
_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_BLOCKS = frozenset(
    "address article aside blockquote body dd details div dl dt fieldset figcaption figure "
    "footer form header hr html li main ol p pre section summary table tbody td tfoot th "
    "thead tr ul".split()
)


def parse_html(html: str) -> ParsedDoc:
    """Visible text as blocks separated by blank lines; h1-h6 become headings."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_DROP):
        tag.decompose()

    blocks: list[tuple[str, int | None]] = []  # (text, heading level or None)
    buf: list[str] = []

    def flush() -> None:
        text = " ".join("".join(buf).split())
        buf.clear()
        if text:
            blocks.append((text, None))

    def walk(node: Tag) -> None:
        for child in node.children:
            if type(child) is NavigableString:  # excludes comments, doctype, CDATA
                buf.append(str(child))
            elif isinstance(child, Tag):
                if child.name in _HEADINGS:
                    flush()
                    title = " ".join(child.get_text(" ").split())
                    if title:
                        blocks.append((title, _HEADINGS[child.name]))
                elif child.name == "br":
                    buf.append(" ")
                elif child.name in _BLOCKS:
                    flush()
                    walk(child)
                    flush()
                else:
                    walk(child)

    walk(soup)
    flush()

    parts: list[str] = []
    headings: list[Heading] = []
    offset = 0
    for text, level in blocks:
        if parts:
            offset += 2
        if level is not None:
            headings.append(Heading(level, text, offset))
        parts.append(text)
        offset += len(text)
    out = "\n\n".join(parts)
    return ParsedDoc(text=out, pages=_single_page(out), headings=headings)
