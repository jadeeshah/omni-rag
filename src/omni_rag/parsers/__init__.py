"""Parsers turn uploaded bytes into text plus layout (pages, headings).

`ParserSpec.name` picks the PDF engine only; Markdown, plain text and HTML are
parsed the same way under every config.
"""

from dataclasses import replace

from omni_rag.config_spec import ParserSpec
from omni_rag.parsers.pdf import parse_pdf_docling, parse_pdf_pypdf
from omni_rag.parsers.text import parse_html, parse_markdown, parse_plain
from omni_rag.types import ParsedDoc, Parser, UnsupportedMimeType

_PDF = {"application/pdf"}
_MARKDOWN = {"text/markdown", "text/x-markdown"}
_PLAIN = {"text/plain"}
_HTML = {"text/html", "application/xhtml+xml"}
SUPPORTED_MIME_TYPES = frozenset(_PDF | _MARKDOWN | _PLAIN | _HTML)


def normalize_mime(mime_type: str) -> str:
    return mime_type.split(";", 1)[0].strip().lower()


class DispatchingParser:
    def __init__(self, pdf_engine: str) -> None:
        self.pdf_engine = pdf_engine

    def parse(self, data: bytes, mime_type: str) -> ParsedDoc:
        return _without_nuls(self._parse(data, mime_type))

    def _parse(self, data: bytes, mime_type: str) -> ParsedDoc:
        mime = normalize_mime(mime_type)
        if mime in _PDF:
            return (
                parse_pdf_docling(data) if self.pdf_engine == "docling" else parse_pdf_pypdf(data)
            )
        text = data.decode("utf-8", errors="replace")
        if mime in _MARKDOWN:
            return parse_markdown(text)
        if mime in _PLAIN:
            return parse_plain(text)
        if mime in _HTML:
            return parse_html(text)
        raise UnsupportedMimeType(f"unsupported mime type: {mime_type!r}")


def _without_nuls(doc: ParsedDoc) -> ParsedDoc:
    """Postgres text and jsonb cannot store NUL. Swap each for U+FFFD, one
    character for one, so page spans and heading offsets stay valid."""
    if "\x00" not in doc.text and not any("\x00" in h.title for h in doc.headings):
        return doc
    return replace(
        doc,
        text=doc.text.replace("\x00", "\ufffd"),
        headings=[replace(h, title=h.title.replace("\x00", "\ufffd")) for h in doc.headings],
    )


def get_parser(spec: ParserSpec) -> Parser:
    return DispatchingParser(spec.name)


__all__ = ["SUPPORTED_MIME_TYPES", "DispatchingParser", "get_parser", "normalize_mime"]
