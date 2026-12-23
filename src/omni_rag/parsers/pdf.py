"""PDF engines: pypdf (plain text extraction) and docling (layout-aware)."""

from functools import lru_cache
from io import BytesIO
from typing import Any

from pypdf import PdfReader

from omni_rag.parsers.text import markdown_headings
from omni_rag.types import PageSpan, ParsedDoc

PAGE_SEPARATOR = "\n\n"


def _join_pages(page_texts: list[tuple[int, str]]) -> tuple[str, list[PageSpan]]:
    parts: list[str] = []
    spans: list[PageSpan] = []
    offset = 0
    for i, (page_no, text) in enumerate(page_texts):
        if i:
            offset += len(PAGE_SEPARATOR)
        spans.append(PageSpan(page_no, offset, offset + len(text)))
        parts.append(text)
        offset += len(text)
    return PAGE_SEPARATOR.join(parts), spans


def parse_pdf_pypdf(data: bytes) -> ParsedDoc:
    reader = PdfReader(BytesIO(data))
    texts = [(n, page.extract_text() or "") for n, page in enumerate(reader.pages, start=1)]
    text, pages = _join_pages(texts)
    return ParsedDoc(text=text, pages=pages)


@lru_cache(maxsize=1)
def _docling_converter() -> Any:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            "The 'docling' parser needs the optional docling dependency. "
            "Install it with: uv sync --extra docling  (or pip install 'omni-rag[docling]')"
        ) from exc
    return DocumentConverter()


def parse_pdf_docling(data: bytes) -> ParsedDoc:
    """Convert to Markdown with docling, keeping tables and headings.

    Pages are exported one at a time so page spans are exact; if the installed
    docling cannot export per page, the document is exported whole and carries
    no page spans.
    """
    converter = _docling_converter()
    from docling.datamodel.base_models import DocumentStream

    result = converter.convert(DocumentStream(name="document.pdf", stream=BytesIO(data)))
    doc = result.document
    try:
        page_texts = [(int(n), doc.export_to_markdown(page_no=n)) for n in sorted(doc.pages)]
    except (TypeError, AttributeError):
        page_texts = []
    if page_texts:
        text, pages = _join_pages(page_texts)
    else:
        text, pages = doc.export_to_markdown(), []
    return ParsedDoc(text=text, pages=pages, headings=markdown_headings(text))
