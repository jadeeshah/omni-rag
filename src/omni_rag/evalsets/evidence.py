"""Gold evidence: quoted passages that say where an answer is.

Evidence is `{document_id, page, passage}`. It never names chunks, so the same
eval set scores every chunker and parser. A passage has to occur in the
document's parsed text, otherwise no retrieved chunk could ever match it.
"""

import json
import re
from bisect import bisect_right
from typing import Any
from uuid import UUID

import asyncpg
from pydantic import BaseModel, Field

# A passage must carry at least this many letters or digits. One letter or a
# stray "of the" occurs in every document and pins nothing down, while short
# exact facts still pass: an identifier ("ZX-4417"), "42 days", a three-word
# quote. Counting letters and digits rather than words also works for text
# written without spaces.
MIN_PASSAGE_ALNUM = 6
_ALNUM = re.compile(r"[^\W_]")


class EvidenceItem(BaseModel):
    document_id: UUID
    page: int | None = Field(default=None, ge=1)
    passage: str = Field(min_length=1, max_length=20_000)


class EvidenceError(ValueError):
    pass


def passage_pattern(passage: str) -> re.Pattern[str]:
    """Matches the passage with any run of whitespace where it has whitespace."""
    return re.compile(r"\s+".join(re.escape(word) for word in passage.split()))


def pages_of_matches(
    text: str, pages: list[list[int]], pattern: re.Pattern[str]
) -> tuple[bool, list[int]]:
    """Whether the passage occurs in `text`, and the page each occurrence starts on
    (in order of occurrence; empty when the parser recorded no pages)."""
    starts = [m.start() for m in pattern.finditer(text)]
    if not starts or not pages:
        return bool(starts), []
    spans = sorted((int(start), int(page)) for page, start, _end in pages)
    offsets = [start for start, _ in spans]
    found: list[int] = []
    for start in starts:
        page = spans[max(bisect_right(offsets, start) - 1, 0)][1]
        if page not in found:
            found.append(page)
    return True, found


async def validate_evidence(
    conn: asyncpg.Connection, items: list[EvidenceItem]
) -> list[dict[str, Any]]:
    """Check each item against this workspace's documents (the connection is
    workspace-scoped, so another workspace's document simply is not found).

    The passage must occur in the document's parsed text under at least one
    parser. A given page must be one the passage occurs on; a missing page is
    filled in from where the passage is found. Returns the evidence as stored.
    Raises EvidenceError with a client-safe message."""
    out: list[dict[str, Any]] = []
    for n, item in enumerate(items, start=1):
        passage = item.passage.strip()
        if not passage:
            raise EvidenceError(f"gold_evidence[{n}]: passage is empty")
        if len(_ALNUM.findall(passage)) < MIN_PASSAGE_ALNUM:
            raise EvidenceError(
                f"gold_evidence[{n}]: passage is too short to identify a place in the document"
                f" (needs at least {MIN_PASSAGE_ALNUM} letters or digits)"
            )
        if not await conn.fetchval("select 1 from documents where id = $1", item.document_id):
            raise EvidenceError(f"gold_evidence[{n}]: document not found")
        parsed = await conn.fetch(
            "select text, layout_json from parsed_docs where document_id = $1"
            " order by created_at, id",
            item.document_id,
        )
        if not parsed:
            raise EvidenceError(
                f"gold_evidence[{n}]: the document has not been parsed yet; build an index or"
                " generate cases first"
            )
        pattern = passage_pattern(passage)
        occurs = False
        pages: list[int] = []
        for row in parsed:
            layout = json.loads(row["layout_json"])
            hit, on_pages = pages_of_matches(row["text"], layout.get("pages", []), pattern)
            occurs |= hit
            pages += [p for p in on_pages if p not in pages]
        if not occurs:
            raise EvidenceError(
                f"gold_evidence[{n}]: passage does not occur in the document's text"
            )
        page = item.page
        if page is None:
            page = pages[0] if pages else None
        elif not pages:
            raise EvidenceError(
                f"gold_evidence[{n}]: this document has no page information; leave page out"
            )
        elif page not in pages:
            listed = ", ".join(str(p) for p in sorted(pages))
            raise EvidenceError(
                f"gold_evidence[{n}]: passage does not occur on page {page} (found on page"
                f" {listed})"
            )
        out.append({"document_id": str(item.document_id), "page": page, "passage": passage})
    return out
