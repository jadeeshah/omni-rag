"""Gold evidence: quoted passages that say where an answer is.

Evidence is `{document_id, page, passage}`. It never names chunks, so the same
eval set scores every chunker and parser.

What makes a passage acceptable:
- it holds at least two letters or digits (a lone letter or a bare symbol pins
  nothing down), in any script;
- it occurs in the document's parsed text under at least one parser, otherwise
  no retrieved chunk could ever match it;
- it can be located. Short exact facts are welcome ("Paris", "2019", "42%"),
  but a passage that occurs more than once in the document is ambiguous on its
  own, so the request must then name a page it occurs on. A given page is
  always checked; a missing page is filled in when the passage occurs once.
"""

import json
import re
from bisect import bisect_right
from typing import Any
from uuid import UUID

import asyncpg
from pydantic import BaseModel, Field, field_validator

from omni_rag.textcheck import checked_text

MIN_PASSAGE_ALNUM = 2
_ALNUM = re.compile(r"[^\W_]")


class EvidenceItem(BaseModel):
    document_id: UUID
    page: int | None = Field(default=None, ge=1)
    passage: str = Field(min_length=1, max_length=20_000)

    @field_validator("passage")
    @classmethod
    def _storable(cls, value: str) -> str:
        return checked_text(value, "passage")


class EvidenceError(ValueError):
    pass


def passage_pattern(passage: str) -> re.Pattern[str]:
    """Matches the passage with any run of whitespace where it has whitespace."""
    return re.compile(r"\s+".join(re.escape(word) for word in passage.split()))


def pages_of_matches(
    text: str, pages: list[list[int]], pattern: re.Pattern[str]
) -> tuple[int, list[int]]:
    """How many times the passage occurs in `text`, and the page each occurrence
    starts on (in order of occurrence; empty when the parser recorded no pages)."""
    starts = [m.start() for m in pattern.finditer(text)]
    if not starts or not pages:
        return len(starts), []
    spans = sorted((int(start), int(page)) for page, start, _end in pages)
    offsets = [start for start, _ in spans]
    found: list[int] = []
    for start in starts:
        page = spans[max(bisect_right(offsets, start) - 1, 0)][1]
        if page not in found:
            found.append(page)
    return len(starts), found


async def validate_evidence(
    conn: asyncpg.Connection, items: list[EvidenceItem]
) -> list[dict[str, Any]]:
    """Check each item against this workspace's documents (the connection is
    workspace-scoped, so another workspace's document simply is not found) by
    the rules in the module docstring. Returns the evidence as stored.
    Raises EvidenceError with a client-safe message."""
    out: list[dict[str, Any]] = []
    for n, item in enumerate(items, start=1):
        passage = item.passage.strip()
        if not passage:
            raise EvidenceError(f"gold_evidence[{n}]: passage is empty")
        if len(_ALNUM.findall(passage)) < MIN_PASSAGE_ALNUM:
            raise EvidenceError(
                f"gold_evidence[{n}]: passage needs at least {MIN_PASSAGE_ALNUM} letters or digits"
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
        occurrences = 0  # the most times it occurs under any one parser
        pages: list[int] = []
        for row in parsed:
            layout = json.loads(row["layout_json"])
            count, on_pages = pages_of_matches(row["text"], layout.get("pages", []), pattern)
            occurrences = max(occurrences, count)
            pages += [p for p in on_pages if p not in pages]
        if not occurrences:
            raise EvidenceError(
                f"gold_evidence[{n}]: passage does not occur in the document's text"
            )
        page = item.page
        if page is not None:
            if not pages:
                raise EvidenceError(
                    f"gold_evidence[{n}]: this document has no page information; leave page out"
                )
            if page not in pages:
                raise EvidenceError(
                    f"gold_evidence[{n}]: passage does not occur on page {page} (found on page"
                    f" {_listed(pages)})"
                )
        elif occurrences > 1:
            where = (
                f"give the page it is meant on (it occurs on page {_listed(pages)})"
                if pages
                else "quote a longer passage (this document has no page information)"
            )
            raise EvidenceError(
                f"gold_evidence[{n}]: passage is ambiguous: it occurs {occurrences} times in the"
                f" document; {where}"
            )
        else:
            page = pages[0] if pages else None
        out.append({"document_id": str(item.document_id), "page": page, "passage": passage})
    return out


def _listed(pages: list[int]) -> str:
    return ", ".join(str(p) for p in sorted(pages))
