"""Gold evidence: quoted passages that say where an answer is.

Evidence is `{document_id, page, passage}`. It never names chunks, so the same
eval set scores every chunker and parser. A passage has to occur in the
document's parsed text, otherwise no retrieved chunk could ever match it.
"""

from typing import Any
from uuid import UUID

import asyncpg
from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    document_id: UUID
    page: int | None = Field(default=None, ge=1)
    passage: str = Field(min_length=1, max_length=20_000)


class EvidenceError(ValueError):
    pass


def _squash(text: str) -> str:
    return " ".join(text.split())


async def validate_evidence(
    conn: asyncpg.Connection, items: list[EvidenceItem]
) -> list[dict[str, Any]]:
    """Check each item against this workspace's documents (the connection is
    workspace-scoped, so another workspace's document simply is not found).
    Returns the evidence as stored. Raises EvidenceError with a client-safe message."""
    out: list[dict[str, Any]] = []
    for n, item in enumerate(items, start=1):
        passage = item.passage.strip()
        if not passage:
            raise EvidenceError(f"gold_evidence[{n}]: passage is empty")
        if not await conn.fetchval("select 1 from documents where id = $1", item.document_id):
            raise EvidenceError(f"gold_evidence[{n}]: document not found")
        texts = await conn.fetch(
            "select text from parsed_docs where document_id = $1", item.document_id
        )
        if not texts:
            raise EvidenceError(
                f"gold_evidence[{n}]: the document has not been parsed yet; build an index or"
                " generate cases first"
            )
        needle = _squash(passage)
        if not any(needle in _squash(r["text"]) for r in texts):
            raise EvidenceError(
                f"gold_evidence[{n}]: passage does not occur in the document's text"
            )
        out.append({"document_id": str(item.document_id), "page": item.page, "passage": passage})
    return out
