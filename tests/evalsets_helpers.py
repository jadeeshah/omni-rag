"""Shared builders for the eval set tests."""

import hashlib
import json
from uuid import UUID

from omni_rag.config_spec import ParserSpec, PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.jobs import create_job
from omni_rag.parsers import get_parser
from omni_rag.types import LLMResult, ParsedDoc

PARSER_HASH = PipelineSpec().parser_config_hash

TOPICS = {
    "Backups": (
        "Database backups are taken every night at two in the morning by the operations team. "
        "Each backup is copied to a second region before the working day starts. "
        "Restores are rehearsed on the first Monday of every quarter so the procedure stays "
        "familiar. Anyone who finds a failed backup must open an incident within one hour. "
    ),
    "Oncall": (
        "The oncall engineer rotates every Tuesday at ten in the morning after the handover call. "
        "Pages must be acknowledged within fifteen minutes during the working week. "
        "A secondary engineer covers the rotation whenever the primary is travelling abroad. "
        "Swaps between engineers are recorded in the shared calendar at least two days ahead. "
    ),
    "Expenses": (
        "Receipts for travel expenses must be submitted within thirty days of the trip ending. "
        "Meals are reimbursed up to a daily limit that the finance team reviews each January. "
        "Train tickets should be booked in standard class unless the journey exceeds four hours. "
        "Claims above the limit need written approval from a director before they are paid. "
    ),
}


def markdown_doc(title: str, repeat: int = 2) -> bytes:
    parts = [f"# {title}\n"]
    for name, text in TOPICS.items():
        parts.append(
            f"## {name}\n\n" + "\n\n".join(f"{title} note {i + 1}. {text}" for i in range(repeat))
        )
    return ("\n\n".join(parts) + "\n").encode()


def parse_markdown(data: bytes) -> ParsedDoc:
    return get_parser(ParserSpec()).parse(data, "text/markdown")


async def add_document(
    pool, ws_id, data: bytes, name: str = "doc.md", *, parsed: bool = True
) -> UUID:
    """Insert a document row and, unless parsed=False, its parsed text under the default parser."""
    digest = hashlib.sha256(data + name.encode()).hexdigest()
    async with workspace_tx(pool, ws_id) as conn:
        doc_id = await conn.fetchval(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, $2, $3, 'text/markdown', $4, $5) returning id",
            ws_id,
            name,
            "mem://" + digest,
            digest,
            len(data),
        )
        if parsed:
            doc = parse_markdown(data)
            await conn.execute(
                "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text,"
                " layout_json) values ($1, $2, $3, $4, $5::jsonb)",
                ws_id,
                doc_id,
                PARSER_HASH,
                doc.text,
                json.dumps(doc.layout_json()),
            )
    return doc_id


async def add_eval_set(pool, ws_id, name: str = "main") -> UUID:
    async with workspace_tx(pool, ws_id) as conn:
        return await conn.fetchval(
            "insert into eval_sets (workspace_id, name) values ($1, $2) returning id", ws_id, name
        )


async def add_generate_job(pool, ws_id, eval_set_id, **overrides) -> UUID:
    payload = {
        "eval_set_id": str(eval_set_id),
        "n_passages": 4,
        "questions_per_passage": 1,
        "seed": 7,
        "passage_words": 40,
        "parser": {"name": "pypdf"},
        "generator": {"provider": "fake", "model": "fake"},
    } | overrides
    return await create_job(pool, ws_id, "generate_eval_cases", payload)


async def finish_job(pool, ws_id, job_id) -> None:
    """Mark a job done, as the worker task would; an eval set takes one active job at a time."""
    async with workspace_tx(pool, ws_id) as conn:
        await conn.execute(
            "update jobs set status = 'succeeded', finished_at = now() where id = $1", job_id
        )


async def cases_of(pool, ws_id, eval_set_id) -> list[dict]:
    async with workspace_tx(pool, ws_id) as conn:
        rows = await conn.fetch(
            "select * from eval_cases where eval_set_id = $1 order by created_at, id", eval_set_id
        )
    out = []
    for r in rows:
        d = dict(r)
        d["gold"] = json.loads(d["gold_evidence_json"])
        d["meta"] = json.loads(d["metadata_json"])
        out.append(d)
    return out


class MemStorage:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes, content_type: str) -> str:
        self.files["mem://" + key] = data
        return "mem://" + key

    async def get(self, source_uri: str) -> bytes:
        return self.files[source_uri]

    async def delete(self, source_uri: str) -> None:
        self.files.pop(source_uri, None)


class ScriptedWriter:
    """An LLM stand-in whose reply is computed by `reply(passage_text, call_number, system)`."""

    model = "scripted"

    def __init__(self, reply) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    async def complete(self, system: str, user: str, *, max_tokens: int, temperature: float):
        self.calls.append((system, user))
        passage = user.split("\n", 1)[1].rsplit("\n", 1)[0]
        text = self.reply(passage, len(self.calls), system)
        if isinstance(text, Exception):
            raise text
        return LLMResult(text=text, input_tokens=10, output_tokens=5, cost_usd=0.001)


def items_json(*pairs: tuple[str, str]) -> str:
    return json.dumps({"items": [{"question": q, "reference_answer": a} for q, a in pairs]})
