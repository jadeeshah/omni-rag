"""Document upload, listing and deletion. Uploads are idempotent on content hash."""

import hashlib
import logging
import re
from pathlib import PurePath
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response, UploadFile, status

from omni_rag.api.deps import AppSettings, Auth, Pool, Store, not_found, record
from omni_rag.config_spec import VectorStoreSpec
from omni_rag.db import workspace_tx
from omni_rag.vectorstores import get_vector_store

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

# Readiness depends on the config, so it is reported by GET /configs/{id}/index,
# not here.
COLUMNS = "id, filename, mime_type, content_hash, size_bytes, created_at"
ALLOWED_TYPES = {
    "application/pdf": "application/pdf",
    "text/markdown": "text/markdown",
    "text/x-markdown": "text/markdown",
    "text/plain": "text/plain",
    "text/html": "text/html",
}
EXTENSION_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
}
# Types clients send when they don't know better; the extension is more reliable.
GENERIC_TYPES = {"", "application/octet-stream", "text/plain"}


def resolve_mime_type(declared: str | None, filename: str) -> str | None:
    declared = (declared or "").split(";")[0].strip().lower()
    by_extension = EXTENSION_TYPES.get(PurePath(filename).suffix.lower())
    if declared in GENERIC_TYPES and by_extension:
        return by_extension
    return ALLOWED_TYPES.get(declared)


def safe_filename(filename: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", PurePath(filename).name).strip("._")
    return name[:200] or "file"


@router.post("")
async def upload_document(
    file: UploadFile, response: Response, auth: Auth, pool: Pool, storage: Store, cfg: AppSettings
) -> dict[str, Any]:
    filename = file.filename or "file"
    mime_type = resolve_mime_type(file.content_type, filename)
    if mime_type is None:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "supported types: PDF, Markdown, plain text, HTML",
        )
    # UploadGuard has already bounded the request; this is the exact per-file limit.
    # The size is known from the spooled upload, so an oversized file is never read.
    too_large = HTTPException(413, f"file exceeds {cfg.max_upload_bytes} bytes")
    if file.size is not None and file.size > cfg.max_upload_bytes:
        raise too_large
    data = await file.read(cfg.max_upload_bytes + 1)
    if len(data) > cfg.max_upload_bytes:
        raise too_large
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "file is empty")
    content_hash = hashlib.sha256(data).hexdigest()
    existing_sql = f"select {COLUMNS} from documents where content_hash = $1"

    async with workspace_tx(pool, auth.workspace_id) as conn:
        existing = await conn.fetchrow(existing_sql, content_hash)
    if existing is None:
        # Same content always maps to the same key, so a concurrent duplicate
        # upload overwrites identical bytes and loses the insert race harmlessly.
        key = f"{auth.workspace_id}/{content_hash}/{safe_filename(filename)}"
        source_uri = await storage.put(key, data, mime_type)
        async with workspace_tx(pool, auth.workspace_id) as conn:
            created = await conn.fetchrow(
                "insert into documents (workspace_id, filename, source_uri, mime_type,"
                " content_hash, size_bytes) values ($1, $2, $3, $4, $5, $6)"
                f" on conflict (workspace_id, content_hash) do nothing returning {COLUMNS}",
                auth.workspace_id,
                filename,
                source_uri,
                mime_type,
                content_hash,
                len(data),
            )
            if created is not None:
                response.status_code = status.HTTP_201_CREATED
                return {**record(created), "duplicate": False}
            existing = await conn.fetchrow(existing_sql, content_hash)
    return {**record(existing), "duplicate": True}


@router.get("")
async def list_documents(auth: Auth, pool: Pool) -> list[dict[str, Any]]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        rows = await conn.fetch(f"select {COLUMNS} from documents order by created_at desc, id")
    return [record(r) for r in rows]


@router.get("/{document_id}")
async def get_document(document_id: UUID, auth: Auth, pool: Pool) -> dict[str, Any]:
    async with workspace_tx(pool, auth.workspace_id) as conn:
        row = await conn.fetchrow(f"select {COLUMNS} from documents where id = $1", document_id)
    if row is None:
        raise not_found("document")
    return record(row)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, auth: Auth, pool: Pool, storage: Store) -> None:
    """Order: vectors in external stores, then the row, then the stored file.

    pgvector vectors go with the row (foreign-key cascade). Vectors in an
    external store do not, so they are removed first: if that store cannot be
    reached the request fails with 503 and the document stays, rather than the
    row vanishing while its vectors live on. Deleting again is safe.
    """
    async with workspace_tx(pool, auth.workspace_id) as conn:
        if not await conn.fetchval("select 1 from documents where id = $1", document_id):
            raise not_found("document")
        # Stores of every config that was ever built in this workspace.
        store_names = await conn.fetch(
            "select distinct coalesce(c.spec_json->'vector_store'->>'name', 'pgvector') as name"
            " from pipeline_configs c join indexes i on i.config_id = c.id"
        )
    for row in store_names:
        if row["name"] == "pgvector":
            continue
        try:
            store = get_vector_store(VectorStoreSpec(name=row["name"]), pool=pool)
            await store.delete_documents(auth.workspace_id, [document_id])
        except Exception as exc:
            logger.exception("could not delete vectors of %s from %s", document_id, row["name"])
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"vector store {row['name']!r} is not available; the document was not deleted",
            ) from exc
    async with workspace_tx(pool, auth.workspace_id) as conn:
        source_uri = await conn.fetchval(
            "delete from documents where id = $1 returning source_uri", document_id
        )
    if source_uri is None:
        raise not_found("document")
    await storage.delete(source_uri)
