import hashlib
from uuid import uuid4

import httpx
import pytest

from omni_rag.api.main import create_app
from omni_rag.api.routes_documents import resolve_mime_type, safe_filename
from omni_rag.db import workspace_tx
from omni_rag.storage import LocalStorage


@pytest.fixture
async def app(pool, tmp_path):
    return create_app(pool=pool, storage=LocalStorage(tmp_path))


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def auth(ws):
    return {"Authorization": f"Bearer {ws.api_key}"}


async def upload(client, ws, name="notes.md", data=b"# Title\n\nbody", ctype="text/markdown"):
    return await client.post("/documents", headers=auth(ws), files={"file": (name, data, ctype)})


def stored_files(tmp_path):
    return [p for p in tmp_path.rglob("*") if p.is_file()]


async def test_upload_stores_file_and_row(client, workspace, tmp_path):
    data = b"# Title\n\nbody"
    resp = await upload(client, workspace, data=data)
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["duplicate"] is False
    # Readiness is per config (GET /configs/{id}/index), so documents carry no status.
    assert "status" not in doc and "error" not in doc
    assert doc["mime_type"] == "text/markdown" and doc["size_bytes"] == len(data)
    assert doc["content_hash"] == hashlib.sha256(data).hexdigest()
    [path] = stored_files(tmp_path)
    assert path.read_bytes() == data
    assert path.relative_to(tmp_path).parts[:2] == (str(workspace.id), doc["content_hash"])

    assert (await client.get(f"/documents/{doc['id']}", headers=auth(workspace))).json()[
        "id"
    ] == doc["id"]
    listed = (await client.get("/documents", headers=auth(workspace))).json()
    assert [d["id"] for d in listed] == [doc["id"]]


async def test_duplicate_upload_is_a_no_op(client, workspace, tmp_path):
    first = await upload(client, workspace)
    again = await upload(client, workspace, name="renamed.md")
    assert first.status_code == 201 and again.status_code == 200
    assert again.json()["duplicate"] is True
    assert again.json()["id"] == first.json()["id"]
    assert again.json()["filename"] == "notes.md"
    assert len(stored_files(tmp_path)) == 1
    assert len((await client.get("/documents", headers=auth(workspace))).json()) == 1


async def test_same_content_in_two_workspaces_is_two_documents(client, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    ra, rb = await upload(client, a), await upload(client, b)
    assert ra.status_code == rb.status_code == 201
    assert ra.json()["id"] != rb.json()["id"]


@pytest.mark.parametrize(
    ("name", "ctype"),
    [
        ("photo.png", "image/png"),
        ("data.csv", "text/csv"),
        ("blob.bin", "application/octet-stream"),
        ("sneaky.pdf", "image/png"),
    ],
)
async def test_unsupported_type_is_415(client, workspace, tmp_path, name, ctype):
    assert (await upload(client, workspace, name=name, ctype=ctype)).status_code == 415
    assert stored_files(tmp_path) == []


async def test_oversize_is_413_and_empty_is_400(app, client, workspace, tmp_path):
    app.state.settings = app.state.settings.model_copy(update={"max_upload_bytes": 10})
    assert (await upload(client, workspace, data=b"x" * 11)).status_code == 413
    assert (await upload(client, workspace, data=b"x" * 10)).status_code == 201
    assert (await upload(client, workspace, data=b"")).status_code == 400
    assert len(stored_files(tmp_path)) == 1


class CountingBody:
    """A multipart upload streamed in 64 KiB pieces that records how much was pulled."""

    BOUNDARY = "orag-test-boundary"
    PIECE = 64 * 1024

    def __init__(self, file_bytes: int) -> None:
        self.file_bytes = file_bytes
        self.pulled = 0

    @property
    def content_type(self) -> str:
        return f"multipart/form-data; boundary={self.BOUNDARY}"

    async def __aiter__(self):
        head = (
            f"--{self.BOUNDARY}\r\n"
            'Content-Disposition: form-data; name="file"; filename="big.txt"\r\n'
            "Content-Type: text/plain\r\n\r\n"
        ).encode()
        self.pulled += len(head)
        yield head
        sent = 0
        while sent < self.file_bytes:
            piece = b"x" * min(self.PIECE, self.file_bytes - sent)
            sent += len(piece)
            self.pulled += len(piece)
            yield piece
        tail = f"\r\n--{self.BOUNDARY}--\r\n".encode()
        self.pulled += len(tail)
        yield tail


FIVE_MB = 5 * 1024 * 1024


async def _post_stream(client, body: CountingBody, headers: dict[str, str]):
    return await client.post(
        "/documents", content=body, headers={"Content-Type": body.content_type, **headers}
    )


async def test_unauthenticated_upload_is_rejected_before_the_body_is_read(client, tmp_path):
    for headers in ({}, {"Authorization": "Bearer orag_not-a-real-key"}, {"X-API-Key": "nope"}):
        body = CountingBody(FIVE_MB)
        resp = await _post_stream(client, body, headers)
        assert resp.status_code == 401
        assert body.pulled == 0
    assert stored_files(tmp_path) == []


async def test_declared_oversize_upload_is_rejected_before_the_body_is_read(
    app, client, workspace, tmp_path
):
    app.state.settings = app.state.settings.model_copy(update={"max_upload_bytes": 1000})
    body = CountingBody(FIVE_MB)
    resp = await _post_stream(
        client, body, {**auth(workspace), "Content-Length": str(FIVE_MB + 200)}
    )
    assert resp.status_code == 413 and "1000 bytes" in resp.json()["detail"]
    assert body.pulled == 0
    assert stored_files(tmp_path) == []


async def test_streamed_oversize_upload_is_cut_off_at_the_limit(app, client, workspace, tmp_path):
    """No Content-Length (chunked): reading stops once the limit is passed."""
    from omni_rag.api.upload_guard import MULTIPART_OVERHEAD

    app.state.settings = app.state.settings.model_copy(update={"max_upload_bytes": 1000})
    body = CountingBody(FIVE_MB)
    resp = await _post_stream(client, body, auth(workspace))
    assert resp.status_code == 413
    assert 0 < body.pulled <= 1000 + MULTIPART_OVERHEAD + 2 * CountingBody.PIECE
    assert body.pulled < FIVE_MB / 10
    assert stored_files(tmp_path) == []


async def test_streamed_upload_within_the_limit_still_works(client, workspace, tmp_path):
    body = CountingBody(200_000)
    resp = await _post_stream(client, body, auth(workspace))
    assert resp.status_code == 201 and resp.json()["size_bytes"] == 200_000
    assert len(stored_files(tmp_path)) == 1


def test_mime_type_resolution():
    assert resolve_mime_type("application/pdf", "a.pdf") == "application/pdf"
    assert resolve_mime_type("application/octet-stream", "a.PDF") == "application/pdf"
    assert resolve_mime_type("text/plain; charset=utf-8", "readme.md") == "text/markdown"
    assert resolve_mime_type("text/plain", "notes") == "text/plain"
    assert resolve_mime_type(None, "page.htm") == "text/html"
    assert resolve_mime_type("text/x-markdown", "a") == "text/markdown"
    assert resolve_mime_type(None, "archive.zip") is None
    assert resolve_mime_type("image/png", "a.pdf") is None


def test_safe_filename_strips_paths_and_odd_characters():
    assert safe_filename("../../etc/pass wd.txt") == "pass_wd.txt"
    assert safe_filename("..") == "file"
    assert safe_filename("Q3 report (final).pdf") == "Q3_report_final_.pdf"


async def test_delete_removes_row_and_file(client, workspace, tmp_path):
    doc = (await upload(client, workspace)).json()
    assert (
        await client.delete(f"/documents/{doc['id']}", headers=auth(workspace))
    ).status_code == 204
    assert stored_files(tmp_path) == []
    assert (await client.get(f"/documents/{doc['id']}", headers=auth(workspace))).status_code == 404
    assert (
        await client.delete(f"/documents/{doc['id']}", headers=auth(workspace))
    ).status_code == 404
    # After deletion the same content can be uploaded again.
    assert (await upload(client, workspace)).status_code == 201


async def test_unknown_and_malformed_ids(client, workspace):
    assert (await client.get(f"/documents/{uuid4()}", headers=auth(workspace))).status_code == 404
    assert (await client.get("/documents/not-a-uuid", headers=auth(workspace))).status_code == 422


async def test_other_workspace_cannot_see_or_delete_document(client, make_workspace, tmp_path):
    a, b = await make_workspace(), await make_workspace()
    doc = (await upload(client, a)).json()
    assert (await client.get("/documents", headers=auth(b))).json() == []
    assert (await client.get(f"/documents/{doc['id']}", headers=auth(b))).status_code == 404
    assert (await client.delete(f"/documents/{doc['id']}", headers=auth(b))).status_code == 404
    assert len(stored_files(tmp_path)) == 1
    assert (await client.get(f"/documents/{doc['id']}", headers=auth(a))).status_code == 200


async def test_job_status_is_visible_only_to_its_workspace(client, pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    async with workspace_tx(pool, a.id) as conn:
        job_id = await conn.fetchval(
            "insert into jobs (workspace_id, kind) values ($1, 'ingest') returning id", a.id
        )
    resp = await client.get(f"/jobs/{job_id}", headers=auth(a))
    assert resp.status_code == 200
    job = resp.json()
    assert (job["kind"], job["status"], job["attempts"], job["max_attempts"]) == (
        "ingest",
        "queued",
        0,
        3,
    )
    assert job["error"] is None and job["started_at"] is None
    assert (await client.get(f"/jobs/{job_id}", headers=auth(b))).status_code == 404
    assert (await client.get(f"/jobs/{uuid4()}", headers=auth(a))).status_code == 404
