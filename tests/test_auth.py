import httpx
import pytest
from conftest import ADMIN_DSN

from omni_rag.api.main import create_app
from omni_rag.auth import authenticate, generate_key, hash_key
from omni_rag.cli import create_key, create_workspace
from omni_rag.storage import LocalStorage


@pytest.fixture
async def client(pool, tmp_path):
    app = create_app(pool=pool, storage=LocalStorage(tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def test_generated_keys_are_unique_and_prefixed():
    a, b = generate_key(), generate_key()
    assert a != b and a.startswith("orag_") and len(hash_key(a)) == 64


async def test_authenticate_resolves_workspace(pool, workspace):
    ctx = await authenticate(pool, workspace.api_key)
    assert ctx is not None and ctx.workspace_id == workspace.id
    assert ctx.rate_limit_per_min == 60
    assert await authenticate(pool, "orag_not-a-real-key") is None
    assert await authenticate(pool, "wrong-prefix") is None


async def test_healthz_needs_no_key(client):
    assert (await client.get("/healthz")).json() == {"status": "ok"}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer orag_bogus"},
        {"X-API-Key": "nope"},
        {"Authorization": "Basic x"},
    ],
)
async def test_missing_or_bad_key_is_401(client, headers):
    for path in ("/documents", "/configs"):
        assert (await client.get(path, headers=headers)).status_code == 401


async def test_both_header_forms_work(client, workspace):
    bearer = {"Authorization": f"Bearer {workspace.api_key}"}
    assert (await client.get("/documents", headers=bearer)).status_code == 200
    assert (
        await client.get("/documents", headers={"X-API-Key": workspace.api_key})
    ).status_code == 200


async def test_revoked_key_is_401(client, workspace, admin_conn):
    headers = {"Authorization": f"Bearer {workspace.api_key}"}
    assert (await client.get("/documents", headers=headers)).status_code == 200
    await admin_conn.execute(
        "update api_keys set revoked_at = now() where workspace_id = $1", workspace.id
    )
    assert (await client.get("/documents", headers=headers)).status_code == 401


async def test_cli_bootstrap_creates_working_keys(pool, _database):
    workspace_id, key = await create_workspace(ADMIN_DSN, "cli-test")
    second = await create_key(ADMIN_DSN, workspace_id, "second")
    for k in (key, second):
        ctx = await authenticate(pool, k)
        assert ctx is not None and ctx.workspace_id == workspace_id
