from uuid import uuid4

import httpx
import pytest

from omni_rag.api.main import create_app
from omni_rag.config_spec import PipelineSpec
from omni_rag.storage import LocalStorage


@pytest.fixture
async def client(pool, tmp_path):
    app = create_app(pool=pool, storage=LocalStorage(tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def auth(ws):
    return {"Authorization": f"Bearer {ws.api_key}"}


SPEC = {"chunker": {"name": "fixed", "size": 256, "overlap": 32}, "retriever": {"top_k": 8}}


async def test_create_fills_defaults_and_reports_stage_hashes(client, workspace):
    resp = await client.post("/configs", headers=auth(workspace), json={"name": "c1", "spec": SPEC})
    assert resp.status_code == 201
    cfg = resp.json()
    expected = PipelineSpec.model_validate(SPEC)
    assert cfg["name"] == "c1" and cfg["spec"] == expected.canonical()
    assert cfg["spec"]["parser"] == {"name": "pypdf"}  # default filled in
    assert cfg["spec_hash"] == expected.spec_hash
    assert cfg["parser_config_hash"] == expected.parser_config_hash
    assert cfg["chunk_config_hash"] == expected.chunk_config_hash

    fetched = await client.get(f"/configs/{cfg['id']}", headers=auth(workspace))
    assert fetched.json() == cfg
    assert (await client.get("/configs", headers=auth(workspace))).json() == [cfg]


async def test_same_spec_is_idempotent_and_keeps_first_name(client, workspace):
    first = await client.post("/configs", headers=auth(workspace), json={"name": "a", "spec": SPEC})
    # Same spec written with defaults spelled out and a different name.
    explicit = PipelineSpec.model_validate(SPEC).canonical()
    again = await client.post(
        "/configs", headers=auth(workspace), json={"name": "b", "spec": explicit}
    )
    assert (first.status_code, again.status_code) == (201, 200)
    assert again.json() == first.json()
    assert len((await client.get("/configs", headers=auth(workspace))).json()) == 1


async def test_different_spec_creates_a_new_config_sharing_stage_hashes(client, workspace):
    a = (
        await client.post("/configs", headers=auth(workspace), json={"name": "a", "spec": SPEC})
    ).json()
    changed = {**SPEC, "retriever": {"top_k": 20}}
    resp = await client.post(
        "/configs", headers=auth(workspace), json={"name": "b", "spec": changed}
    )
    b = resp.json()
    assert resp.status_code == 201 and b["id"] != a["id"] and b["spec_hash"] != a["spec_hash"]
    assert b["chunk_config_hash"] == a["chunk_config_hash"]  # chunks are reused


@pytest.mark.parametrize(
    "body",
    [
        {"name": "x", "spec": {"chunker": {"name": "nope"}}},
        {"name": "x", "spec": {"chunker": {"size": 100, "overlap": 100}}},
        {"name": "x", "spec": {"unknown_stage": {}}},
        {"name": "x", "spec": {"retriever": {"top_k": 0}}},
        {"name": "", "spec": {}},
        {"spec": {}},
    ],
)
async def test_invalid_config_is_422(client, workspace, body):
    assert (await client.post("/configs", headers=auth(workspace), json=body)).status_code == 422
    assert (await client.get("/configs", headers=auth(workspace))).json() == []


async def test_other_workspace_cannot_see_config(client, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    cfg = (await client.post("/configs", headers=auth(a), json={"name": "a", "spec": SPEC})).json()
    assert (await client.get("/configs", headers=auth(b))).json() == []
    assert (await client.get(f"/configs/{cfg['id']}", headers=auth(b))).status_code == 404
    # The same spec in another workspace is that workspace's own config.
    other = await client.post("/configs", headers=auth(b), json={"name": "b", "spec": SPEC})
    assert other.status_code == 201 and other.json()["id"] != cfg["id"]


async def test_unknown_config_is_404(client, workspace):
    assert (await client.get(f"/configs/{uuid4()}", headers=auth(workspace))).status_code == 404
