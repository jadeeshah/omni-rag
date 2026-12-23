"""Shared fixtures: a real Postgres with pgvector, migrated once per session.

Tests connect as the app role (RLS applies) unless they use `admin_conn`.
"""

import hashlib
import os
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from uuid import UUID

import asyncpg
import pytest

os.environ.setdefault("ENABLE_FAKE_PROVIDERS", "true")  # before settings are first read

from omni_rag.db import create_pool
from omni_rag.migrate import migrate

ADMIN_SERVER_DSN = os.environ.get(
    "TEST_ADMIN_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres"
)
TEST_DB = os.environ.get("TEST_DB_NAME", "omni_rag_test")
APP_PASSWORD = "rag_app_test"


def _swap_db(dsn: str, db: str) -> str:
    return dsn.rsplit("/", 1)[0] + "/" + db


ADMIN_DSN = _swap_db(ADMIN_SERVER_DSN, TEST_DB)
APP_DSN = _swap_db(ADMIN_SERVER_DSN, TEST_DB).replace(
    "//" + ADMIN_SERVER_DSN.split("//")[1].split("@")[0] + "@", f"//rag_app:{APP_PASSWORD}@"
)


@dataclass(frozen=True)
class Workspace:
    id: UUID
    api_key: str


@pytest.fixture(scope="session")
async def _database() -> AsyncIterator[None]:
    server = await asyncpg.connect(ADMIN_SERVER_DSN)
    await server.execute(f"drop database if exists {TEST_DB} with (force)")
    await server.execute(f"create database {TEST_DB}")
    await server.close()
    await migrate(ADMIN_DSN, APP_PASSWORD)
    yield


@pytest.fixture(scope="session")
async def pool(_database: None) -> AsyncIterator[asyncpg.Pool]:
    """Pool connected as the non-superuser app role."""
    p = await create_pool(APP_DSN)
    yield p
    await p.close()


@pytest.fixture
async def admin_conn(_database: None) -> AsyncIterator[asyncpg.Connection]:
    conn = await asyncpg.connect(ADMIN_DSN)
    yield conn
    await conn.close()


@pytest.fixture
async def make_workspace(
    admin_conn: asyncpg.Connection,
) -> Callable[[], Awaitable[Workspace]]:
    async def _make() -> Workspace:
        ws_id = await admin_conn.fetchval(
            "insert into workspaces (name) values ($1) returning id", "test-" + secrets.token_hex(4)
        )
        key = "orag_" + secrets.token_urlsafe(24)
        await admin_conn.execute(
            "insert into api_keys (workspace_id, key_hash) values ($1, $2)",
            ws_id,
            hashlib.sha256(key.encode()).hexdigest(),
        )
        return Workspace(id=ws_id, api_key=key)

    return _make


@pytest.fixture
async def workspace(make_workspace: Callable[[], Awaitable[Workspace]]) -> Workspace:
    return await make_workspace()


@pytest.fixture
def qdrant_memory(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Qdrant in the client's embedded in-memory mode, fresh for each test."""
    from omni_rag.settings import get_settings
    from omni_rag.vectorstores import qdrant

    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", None)
    monkeypatch.setattr(settings, "qdrant_location", ":memory:")
    qdrant.reset_clients()
    yield
    qdrant.reset_clients()
