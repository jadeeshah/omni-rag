"""Database access. Tenant data is only ever touched through `workspace_tx`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

import asyncpg
from pgvector.asyncpg import register_vector


async def _init_conn(conn: asyncpg.Connection) -> None:
    await register_vector(conn)


async def create_pool(dsn: str, *, min_size: int = 1, max_size: int = 10) -> asyncpg.Pool:
    pool: asyncpg.Pool = await asyncpg.create_pool(
        dsn, min_size=min_size, max_size=max_size, init=_init_conn
    )
    return pool


@asynccontextmanager
async def workspace_tx(pool: asyncpg.Pool, workspace_id: UUID) -> AsyncIterator[asyncpg.Connection]:
    """One transaction scoped to one workspace.

    Sets `app.workspace_id` with transaction-local scope, which every RLS policy
    compares against. Outside this context the app role sees no tenant rows.
    """
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("select set_config('app.workspace_id', $1, true)", str(workspace_id))
        yield conn
