"""Apply SQL migrations in order. Run as the owner role (ADMIN_DATABASE_URL)."""

import asyncio
from pathlib import Path

import asyncpg

from omni_rag.settings import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def _pending(migrations_dir: Path, done: set[str]) -> list[tuple[str, str]]:
    paths = sorted(migrations_dir.glob("*.sql"))
    return [(p.name, p.read_text()) for p in paths if p.name not in done]


async def ensure_app_role(conn: asyncpg.Connection, password: str) -> None:
    exists = await conn.fetchval("select 1 from pg_roles where rolname = 'rag_app'")
    quoted = password.replace("'", "''")
    if exists:
        await conn.execute(f"alter role rag_app with login password '{quoted}'")
    else:
        await conn.execute(f"create role rag_app with login password '{quoted}'")


async def migrate(
    admin_dsn: str, app_password: str, migrations_dir: Path = MIGRATIONS_DIR
) -> list[str]:
    conn = await asyncpg.connect(admin_dsn)
    applied_now: list[str] = []
    try:
        await ensure_app_role(conn, app_password)
        await conn.execute(
            "create table if not exists schema_migrations ("
            "name text primary key, applied_at timestamptz not null default now())"
        )
        done = {r["name"] for r in await conn.fetch("select name from schema_migrations")}
        pending = _pending(migrations_dir, done)
        for name, sql in pending:
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute("insert into schema_migrations (name) values ($1)", name)
            applied_now.append(name)
    finally:
        await conn.close()
    return applied_now


def main() -> None:
    s = get_settings()
    applied = asyncio.run(migrate(s.admin_database_url, s.app_db_password))
    print("applied:", ", ".join(applied) if applied else "nothing (up to date)")


if __name__ == "__main__":
    main()
