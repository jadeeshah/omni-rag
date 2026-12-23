"""`omnirag` command line: migrations, workspace/API-key bootstrap, dev server."""

import argparse
import asyncio
from uuid import UUID

import asyncpg

from omni_rag.auth import generate_key, hash_key
from omni_rag.migrate import migrate
from omni_rag.settings import get_settings


async def _create_key(conn: asyncpg.Connection, workspace_id: UUID, name: str) -> str:
    key = generate_key()
    await conn.execute(
        "insert into api_keys (workspace_id, name, key_hash) values ($1, $2, $3)",
        workspace_id,
        name,
        hash_key(key),
    )
    return key


async def create_workspace(admin_dsn: str, name: str) -> tuple[UUID, str]:
    conn = await asyncpg.connect(admin_dsn)
    try:
        async with conn.transaction():
            workspace_id: UUID = await conn.fetchval(
                "insert into workspaces (name) values ($1) returning id", name
            )
            return workspace_id, await _create_key(conn, workspace_id, "default")
    finally:
        await conn.close()


async def create_key(admin_dsn: str, workspace_id: UUID, name: str = "default") -> str:
    conn = await asyncpg.connect(admin_dsn)
    try:
        if not await conn.fetchval("select 1 from workspaces where id = $1", workspace_id):
            raise SystemExit(f"workspace {workspace_id} does not exist")
        return await _create_key(conn, workspace_id, name)
    finally:
        await conn.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="omnirag", description="Omni RAG admin commands")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate", help="apply pending SQL migrations")
    p = sub.add_parser("create-workspace", help="create a workspace and its first API key")
    p.add_argument("name")
    p = sub.add_parser("create-key", help="create another API key for a workspace")
    p.add_argument("workspace_id", type=UUID)
    p.add_argument("--name", default="default")
    p = sub.add_parser("serve", help="run the API server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "migrate":
        applied = asyncio.run(migrate(settings.admin_database_url, settings.app_db_password))
        print("applied:", ", ".join(applied) if applied else "nothing (up to date)")
    elif args.command == "create-workspace":
        workspace_id, key = asyncio.run(create_workspace(settings.admin_database_url, args.name))
        print(f"workspace_id: {workspace_id}")
        print(f"api_key:      {key}")
        print("Store the key now; only its hash is kept.")
    elif args.command == "create-key":
        key = asyncio.run(create_key(settings.admin_database_url, args.workspace_id, args.name))
        print(f"api_key: {key}")
        print("Store the key now; only its hash is kept.")
    elif args.command == "serve":
        import uvicorn

        uvicorn.run(
            "omni_rag.api.main:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )


if __name__ == "__main__":
    main()
