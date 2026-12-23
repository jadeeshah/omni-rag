"""Request-scoped dependencies shared by all routes."""

from typing import Annotated, Any, cast

import asyncpg
from fastapi import Depends, HTTPException, Request, status

from omni_rag.api.upload_guard import AUTH_SCOPE_KEY, raw_key_from_headers
from omni_rag.auth import AuthContext, authenticate
from omni_rag.settings import Settings
from omni_rag.types import Storage


def get_pool(request: Request) -> asyncpg.Pool:
    return cast(asyncpg.Pool, request.app.state.pool)


def get_storage(request: Request) -> Storage:
    return cast(Storage, request.app.state.storage)


def get_app_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


async def require_auth(request: Request) -> AuthContext:
    """Accepts `Authorization: Bearer <key>` or `X-API-Key: <key>`."""
    cached = request.scope.get(AUTH_SCOPE_KEY)  # set by UploadGuard for uploads
    if isinstance(cached, AuthContext):
        return cached
    raw = raw_key_from_headers({k.lower(): v for k, v in request.headers.items()})
    ctx = await authenticate(get_pool(request), raw) if raw else None
    if ctx is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return ctx


Auth = Annotated[AuthContext, Depends(require_auth)]
Pool = Annotated[asyncpg.Pool, Depends(get_pool)]
Store = Annotated[Storage, Depends(get_storage)]
AppSettings = Annotated[Settings, Depends(get_app_settings)]


def not_found(what: str) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"{what} not found")


def record(row: Any) -> dict[str, Any]:
    return dict(row)
