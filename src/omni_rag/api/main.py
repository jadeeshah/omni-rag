"""FastAPI app factory. Tests inject a pool and storage; production builds them from settings."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from omni_rag.api import (
    routes_configs,
    routes_documents,
    routes_evalruns,
    routes_evalsets,
    routes_jobs,
    routes_pipeline,
)
from omni_rag.api.upload_guard import UploadGuard
from omni_rag.db import create_pool
from omni_rag.settings import get_settings
from omni_rag.storage import get_storage
from omni_rag.textcheck import strip_unstorable
from omni_rag.types import Storage


def create_app(
    pool: asyncpg.Pool | None = None, storage: Storage | None = None, redis: Any | None = None
) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_pool = app.state.pool is None
        if owns_pool:
            app.state.pool = await create_pool(settings.database_url)
        if app.state.storage is None:
            app.state.storage = get_storage(settings)
        owns_redis = app.state.redis is None
        if owns_redis:
            from omni_rag.worker.enqueue import make_redis_pool

            app.state.redis = await make_redis_pool(settings)
        yield
        if owns_redis:
            await app.state.redis.aclose()
        if owns_pool:
            await app.state.pool.close()

    app = FastAPI(title="Omni RAG", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.pool = pool
    app.state.storage = storage
    app.state.redis = redis  # arq connection used to enqueue index builds
    # Authenticates and bounds uploads before any of the body is read.
    app.add_middleware(UploadGuard)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the rejected input. Input holding a lone
        # surrogate cannot be encoded as UTF-8, which would turn this 422 into a
        # 500, so only the location, message and type are returned.
        detail = [
            {
                "loc": [strip_unstorable(p) if isinstance(p, str) else p for p in e.get("loc", ())],
                "msg": strip_unstorable(str(e.get("msg", ""))),
                "type": e.get("type"),
            }
            for e in exc.errors()
        ]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(routes_documents.router)
    app.include_router(routes_configs.router)
    app.include_router(routes_jobs.router)
    app.include_router(routes_pipeline.router)
    app.include_router(routes_evalsets.router)
    app.include_router(routes_evalsets.cases_router)
    app.include_router(routes_evalruns.router)
    return app
