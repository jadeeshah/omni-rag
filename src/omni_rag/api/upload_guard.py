"""Guard for POST /documents that runs before the body is read.

FastAPI parses a multipart body before it resolves dependencies, so without
this an unauthenticated or oversized upload would be spooled in full before
being rejected. This middleware authenticates from the headers, rejects on
Content-Length, and counts streamed bytes so a body without a truthful length
is cut off as soon as it passes the limit.
"""

import json
from typing import Any

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from omni_rag.auth import authenticate

AUTH_SCOPE_KEY = "omnirag.auth"
# Multipart framing (boundaries, part headers) on top of the file itself.
MULTIPART_OVERHEAD = 64 * 1024


def raw_key_from_headers(headers: dict[str, str]) -> str | None:
    """Accepts `Authorization: Bearer <key>` or `X-API-Key: <key>`."""
    bearer = headers.get("authorization", "")
    if bearer.lower().startswith("bearer "):
        return bearer[7:].strip() or None
    return headers.get("x-api-key") or None


async def _reject(
    send: Send, status: int, detail: str, extra: dict[str, str] | None = None
) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    headers += [(k.encode(), v.encode()) for k, v in (extra or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class UploadGuard:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        guarded = (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and scope["path"].rstrip("/") == "/documents"
        )
        if not guarded:
            await self.app(scope, receive, send)
            return

        state: Any = scope["app"].state
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}

        raw = raw_key_from_headers(headers)
        ctx = await authenticate(state.pool, raw) if raw else None
        if ctx is None:
            await _reject(send, 401, "missing or invalid API key", {"www-authenticate": "Bearer"})
            return
        scope[AUTH_SCOPE_KEY] = ctx  # require_auth reuses it instead of a second lookup

        max_file = int(state.settings.max_upload_bytes)
        limit = max_file + MULTIPART_OVERHEAD
        too_large = f"file exceeds {max_file} bytes"
        declared = headers.get("content-length")
        if declared is not None and (
            not (declared.isascii() and declared.isdigit()) or int(declared) > limit
        ):
            await _reject(send, 413, too_large)
            return

        seen = 0
        started = False

        async def counting_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    # An HTTPException passes through FastAPI's body parsing untouched.
                    raise HTTPException(413, too_large)
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except HTTPException as exc:
            if started or exc.status_code != 413:
                raise
            await _reject(send, 413, too_large)
