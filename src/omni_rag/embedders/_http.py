"""POST JSON with retries, shared by every provider client."""

import asyncio
import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)

MAX_TRIES = 5
MAX_DELAY_S = 30.0


class ProviderError(RuntimeError):
    """A model provider returned an error that retrying did not fix."""


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return max(0.0, float(resp.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    base_delay: float = 0.5,
) -> dict[str, Any]:
    """Retry 429, 5xx and transport errors with exponential backoff (Retry-After wins)."""
    last = "no attempt made"
    for attempt in range(MAX_TRIES):
        delay: float | None = None
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.TransportError as exc:
            last = f"transport error: {exc!r}"
        else:
            if resp.status_code < 400:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise ProviderError(f"{url} returned a non-JSON body") from exc
                if not isinstance(data, dict):
                    raise ProviderError(f"{url} returned JSON that is not an object")
                return data
            last = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code != 429 and resp.status_code < 500:
                raise ProviderError(f"{url} failed with {last}")
            delay = _retry_after(resp)
        if attempt < MAX_TRIES - 1:
            wait = delay if delay is not None else base_delay * 2**attempt
            log.warning("retrying %s after %s (attempt %d)", url, last, attempt + 1)
            await asyncio.sleep(min(wait, MAX_DELAY_S))
    raise ProviderError(f"{url} failed after {MAX_TRIES} tries; last error: {last}")
