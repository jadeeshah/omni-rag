"""File storage behind one small interface: local disk for dev/tests, Supabase in prod."""

import asyncio
from pathlib import Path

import httpx

from omni_rag.settings import Settings
from omni_rag.types import Storage

LOCAL_SCHEME = "local://"
SUPABASE_SCHEME = "supabase://"


class LocalStorage:
    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not key or path == self.root or not path.is_relative_to(self.root):
            raise ValueError(f"invalid storage key: {key!r}")
        return path

    def _path_from_uri(self, source_uri: str) -> Path:
        if not source_uri.startswith(LOCAL_SCHEME):
            raise ValueError(f"not a local storage uri: {source_uri!r}")
        return self._path(source_uri[len(LOCAL_SCHEME) :])

    async def put(self, key: str, data: bytes, content_type: str) -> str:
        path = self._path(key)

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        await asyncio.to_thread(_write)
        return LOCAL_SCHEME + key

    async def get(self, source_uri: str) -> bytes:
        return await asyncio.to_thread(self._path_from_uri(source_uri).read_bytes)

    async def delete(self, source_uri: str) -> None:
        path = self._path_from_uri(source_uri)
        await asyncio.to_thread(lambda: path.unlink(missing_ok=True))


class SupabaseStorage:
    def __init__(
        self,
        url: str,
        service_key: str,
        bucket: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.bucket = bucket
        self._base = url.rstrip("/") + "/storage/v1/object"
        self._headers = {"Authorization": f"Bearer {service_key}", "apikey": service_key}
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(headers=self._headers, timeout=60, transport=self._transport)

    def _url(self, source_uri: str) -> str:
        if not source_uri.startswith(SUPABASE_SCHEME):
            raise ValueError(f"not a supabase storage uri: {source_uri!r}")
        return f"{self._base}/{source_uri[len(SUPABASE_SCHEME) :]}"

    async def put(self, key: str, data: bytes, content_type: str) -> str:
        if not key or ".." in key.split("/"):
            raise ValueError(f"invalid storage key: {key!r}")
        async with self._client() as client:
            resp = await client.post(
                f"{self._base}/{self.bucket}/{key}",
                content=data,
                headers={"Content-Type": content_type, "x-upsert": "true"},
            )
            resp.raise_for_status()
        return f"{SUPABASE_SCHEME}{self.bucket}/{key}"

    async def get(self, source_uri: str) -> bytes:
        async with self._client() as client:
            resp = await client.get(self._url(source_uri))
            resp.raise_for_status()
            return resp.content

    async def delete(self, source_uri: str) -> None:
        async with self._client() as client:
            resp = await client.delete(self._url(source_uri))
            if resp.status_code != httpx.codes.NOT_FOUND:
                resp.raise_for_status()


def get_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "local":
        return LocalStorage(settings.storage_dir)
    if settings.storage_backend == "supabase":
        if not settings.supabase_url or not settings.supabase_service_key:
            raise ValueError("supabase storage needs SUPABASE_URL and SUPABASE_SERVICE_KEY")
        return SupabaseStorage(
            settings.supabase_url, settings.supabase_service_key, settings.supabase_bucket
        )
    raise ValueError(f"unknown STORAGE_BACKEND: {settings.storage_backend!r}")
