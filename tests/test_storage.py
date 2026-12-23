import httpx
import pytest

from omni_rag.storage import LocalStorage, SupabaseStorage


async def test_local_round_trip_and_delete(tmp_path):
    storage = LocalStorage(tmp_path)
    uri = await storage.put("ws/hash/file.txt", b"hello", "text/plain")
    assert uri == "local://ws/hash/file.txt"
    assert await storage.get(uri) == b"hello"
    await storage.delete(uri)
    with pytest.raises(FileNotFoundError):
        await storage.get(uri)
    await storage.delete(uri)  # deleting twice is fine


@pytest.mark.parametrize("key", ["../escape.txt", "a/../../escape.txt", "/etc/passwd", "", "."])
async def test_local_rejects_path_traversal(tmp_path, key):
    storage = LocalStorage(tmp_path / "root")
    with pytest.raises(ValueError):
        await storage.put(key, b"x", "text/plain")
    with pytest.raises(ValueError):
        await storage.get("local://" + key)
    assert not (tmp_path / "escape.txt").exists()


async def test_local_rejects_foreign_uri(tmp_path):
    with pytest.raises(ValueError):
        await LocalStorage(tmp_path).get("supabase://bucket/key")


async def test_supabase_round_trip():
    objects: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer secret"
        path = request.url.path
        if request.method == "POST":
            objects[path] = request.content
            return httpx.Response(200, json={"Key": path})
        if path not in objects:
            return httpx.Response(404)
        if request.method == "DELETE":
            del objects[path]
            return httpx.Response(200)
        return httpx.Response(200, content=objects[path])

    storage = SupabaseStorage(
        "https://x.supabase.co", "secret", "documents", transport=httpx.MockTransport(handler)
    )
    uri = await storage.put("ws/hash/a.pdf", b"%PDF", "application/pdf")
    assert uri == "supabase://documents/ws/hash/a.pdf"
    assert list(objects) == ["/storage/v1/object/documents/ws/hash/a.pdf"]
    assert await storage.get(uri) == b"%PDF"
    await storage.delete(uri)
    await storage.delete(uri)  # 404 on delete is tolerated
    with pytest.raises(httpx.HTTPStatusError):
        await storage.get(uri)
    with pytest.raises(ValueError):
        await storage.put("ws/../x", b"", "text/plain")
