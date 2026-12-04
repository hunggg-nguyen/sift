import httpx
import pytest
import respx

from sift.mcp_server.server import extract_impl, find_similar_impl, search_impl, verify_impl

BASE = "https://sift.test"


@pytest.fixture
async def client():
    async with httpx.AsyncClient(base_url=BASE) as c:
        yield c


@respx.mock
async def test_search_impl_formats_compact_text(client):
    respx.post(f"{BASE}/v1/search").respond(
        json={
            "results": [
                {
                    "title": "Postgres JSONB",
                    "url": "https://pg.example/",
                    "content": "jsonb is binary",
                    "published": "2026-01-01",
                }
            ],
            "providers_used": ["wikipedia"],
            "cache_hit": False,
        }
    )
    out = await search_impl(client, "postgres jsonb")
    assert "[1] Postgres JSONB — https://pg.example/ (2026-01-01)" in out
    assert "> jsonb is binary" in out
    assert "providers: wikipedia" in out


@respx.mock
async def test_search_impl_passes_options(client):
    route = respx.post(f"{BASE}/v1/search").respond(json={"results": [], "providers_used": []})
    await search_impl(
        client, "q", max_tokens=500, depth="advanced", include_domains=["x.com"], fresh_only=True
    )
    body = route.calls.last.request.content.decode()
    assert '"max_tokens":500' in body
    assert '"search_depth":"advanced"' in body
    assert '"fresh_only":true' in body


@respx.mock
async def test_extract_impl_includes_failures(client):
    respx.post(f"{BASE}/v1/extract").respond(
        json={
            "results": [{"title": "T", "url": "https://a.dev/", "raw_content": "hello world"}],
            "failed_results": [{"url": "https://b.dev/", "error": "not a text document"}],
        }
    )
    out = await extract_impl(client, ["https://a.dev/", "https://b.dev/"])
    assert "# T (https://a.dev/)" in out and "hello world" in out
    assert "failed: https://b.dev/ — not a text document" in out


@respx.mock
async def test_verify_impl_reports_verdict(client):
    respx.post(f"{BASE}/v1/verify").respond(
        json={
            "verdict": "supported",
            "confidence": 0.85,
            "supporting": [{"quote": "x is y", "url": "https://a.dev/"}],
            "contradicting": [],
        }
    )
    out = await verify_impl(client, "x is y")
    assert out.startswith("Verdict: supported (confidence 0.85)")
    assert "'x is y' — https://a.dev/" in out


@respx.mock
async def test_search_impl_sends_index_only_only_when_set(client):
    route = respx.post(f"{BASE}/v1/search").respond(json={"results": [], "providers_used": []})
    await search_impl(client, "q")
    assert "index_only" not in route.calls.last.request.content.decode()
    await search_impl(client, "q", index_only=True)
    assert '"index_only":true' in route.calls.last.request.content.decode()


SIMILAR_RESPONSE = {
    "source": {
        "url": "https://a.dev/src",
        "title": "Src page",
        "passages_used": 3,
        "from_index": True,
    },
    "results": [
        {
            "title": "Neighbour",
            "url": "https://b.dev/n",
            "content": "closely related text",
            "score": 0.8312,
            "origin": "index",
        }
    ],
}


@respx.mock
async def test_find_similar_impl_formats_neighbours(client):
    route = respx.post(f"{BASE}/v1/find_similar").respond(json=SIMILAR_RESPONSE)
    out = await find_similar_impl(client, url="https://a.dev/src")
    assert "Similar to: Src page" in out
    assert "[1] Neighbour — https://b.dev/n (similarity 0.83, index)" in out
    assert "> closely related text" in out
    body = route.calls.last.request.content.decode()
    assert '"url":"https://a.dev/src"' in body and '"text"' not in body


@respx.mock
async def test_find_similar_impl_reports_an_unreadable_source(client):
    respx.post(f"{BASE}/v1/find_similar").respond(
        422, json={"detail": "could not read source: timeout"}
    )
    out = await find_similar_impl(client, url="https://a.dev/src")
    assert out == "Could not use that source: could not read source: timeout"


@respx.mock
async def test_find_similar_impl_handles_no_results(client):
    respx.post(f"{BASE}/v1/find_similar").respond(json={**SIMILAR_RESPONSE, "results": []})
    assert await find_similar_impl(client, text="x" * 80) == "No similar pages found."
