"""Sift as an MCP server (stdio).

The server talks to the HTTP API over `SIFT_URL` / `SIFT_API_KEY` rather than
importing the pipeline, so it stays light and works against the hosted demo.

    claude mcp add sift -- python -m sift.mcp_server

Tools:
  - `search`: answer a question, returning compact numbered passages an agent
    can cite as `[n]`.
  - `extract`: return the clean Markdown of a set of URLs.
  - `verify`: check a claim against sources and report the verdict.
  - `find_similar`: pages similar in meaning to a URL or a passage of text.
"""

from __future__ import annotations

import os

import httpx
from mcp.server.fastmcp import FastMCP

from sift.pipeline.pack import truncate_tokens

mcp = FastMCP(
    "sift",
    instructions=(
        "Sift is a search API for agents. Use `search` to find passages that answer "
        "a question and cite them as [n] with their URL. Use `extract` to pull the clean "
        "text of specific pages. Use `verify` to check whether a claim is supported. Use "
        "`find_similar` to discover more pages like one you already have."
    ),
)

DEFAULT_URL = "http://localhost:8000"
EXTRACT_TOKEN_LIMIT = 4000


def _client() -> httpx.AsyncClient:
    base = os.environ.get("SIFT_URL", DEFAULT_URL).rstrip("/")
    headers = {}
    if os.environ.get("SIFT_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['SIFT_API_KEY']}"
    return httpx.AsyncClient(base_url=base, headers=headers, timeout=20.0)


def _date(r: dict) -> str:
    d = r.get("published") or r.get("updated")
    return d[:10] if d else ""


async def search_impl(
    client: httpx.AsyncClient,
    query: str,
    max_tokens: int = 2000,
    depth: str = "advanced",
    include_domains: list[str] | None = None,
    fresh_only: bool = False,
    vertical: str = "auto",
    max_results: int | None = None,
    index_only: bool = False,
) -> str:
    body = {
        "query": query,
        "max_tokens": max_tokens,
        "search_depth": depth,
        "include_domains": include_domains or [],
        "fresh_only": fresh_only,
        "vertical": vertical,
    }
    if max_results:
        body["max_results"] = max_results
    if index_only:
        body["index_only"] = True
    resp = await client.post(
        "/v1/search",
        json=body,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("results"):
        return "No results."
    lines = []
    for i, r in enumerate(data["results"], 1):
        lines.append(f"[{i}] {r['title']} — {r['url']} ({_date(r)})")
        if r.get("fields"):
            lines.append("    " + "; ".join(f"{k}: {v}" for k, v in r["fields"].items()))
        lines.append(f"> {r['content']}")
    info = f"vertical: {data.get('vertical', 'web')}; providers: " + ", ".join(
        data.get("providers_used", [])
    )
    if data.get("cache_hit"):
        info += " (cache hit)"
    lines.append(info)
    return "\n\n".join(lines)


async def extract_impl(client: httpx.AsyncClient, urls: list[str]) -> str:
    resp = await client.post("/v1/extract", json={"urls": urls})
    resp.raise_for_status()
    data = resp.json()
    out: list[str] = []
    for r in data.get("results", []):
        text = truncate_tokens(r["raw_content"], EXTRACT_TOKEN_LIMIT)
        out.append(f"# {r['title']} ({r['url']})\n\n{text}")
    for f in data.get("failed_results", []):
        out.append(f"## failed: {f['url']} — {f['error']}")
    return "\n\n---\n\n".join(out) if out else "Nothing extracted."


async def verify_impl(client: httpx.AsyncClient, claim: str, max_sources: int = 5) -> str:
    resp = await client.post("/v1/verify", json={"claim": claim, "max_sources": max_sources})
    resp.raise_for_status()
    data = resp.json()
    lines = [f"Verdict: {data['verdict']} (confidence {data['confidence']})"]
    for group in ("supporting", "contradicting"):
        for ev in data.get(group, []):
            lines.append(f"[{group}] {ev['quote']!r} — {ev['url']}")
    return "\n".join(lines)


async def find_similar_impl(
    client: httpx.AsyncClient,
    url: str | None = None,
    text: str | None = None,
    max_results: int = 10,
    live: bool = True,
) -> str:
    body: dict = {"max_results": max_results, "live": live}
    if url:
        body["url"] = url
    if text:
        body["text"] = text
    resp = await client.post("/v1/find_similar", json=body)
    if resp.status_code == 422:
        return f"Could not use that source: {resp.json().get('detail')}"
    resp.raise_for_status()
    data = resp.json()
    if not data.get("results"):
        return "No similar pages found."
    src = data.get("source") or {}
    lines = [f"Similar to: {src.get('title') or src.get('url') or '(text)'}"]
    for i, r in enumerate(data["results"], 1):
        lines.append(
            f"[{i}] {r['title']} — {r['url']} (similarity {r['score']:.2f}, {r['origin']})"
        )
        lines.append(f"> {r['content']}")
    return "\n\n".join(lines)


@mcp.tool()
async def search(
    query: str,
    max_tokens: int = 2000,
    depth: str = "advanced",
    include_domains: list[str] | None = None,
    fresh_only: bool = False,
    vertical: str = "auto",
    max_results: int | None = None,
    index_only: bool = False,
) -> str:
    """Search the web for `query`. Cite results as [n] with their URL. Set
    `max_tokens` to bound the total returned text; use `fresh_only` for recent
    information only.

    `vertical` picks the kind of result ("auto" detects it): web, news, travel,
    academic, code (quoted passages), or people, videos, social, jobs, shopping,
    places (lists with structured fields such as headline, channel, salary,
    price, address). Lists come from search snippets, so treat them as leads to
    check. `max_results` (up to 100 for lists) sets how many entries you want;
    "find 30 …" in the query works too. `index_only` answers from Sift's local
    index alone: no live web, works offline and is fast, but limited to what has
    been indexed."""
    async with _client() as client:
        return await search_impl(
            client,
            query,
            max_tokens,
            depth,
            include_domains,
            fresh_only,
            vertical,
            max_results,
            index_only,
        )


@mcp.tool()
async def extract(urls: list[str]) -> str:
    """Return the clean Markdown of each URL in `urls` (code blocks and tables
    kept). Use this to read a specific page an answer points to."""
    async with _client() as client:
        return await extract_impl(client, urls)


@mcp.tool()
async def find_similar(
    url: str | None = None, text: str | None = None, max_results: int = 10, live: bool = True
) -> str:
    """Find pages similar in meaning to `url` (or to a passage of `text`): neural
    "more like this" over Sift's index, widened by a live search when the index
    is thin (`live`). Give exactly one of url or text. Similarity is cosine
    (0 to 1); `origin` says whether a result came from the index or the live web."""
    async with _client() as client:
        return await find_similar_impl(client, url, text, max_results, live)


@mcp.tool()
async def verify(claim: str, max_sources: int = 5) -> str:
    """Check whether `claim` is supported or contradicted by sources, and return
    the exact supporting/contradicting quotes."""
    async with _client() as client:
        return await verify_impl(client, claim, max_sources)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
