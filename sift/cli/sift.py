"""The `sift` CLI: crawl, index, seed, keys, stats, search and doctor.

Runs inside the container (`docker compose exec api sift …`) where Postgres,
Redis and the API are reachable. `sift search` talks to the HTTP API; the rest
use the database and Redis directly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from urllib.parse import urlsplit

import httpx

from sift.api.auth import new_key
from sift.config import get_settings
from sift.index.db import create_pool, migrate
from sift.pipeline.candidates import domain_of
from sift.seeds.crawler import Crawler, crawl_client
from sift.seeds.devdocs import SOURCES
from sift.seeds.ingest import (
    FETCH_PER_ACCEPTED,
    CrawlReport,
    crawl_into_index,
    refresh_index,
    sitemap_seeds,
)
from sift.seeds.packs import PACKS
from sift.worker import queue

# Below this many passages `index_only` answers will be thin; `sift doctor` says so.
_THIN_INDEX_PASSAGES = 1000


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sift", description="Sift control CLI")
    sub = p.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed")
    seed_sub = seed.add_subparsers(dest="action", required=True)
    seed_sub.add_parser("list")
    seed_sub.add_parser("status")
    load = seed_sub.add_parser("load")
    load.add_argument("pack")
    load.add_argument("directory", help="local pack directory")

    keys = sub.add_parser("keys")
    keys_sub = keys.add_subparsers(dest="action", required=True)
    keys_sub.add_parser("list")
    kcreate = keys_sub.add_parser("create")
    kcreate.add_argument("--name", required=True)
    krevoke = keys_sub.add_parser("revoke")
    krevoke.add_argument("prefix")

    crawl = sub.add_parser("crawl", help="crawl sites into the local index")
    crawl.add_argument("urls", nargs="*", help="seed URLs (each crawled under its own path)")
    crawl.add_argument("--sitemap", help="crawl the pages a sitemap lists")
    crawl.add_argument("--collection", choices=["devdocs"], help="a curated set of docs sites")
    crawl.add_argument("--scope", help="stay under this URL prefix (default: the seed itself)")
    crawl.add_argument(
        "--max-pages",
        type=int,
        default=200,
        help="pages to queue (per seed URL; per source for a collection)",
    )
    crawl.add_argument("--delay", type=float, help="seconds between requests to one host")
    crawl.add_argument("--source", help="label stored with the pages (default: the site's host)")
    crawl.add_argument("--no-follow", action="store_true", help="fetch only the given URLs")
    crawl.add_argument("--min-words", type=int, help="drop pages shorter than this")
    crawl.add_argument("--dry-run", action="store_true", help="crawl and report, queue nothing")

    index = sub.add_parser("index", help="maintain the local index")
    index_sub = index.add_subparsers(dest="action", required=True)
    refresh = index_sub.add_parser("refresh", help="re-crawl the stalest indexed pages")
    refresh.add_argument("--older-than-days", type=int, default=30)
    refresh.add_argument("--limit", type=int, default=200, help="pages to re-fetch")
    refresh.add_argument("--delay", type=float, help="seconds between requests to one host")
    refresh.add_argument(
        "--prune",
        action="store_true",
        help="delete pages that no longer fetch cleanly (a transient failure looks the same)",
    )

    sub.add_parser("stats")

    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--json", action="store_true", dest="as_json")
    search.add_argument("--depth", default="basic")
    search.add_argument("--max-tokens", type=int, default=1500)
    search.add_argument(
        "--index-only", action="store_true", help="answer from the local index only (no live web)"
    )

    similar = sub.add_parser("similar", help="find pages similar to a URL")
    similar.add_argument("url")
    similar.add_argument("--max-results", type=int, default=10)
    similar.add_argument("--no-live", action="store_true", help="index only, no live widening")
    similar.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("doctor")
    return p


async def _seed_list() -> None:
    print(f"{'pack':<18} {'passages':<18} description")
    for name, info in PACKS.items():
        print(f"{name:<18} {info['size']:<18} {info['source']}")


async def _seed_status(pool) -> None:
    rows = await pool.fetch(
        "SELECT name, version, passage_count, loaded_at FROM seed_packs ORDER BY name"
    )
    if not rows:
        print("no packs loaded")
        return
    for r in rows:
        print(
            f"{r['name']} v{r['version']}  {r['passage_count']} passages  loaded {r['loaded_at']}"
        )


async def _seed_load(pool, pack: str, directory: str) -> None:
    from sift.seeds.load import load_pack

    result = await load_pack(pool, directory)
    await pool.execute(
        "INSERT INTO seed_packs (name, version, passage_count) VALUES ($1, 1, $2) "
        "ON CONFLICT (name) DO UPDATE SET version = 1, passage_count = EXCLUDED.passage_count, "
        "loaded_at = now()",
        pack,
        result["passages"],
    )
    print(f"loaded {result['passages']} passages from {directory}")


async def _keys_create(pool, name: str) -> None:
    full, prefix, digest = new_key()
    await pool.execute(
        "INSERT INTO api_keys (name, prefix, key_hash) VALUES ($1, $2, $3)", name, prefix, digest
    )
    print(full)


async def _keys_list(pool) -> None:
    rows = await pool.fetch(
        "SELECT id, name, prefix, created_at, revoked_at, rpm_limit FROM api_keys ORDER BY id"
    )
    for r in rows:
        state = "revoked" if r["revoked_at"] else "active"
        print(f"{r['prefix']}  {r['name']:<20} {state}  rpm={r['rpm_limit']}")


async def _keys_revoke(pool, prefix: str) -> None:
    updated = await pool.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE prefix = $1 AND revoked_at IS NULL", prefix
    )
    print(f"revoked {updated}")


def _enqueue_to(pool):
    async def enqueue(kind: str, payload: dict) -> object:
        return await queue.enqueue(pool, kind, payload)

    return enqueue


def _show(report: CrawlReport) -> None:
    print(f"  {report.line()}", flush=True)


async def _crawl(pool, args: argparse.Namespace) -> None:
    settings = get_settings()
    delay = settings.crawl_delay if args.delay is None else args.delay
    min_words = settings.crawl_min_words if args.min_words is None else args.min_words
    enqueue = _enqueue_to(pool)
    cap = FETCH_PER_ACCEPTED * args.max_pages
    queued = 0

    async with crawl_client(settings) as fetcher:
        # One crawl per (seeds, scope, source label, follow links?).
        if args.collection:
            jobs = [([s["seed"]], s["seed"], s["name"], True) for s in SOURCES]
        elif args.sitemap:
            parts = urlsplit(args.sitemap)
            scope = args.scope or f"{parts.scheme}://{parts.netloc}"
            try:
                seeds = await sitemap_seeds(fetcher, args.sitemap, scope, cap)
            except httpx.HTTPError as e:
                sys.exit(f"could not read the sitemap: {e}")
            jobs = [(seeds, scope, args.source or domain_of(args.sitemap), False)]
        else:
            follow = not args.no_follow
            jobs = [([u], args.scope or u, args.source or domain_of(u), follow) for u in args.urls]

        for seeds, scope, source, follow in jobs:
            if not seeds:
                print(f"{source}: nothing to crawl")
                continue
            print(f"crawling {source}: {scope}", flush=True)
            crawler = Crawler(fetcher, delay=delay, max_pages=cap)
            report = CrawlReport()
            try:
                await crawl_into_index(
                    crawler,
                    seeds,
                    enqueue=enqueue,
                    scope=scope,
                    source=source,
                    max_pages=args.max_pages,
                    min_words=min_words,
                    follow_links=follow,
                    dry_run=args.dry_run,
                    progress=_show,
                    report=report,
                )
            except asyncio.CancelledError:  # Ctrl-C: keep what was queued, show the counts
                print(f"interrupted: {report.line()}")
                raise
            _show(report)
            queued += report.queued

    if args.dry_run:
        print(f"dry run: {queued} pages would be queued")
    else:
        print(f"queued {queued} pages; the worker embeds them in the background (see `sift stats`)")


async def _index_refresh(pool, args: argparse.Namespace) -> None:
    settings = get_settings()
    delay = settings.crawl_delay if args.delay is None else args.delay
    async with crawl_client(settings) as fetcher:
        report = await refresh_index(
            pool,
            Crawler(fetcher, delay=delay, max_pages=args.limit),
            enqueue=_enqueue_to(pool),
            older_than_days=args.older_than_days,
            limit=args.limit,
            min_words=settings.crawl_min_words,
            prune=args.prune,
            progress=_show,
        )
    print(report.line())
    if report.gone:
        note = "and were deleted" if args.prune else "(re-run with --prune to delete them)"
        print(f"{report.gone} pages no longer fetch cleanly {note}")


async def _stats(pool, redis) -> None:
    pages = await pool.fetchval("SELECT count(*) FROM pages")
    passages = await pool.fetchval("SELECT count(*) FROM passages")
    queued = await pool.fetchval("SELECT count(*) FROM jobs WHERE status = 'queued'")
    running = await pool.fetchval("SELECT count(*) FROM jobs WHERE status = 'running'")
    lag = await pool.fetchval(
        "SELECT coalesce(extract(epoch FROM now() - min(created_at)), 0)::int "
        "FROM jobs WHERE status = 'queued'"
    )
    hits = int(await redis.get("sift:cache:hits") or 0)
    misses = int(await redis.get("sift:cache:misses") or 0)
    print(f"pages:     {pages}")
    print(f"passages:  {passages}")
    print(f"queue:     {queued} queued, {running} running, oldest {lag}s")
    total = hits + misses
    rate = f"{100 * hits / total:.1f}%" if total else "n/a"
    print(f"cache:     {hits} hits / {misses} misses ({rate})")
    by_source = await pool.fetch(
        "SELECT source, count(*) AS n FROM pages GROUP BY source ORDER BY n DESC LIMIT 10"
    )
    if by_source:
        span = await pool.fetchrow(
            "SELECT min(fetched_at) AS oldest, max(fetched_at) AS newest FROM pages"
        )
        print(f"fetched:   {span['oldest']:%Y-%m-%d} to {span['newest']:%Y-%m-%d}")
        print("by source:")
        for r in by_source:
            print(f"  {r['source']:<24} {r['n']}")


async def _search(
    query: str, depth: str, max_tokens: int, as_json: bool, index_only: bool = False
) -> None:
    base = os.environ.get("SIFT_URL", "http://localhost:8000").rstrip("/")
    body = {"query": query, "search_depth": depth, "max_tokens": max_tokens}
    if index_only:
        body["index_only"] = True
    async with httpx.AsyncClient(base_url=base, timeout=60.0) as client:
        resp = await client.post("/v1/search", json=body)
        resp.raise_for_status()
    data = resp.json()
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return
    print(f"query: {query}  ({data['response_time']}s, cache_hit={data['cache_hit']})")
    for i, r in enumerate(data["results"], 1):
        print(f"[{i}] {r['title']} — {r['url']}")
        print(f"    {r['content'][:200]}")
    print(f"providers: {', '.join(data['providers_used'])}")


async def _similar(url: str, max_results: int, live: bool, as_json: bool) -> None:
    base = os.environ.get("SIFT_URL", "http://localhost:8000").rstrip("/")
    body = {"url": url, "max_results": max_results, "live": live}
    async with httpx.AsyncClient(base_url=base, timeout=60.0) as client:
        resp = await client.post("/v1/find_similar", json=body)
        if resp.status_code == 422:
            sys.exit(f"sift: {resp.json().get('detail')}")
        resp.raise_for_status()
    data = resp.json()
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return
    src = data["source"]
    where = "from the index" if src["from_index"] else "fetched"
    print(f"similar to: {src['title']}  ({where}, {data['response_time']}s)")
    for i, r in enumerate(data["results"], 1):
        print(f"[{i}] {r['score']:.2f} {r['origin']:<5} {r['title']} — {r['url']}")
    print(f"{data['index_hits']} from the index, {data['live_hits']} live")


async def _doctor(pool, redis, http) -> None:
    ok = True

    def check(label: str, good: bool, detail: str = "", required: bool = True):
        nonlocal ok
        if required:
            ok = ok and good
        mark = "✓" if good else ("✗" if required else "·")
        print(f"{mark} {label}" + (f"  {detail}" if detail else ""))

    try:
        await pool.fetchval("SELECT 1")
        check("database", True)
    except Exception as e:
        check("database", False, str(e))

    try:
        await redis.ping()
        check("redis", True)
    except Exception as e:
        check("redis", False, str(e))

    settings = get_settings()
    keys = {
        "stackexchange": settings.stackexchange_key,
        "github": settings.github_token,
        "brave": settings.brave_key,
        "tavily": settings.tavily_key,
        "serper": settings.serper_key,
    }
    for name, key in keys.items():
        # Optional: absent keys just mean that source is disabled, not a failure.
        check(
            f"provider key: {name}",
            bool(key),
            "set" if key else "not set (disabled)",
            required=False,
        )

    check(
        "LLM",
        bool(settings.llm_model),
        f"{settings.llm_provider or 'openai'} {settings.llm_model}"
        if settings.llm_model
        else "off (optional)",
        required=False,
    )

    for host in ("https://en.wikipedia.org", "https://api.openalex.org"):
        try:
            await http.get(host, timeout=3.0)
            check(f"outbound: {host}", True)
        except Exception as e:
            check(f"outbound: {host}", False, str(e))

    if settings.searxng_url:
        try:
            resp = await http.get(
                f"{settings.searxng_url}/search",
                params={"q": "test", "format": "json"},
                timeout=5.0,
            )
            check("searxng", resp.status_code == 200, f"{settings.searxng_url}")
        except Exception as e:
            check("searxng", False, f"{settings.searxng_url}: {e}")
    else:
        check("searxng", False, "not configured (set SIFT_SEARXNG_URL)")

    pages = await pool.fetchval("SELECT count(*) FROM pages")
    passages = await pool.fetchval("SELECT count(*) FROM passages")
    check(
        "local index",
        passages >= _THIN_INDEX_PASSAGES,
        f"{pages} pages / {passages} passages"
        + ("" if passages >= _THIN_INDEX_PASSAGES else " (thin: `sift crawl` fills it)"),
        required=False,
    )

    sys.exit(0 if ok else 1)


async def _dispatch(args: argparse.Namespace) -> None:
    settings = get_settings()

    # Commands that don't need the database.
    if args.command == "seed" and args.action == "list":
        await _seed_list()
        return
    if args.command == "similar":
        await _similar(args.url, args.max_results, not args.no_live, args.as_json)
        return
    if args.command == "search":
        await _search(args.query, args.depth, args.max_tokens, args.as_json, args.index_only)
        return

    pool = await create_pool(settings.database_url)
    await migrate(pool)
    try:
        if args.command == "seed":
            if args.action == "status":
                await _seed_status(pool)
            elif args.action == "load":
                await _seed_load(pool, args.pack, args.directory)
        elif args.command == "keys":
            if args.action == "create":
                await _keys_create(pool, args.name)
            elif args.action == "list":
                await _keys_list(pool)
            elif args.action == "revoke":
                await _keys_revoke(pool, args.prefix)
        elif args.command == "crawl":
            await _crawl(pool, args)
        elif args.command == "index":
            if args.action == "refresh":
                await _index_refresh(pool, args)
        elif args.command == "stats":
            from redis.asyncio import Redis

            redis = Redis.from_url(settings.redis_url, decode_responses=True)
            try:
                await _stats(pool, redis)
            finally:
                await redis.aclose()
        elif args.command == "doctor":
            from redis.asyncio import Redis

            redis = Redis.from_url(settings.redis_url, decode_responses=True)
            async with httpx.AsyncClient(follow_redirects=True) as http:
                try:
                    await _doctor(pool, redis, http)
                finally:
                    await redis.aclose()
    finally:
        await pool.close()


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "crawl" and sum(map(bool, (args.urls, args.sitemap, args.collection))) != 1:
        parser.error("crawl needs exactly one of: seed URLs, --sitemap, --collection")
    try:
        asyncio.run(_dispatch(args))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
