"""Crawl chosen sites straight into the local index.

Pages go through the same path as everything else Sift indexes: the crawler
cleans them with the live pipeline, the quality gate drops shells, and each
accepted page is queued as an ``index_page`` job for the worker, which chunks,
embeds and writes it (skipping pages whose text hasn't changed). So a crawled
page is indistinguishable from one fetched during a search (same offsets, same
embeddings) and ``sift crawl`` needs no GPU and no pack build.

The crawler and the ``enqueue`` function are injected, so tests need no network
and no database.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field

import asyncpg

from sift.index.writer import content_hash
from sift.pipeline.candidates import normalize_url
from sift.pipeline.fetch import Fetcher
from sift.seeds.crawler import Crawler, fetch_sitemap_urls, same_origin
from sift.seeds.quality import quality_ok
from sift.worker.jobs import page_payload

log = logging.getLogger(__name__)

Enqueue = Callable[[str, dict], Awaitable[object]]

# The crawler may fetch this many pages per page accepted, so a site that is
# mostly junk can't make a crawl run forever.
FETCH_PER_ACCEPTED = 3
_PROGRESS_EVERY = 25  # fetched pages between progress lines


@dataclass(slots=True)
class CrawlReport:
    fetched: int = 0
    queued: int = 0
    duplicates: int = 0  # identical text under another URL (print views, ?lang=)
    gone: int = 0  # refresh only: indexed pages that no longer fetch cleanly
    rejected: Counter[str] = field(default_factory=Counter)  # quality reason -> count
    elapsed_s: float = 0.0

    def line(self) -> str:
        """``fetched 50  queued 41  rejected 9 (too short 6, boilerplate 3)``"""
        parts = [f"fetched {self.fetched}", f"queued {self.queued}"]
        if self.rejected:
            why = ", ".join(f"{reason} {n}" for reason, n in self.rejected.most_common())
            parts.append(f"rejected {sum(self.rejected.values())} ({why})")
        if self.duplicates:
            parts.append(f"duplicates {self.duplicates}")
        if self.gone:
            parts.append(f"gone {self.gone}")
        return "  ".join(parts)


async def crawl_into_index(
    crawler: Crawler,
    seeds: list[str],
    *,
    enqueue: Enqueue,
    scope: str | None,
    source: str,
    max_pages: int,
    min_words: int,
    follow_links: bool = True,
    dry_run: bool = False,
    progress: Callable[[CrawlReport], None] | None = None,
    report: CrawlReport | None = None,
) -> CrawlReport:
    """Crawl ``seeds`` and queue every page that passes the quality gate, up to
    ``max_pages``. ``crawler`` should be built with ``FETCH_PER_ACCEPTED *
    max_pages`` as its own cap. Pass ``report`` to keep partial counts if the
    caller is interrupted."""
    report = report if report is not None else CrawlReport()
    seen_hashes: set[str] = set()
    t0 = time.perf_counter()
    try:
        async with aclosing(crawler.crawl(seeds, scope=scope, follow_links=follow_links)) as pages:
            async for page in pages:
                report.fetched += 1
                ok, reason = quality_ok(page, min_words)
                digest = content_hash(page.text)
                if not ok:
                    report.rejected[reason] += 1
                elif digest in seen_hashes:
                    report.duplicates += 1
                else:
                    seen_hashes.add(digest)
                    page.source = source
                    if not dry_run:
                        await enqueue("index_page", page_payload(page))
                    report.queued += 1
                if progress and report.fetched % _PROGRESS_EVERY == 0:
                    progress(report)
                if report.queued >= max_pages:
                    break
    finally:
        report.elapsed_s = time.perf_counter() - t0
    return report


async def sitemap_seeds(fetcher: Fetcher, sitemap_url: str, scope: str, limit: int) -> list[str]:
    """The page URLs a sitemap lists under ``scope``, capped at ``limit``. The
    sitemap is fetched directly (it exists for crawlers); the pages it lists
    still go through the robots-aware fetcher."""
    urls = await fetch_sitemap_urls(fetcher.client, sitemap_url)
    return [u for u in urls if same_origin(u, scope)][:limit]


async def refresh_index(
    pool: asyncpg.Pool,
    crawler: Crawler,
    *,
    enqueue: Enqueue,
    older_than_days: int,
    limit: int,
    min_words: int,
    prune: bool = False,
    progress: Callable[[CrawlReport], None] | None = None,
) -> CrawlReport:
    """Re-fetch the stalest pages, most-used first. The worker re-embeds only
    pages whose text changed (``unchanged()`` just bumps ``fetched_at``). A page
    that no longer fetches, or has turned into a shell, counts as ``gone``; it
    is deleted only with ``prune`` (a transient failure looks the same, so the
    default is to report, not delete)."""
    rows = await pool.fetch(
        "SELECT url, url_norm, source FROM pages "
        "WHERE fetched_at < now() - make_interval(days => $1) "
        "ORDER BY last_used_at DESC LIMIT $2",
        older_than_days,
        limit,
    )
    sources = {r["url_norm"]: r["source"] for r in rows}
    report = CrawlReport()
    refreshed: set[str] = set()
    t0 = time.perf_counter()
    try:
        async with aclosing(crawler.crawl([r["url"] for r in rows], follow_links=False)) as pages:
            async for page in pages:
                report.fetched += 1
                norm = normalize_url(page.url)
                ok, reason = quality_ok(page, min_words)
                if not ok:
                    report.rejected[reason] += 1
                    continue
                page.source = sources.get(norm, page.source)  # keep the original label
                await enqueue("index_page", page_payload(page))
                refreshed.add(norm)
                report.queued += 1
                if progress and report.fetched % _PROGRESS_EVERY == 0:
                    progress(report)
    finally:
        report.elapsed_s = time.perf_counter() - t0
    gone = [norm for norm in sources if norm not in refreshed]
    report.gone = len(gone)
    if prune and gone:
        await pool.execute("DELETE FROM pages WHERE url_norm = ANY($1::text[])", gone)
    return report
