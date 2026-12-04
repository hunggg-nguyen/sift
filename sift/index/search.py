"""Read side of the local index: hybrid passage search, and loading pages
that are already indexed so they don't need fetching again."""

from __future__ import annotations

from collections.abc import Iterable

import asyncpg

from sift.index.vectors import from_pg, to_pg
from sift.pipeline.candidates import normalize_url
from sift.pipeline.models import Page, Passage, SimilarHit

# Full-text and HNSW vector search fused with RRF inside Postgres.
_HYBRID_SQL = """
WITH fts AS (
    SELECT id, row_number() OVER (ORDER BY rank DESC) AS r
    FROM (
        SELECT p.id, ts_rank_cd(p.tsv, q) AS rank
        FROM passages p, websearch_to_tsquery('english', $1) AS q
        WHERE p.tsv @@ q
        ORDER BY rank DESC
        LIMIT $3
    ) t
), vec AS (
    -- LIMIT inside so the planner walks the HNSW index instead of scoring every row.
    SELECT id, row_number() OVER (ORDER BY dist) AS r
    FROM (
        SELECT id, embedding <=> $2::text::halfvec AS dist
        FROM passages
        ORDER BY embedding <=> $2::text::halfvec
        LIMIT $3
    ) t
), fused AS (
    SELECT id, COALESCE(1.0 / (60 + fts.r), 0) + COALESCE(1.0 / (60 + vec.r), 0) AS rrf
    FROM fts FULL OUTER JOIN vec USING (id)
)
SELECT ps.content, ps.char_start, ps.char_end, ps.heading, ps.embedding::text AS emb,
       pg.url, pg.title, pg.source, pg.published, pg.updated
FROM fused f
JOIN passages ps ON ps.id = f.id
JOIN pages pg ON pg.id = ps.page_id
ORDER BY f.rrf DESC
LIMIT $3
"""
_FTS_ONLY_SQL = """
SELECT ps.content, ps.char_start, ps.char_end, ps.heading, ps.embedding::text AS emb,
       pg.url, pg.title, pg.source, pg.published, pg.updated
FROM passages ps JOIN pages pg ON pg.id = ps.page_id, websearch_to_tsquery('english', $1) q
WHERE ps.tsv @@ q
ORDER BY ts_rank_cd(ps.tsv, q) DESC
LIMIT $2
"""
# Pure vector nearest neighbours for "find similar": HNSW over passages, then
# the page row. No full-text side: similarity is by meaning only.
_SIMILAR_SQL = """
SELECT ps.content, ps.char_start, ps.char_end, ps.heading, ps.embedding::text AS emb,
       pg.url, pg.url_norm, pg.title, pg.source, pg.published, pg.updated,
       1 - n.dist AS sim
FROM (
    SELECT id, page_id, embedding <=> $1::text::halfvec AS dist
    FROM passages
    ORDER BY embedding <=> $1::text::halfvec
    LIMIT $2
) n
JOIN passages ps ON ps.id = n.id
JOIN pages pg ON pg.id = n.page_id
ORDER BY n.dist
"""
_KNOWN_SQL = """
SELECT pg.url_norm, pg.url, pg.title, pg.source, pg.published, pg.updated,
       ps.content, ps.char_start, ps.char_end, ps.heading, ps.embedding::text AS emb
FROM pages pg JOIN passages ps ON ps.page_id = pg.id
WHERE pg.url_norm = ANY($1::text[])
ORDER BY pg.id, ps.ord
"""


# pgvector's HNSW scan returns at most `hnsw.ef_search` rows (default 40), so a
# bigger LIMIT would silently come back short unless the scan is widened first.
_HNSW_DEFAULT_EF = 40
_HNSW_MAX_EF = 1000


async def _widen_hnsw_scan(conn: asyncpg.Connection, limit: int) -> None:
    """Raise ``hnsw.ef_search`` for this transaction when ``limit`` exceeds the
    default. ``SET`` takes no bind parameters; the value is a clamped int."""
    if limit > _HNSW_DEFAULT_EF:
        await conn.execute(f"SET LOCAL hnsw.ef_search = {int(min(limit, _HNSW_MAX_EF))}")


class LocalIndex:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def search(
        self, query: str, query_vec: list[float] | None, limit: int = 30
    ) -> list[Passage]:
        async with self.pool.acquire() as conn, conn.transaction():
            if query_vec is None:
                rows = await conn.fetch(_FTS_ONLY_SQL, query, limit)
            else:
                await _widen_hnsw_scan(conn, limit)
                rows = await conn.fetch(_HYBRID_SQL, query, to_pg(query_vec), limit)
        pages: dict[str, Page] = {}
        out = []
        for r in rows:
            page = pages.get(r["url"])
            if page is None:
                page = pages[r["url"]] = _page(r)
            out.append(_passage(page, r))
        return out

    async def similar(
        self, vec: list[float], limit: int, exclude_urls: Iterable[str] = ()
    ) -> list[SimilarHit]:
        """Pages nearest to ``vec``, best passage per page, nearest first.
        ``limit`` bounds the passages scanned, so ask for a few times the pages
        you want. Excluded URLs are dropped after the scan (filtering inside it
        would keep the planner from using the HNSW index)."""
        excluded = {normalize_url(u) for u in exclude_urls}
        async with self.pool.acquire() as conn, conn.transaction():
            await _widen_hnsw_scan(conn, limit)
            rows = await conn.fetch(_SIMILAR_SQL, to_pg(vec), limit)
        out: list[SimilarHit] = []
        seen: set[str] = set()
        for r in rows:  # nearest first, so the first row seen per page is its best
            key = r["url_norm"]
            if key in excluded or key in seen:
                continue
            seen.add(key)
            out.append(SimilarHit(_passage(_page(r), r), float(r["sim"])))
        return out

    async def touch(self, urls: list[str]) -> None:
        """Mark pages as just-used for LRU eviction (best effort)."""
        if not urls:
            return
        norms = list({normalize_url(u) for u in urls})
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE pages SET last_used_at = now() WHERE url_norm = ANY($1::text[])", norms
            )

    async def page_texts(self, urls: list[str]) -> dict[str, str]:
        """url_norm → full clean text (the API's raw_content)."""
        if not urls:
            return {}
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT url_norm, content FROM pages WHERE url_norm = ANY($1::text[])",
                list({normalize_url(u) for u in urls}),
            )
        return {r["url_norm"]: r["content"] for r in rows}

    async def extractable(self, urls: list[str], max_age_days: int = 7) -> dict[str, dict]:
        """url_norm → {url, title, raw_content, published, updated} for pages
        indexed recently enough that the stored copy is still fresh."""
        if not urls:
            return {}
        norms = list({normalize_url(u) for u in urls})
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT url_norm, url, title, content, published, updated
                FROM pages
                WHERE url_norm = ANY($1::text[]) AND fetched_at > now() - make_interval(days => $2)
                """,
                norms,
                max_age_days,
            )
        return {
            r["url_norm"]: {
                "url": r["url"],
                "title": r["title"] or r["url"],
                "raw_content": r["content"],
                "published": r["published"],
                "updated": r["updated"],
            }
            for r in rows
        }

    async def known_pages(self, urls: list[str]) -> dict[str, list[Passage]]:
        """url_norm → that page's indexed passages, for the given URLs."""
        if not urls:
            return {}
        norms = list({normalize_url(u) for u in urls})
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(_KNOWN_SQL, norms)
        out: dict[str, list[Passage]] = {}
        pages: dict[str, Page] = {}
        for r in rows:
            key = r["url_norm"]
            if key not in pages:
                pages[key] = _page(r)
            out.setdefault(key, []).append(_passage(pages[key], r))
        return out


def _page(r) -> Page:
    return Page(
        url=r["url"],
        title=r["title"] or r["url"],
        text="",  # loaded on demand by page_texts(); pages can be 200 KB
        source=r["source"],
        published=r["published"],
        updated=r["updated"],
        origin="index",
        sources=["local"],
    )


def _passage(page: Page, r) -> Passage:
    return Passage(
        page=page,
        text=r["content"],
        start=r["char_start"],
        end=r["char_end"],
        heading=r["heading"],
        embedding=from_pg(r["emb"]),
    )
