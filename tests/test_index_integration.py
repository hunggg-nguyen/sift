"""Runs against a real Postgres+pgvector when SIFT_TEST_DATABASE_URL is set,
e.g. inside the compose network. Skipped otherwise."""

import asyncio
import os

import pytest

from sift.index.db import create_pool, migrate
from sift.index.search import LocalIndex
from sift.pipeline.embed import DIM
from sift.worker import queue
from sift.worker.__main__ import run_once
from sift.worker.jobs import page_payload

from .conftest import FakeEmbedder, RecordingQueue

DSN = os.environ.get("SIFT_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="SIFT_TEST_DATABASE_URL not set")

DOC = (
    "# GIN indexes\n\n"
    + "PostgreSQL GIN indexes make jsonb containment queries fast. " * 30
    + "\n\n## Operator classes\n\n"
    + "The jsonb_path_ops operator class builds smaller indexes for the @> operator. " * 30
)


@pytest.fixture
async def pool():
    p = await create_pool(DSN)
    await migrate(p)
    async with p.acquire() as c:
        await c.execute("TRUNCATE pages, passages, jobs RESTART IDENTITY CASCADE")
    yield p
    await p.close()


def page(url="https://example.com/gin", text=DOC):
    from sift.pipeline.models import Page

    return Page(url, "GIN indexes", text, "web")


async def test_worker_indexes_page_and_local_search_finds_it(pool):
    emb = FakeEmbedder()
    await queue.enqueue(pool, "index_page", page_payload(page()))
    assert await run_once(pool, emb) is True
    assert await run_once(pool, emb) is False  # queue drained

    async with pool.acquire() as c:
        n, dims, bad = await c.fetchrow(
            "SELECT count(*), max(vector_dims(embedding::vector)), "
            "count(*) FILTER (WHERE substr(pg.content, char_start + 1, char_end - char_start) <> ps.content) "
            "FROM passages ps JOIN pages pg ON pg.id = ps.page_id"
        )
        status = await c.fetchval("SELECT status FROM jobs")
    assert n >= 2 and dims == DIM and bad == 0 and status == "done"

    idx = LocalIndex(pool)
    hits = await idx.search(
        "jsonb_path_ops operator class", await emb.embed_query("jsonb_path_ops"), 5
    )
    assert hits and hits[0].heading == "Operator classes"
    assert hits[0].page.origin == "index"
    assert await idx.search("jsonb containment", None, 5)  # full-text only path

    # Known-page lookup normalizes URLs (www, trailing slash, utm).
    known = await idx.known_pages(["https://www.example.com/gin/?utm_source=x"])
    [(key, passages)] = known.items()
    texts = await idx.page_texts([passages[0].page.url])
    assert texts[key][passages[0].start : passages[0].end] == passages[0].text


async def test_unchanged_page_is_not_reembedded(pool):
    emb = FakeEmbedder()
    for _ in range(2):
        await queue.enqueue(pool, "index_page", page_payload(page()))
        await run_once(pool, emb)
    assert emb.passage_calls == 1
    await queue.enqueue(pool, "index_page", page_payload(page(text=DOC + "\n\nNew paragraph.")))
    await run_once(pool, emb)
    assert emb.passage_calls == 2
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM pages") == 1


async def test_skip_locked_never_double_claims(pool):
    for i in range(20):
        await queue.enqueue(pool, "index_page", page_payload(page(url=f"https://e.com/{i}")))

    async def claimer():
        got = []
        async with pool.acquire() as c:
            while True:
                async with c.transaction():
                    job = await queue.claim(c)
                if job is None:
                    return got
                got.append(job.id)

    results = await asyncio.gather(*(claimer() for _ in range(4)))
    ids = [i for r in results for i in r]
    assert sorted(ids) == list(range(1, 21))


async def test_failing_job_retries_then_fails(pool):
    class Broken(FakeEmbedder):
        async def embed_passages(self, texts):
            raise RuntimeError("model crashed")

    await queue.enqueue(pool, "index_page", page_payload(page()))
    await run_once(pool, Broken())
    async with pool.acquire() as c:
        row = await c.fetchrow(
            "SELECT status, attempts, last_error, run_after > now() AS later FROM jobs"
        )
        assert (row["status"], row["attempts"], row["later"]) == ("queued", 1, True)
        assert "model crashed" in row["last_error"]
        await c.execute("UPDATE jobs SET attempts = 2, run_after = now()")
    await run_once(pool, Broken())
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT status FROM jobs") == "failed"


async def test_touch_and_evict_lru(pool):
    from sift.index.maintenance import evict_pages

    emb = FakeEmbedder()
    for i in range(5):
        await queue.enqueue(pool, "index_page", page_payload(page(url=f"https://e{i}.com/")))
        await run_once(pool, emb)

    idx = LocalIndex(pool)
    await idx.touch(["https://e0.com/"])  # make page 0 the most-recently-used

    async with pool.acquire() as c:
        deleted = await evict_pages(c, max_pages=2, retention_days=0)
        remaining = {r["url"] for r in await c.fetch("SELECT url FROM pages")}
    assert deleted == 3
    assert remaining == {"https://e0.com/", "https://e4.com/"}


def _varied_text(n: int) -> str:
    """n distinct three-letter words: prose-like enough to pass the quality gate."""
    return " ".join("".join(chr(97 + (i // 26**k) % 26) for k in range(3)) for i in range(n))


async def test_refresh_requeues_stale_pages_and_prunes_gone(pool):
    from sift.pipeline.candidates import normalize_url
    from sift.pipeline.models import Page
    from sift.seeds.ingest import refresh_index

    urls = {
        "old": "https://a.dev/old",
        "gone": "https://a.dev/gone",
        "fresh": "https://a.dev/fresh",
    }
    async with pool.acquire() as c:
        for name, url in urls.items():
            await c.execute(
                "INSERT INTO pages (url, url_norm, title, content, source, fetched_at) "
                "VALUES ($1, $2, 'T', 'x', 'docs', now() - make_interval(days => $3))",
                url,
                normalize_url(url),
                1 if name == "fresh" else 40,
            )

    class FakeCrawler:
        """Re-fetches only /old; /gone comes back empty (a 404 now)."""

        def __init__(self):
            self.seeds = None

        async def crawl(self, seeds, *, scope=None, follow_links=True):
            self.seeds = seeds
            yield Page(urls["old"], "Old", _varied_text(300), "seed")

    jobs = RecordingQueue()
    crawler = FakeCrawler()
    report = await refresh_index(
        pool, crawler, enqueue=jobs, older_than_days=30, limit=10, min_words=150
    )
    assert sorted(crawler.seeds) == sorted([urls["old"], urls["gone"]])  # fresh is left alone
    assert [(kind, p["url"], p["source"]) for kind, p in jobs.jobs] == [
        ("index_page", urls["old"], "docs")  # the original source label is kept
    ]
    assert (report.queued, report.gone) == (1, 1)
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM pages") == 3  # reported, not deleted

    await refresh_index(
        pool,
        FakeCrawler(),
        enqueue=RecordingQueue(),
        older_than_days=30,
        limit=10,
        min_words=150,
        prune=True,
    )
    async with pool.acquire() as c:
        remaining = {r["url"] for r in await c.fetch("SELECT url FROM pages")}
    assert remaining == {urls["old"], urls["fresh"]}


async def test_search_returns_more_than_forty_rows_when_asked(pool):
    """pgvector's HNSW scan stops at ef_search (default 40): a LIMIT 60 must still give 60."""
    import random

    from sift.index.vectors import to_pg
    from sift.pipeline.embed import normalize

    rng = random.Random(7)

    def vec():
        return normalize([rng.gauss(0, 1) for _ in range(DIM)])

    async with pool.acquire() as c:
        # Bulk-load first, then build the HNSW index (as `seed load` does): inserting
        # row by row into a live HNSW index is slow.
        await c.execute("DROP INDEX IF EXISTS passages_embedding_idx")
        page_id = await c.fetchval(
            "INSERT INTO pages (url, url_norm, title, content, source) "
            "VALUES ('https://big.dev/', 'https://big.dev/', 'Big', 'x', 'web') RETURNING id"
        )
        await c.executemany(
            "INSERT INTO passages (page_id, ord, content, char_start, char_end, embedding) "
            "VALUES ($1, $2, 'filler', 0, 6, $3::text::halfvec)",
            [(page_id, i, to_pg(vec())) for i in range(3000)],
            timeout=60,
        )
        await c.execute(
            "CREATE INDEX passages_embedding_idx ON passages USING hnsw "
            "(embedding halfvec_cosine_ops)",
            timeout=60,
        )
        await c.execute("ANALYZE passages")
    # The query text matches nothing, so only the vector side can supply rows.
    rows = await LocalIndex(pool).search("zzqxnomatch", vec(), limit=60)
    assert len(rows) == 60


async def test_similar_finds_neighbours_by_meaning_and_excludes_the_source(pool):
    emb = FakeEmbedder()
    docs = {
        "https://a.dev/gin": "postgres gin jsonb index operator class containment " * 40,
        "https://b.dev/gin2": "jsonb gin index postgres operator containment queries " * 40,
        "https://c.dev/bread": "sourdough bread baking hydration starter oven crumb " * 40,
    }
    for url, text in docs.items():
        await queue.enqueue(pool, "index_page", page_payload(page(url=url, text=text)))
        await run_once(pool, emb)

    idx = LocalIndex(pool)
    known = await idx.known_pages(["https://a.dev/gin"])
    vec = next(iter(known.values()))[0].embedding
    hits = await idx.similar(vec, 20, exclude_urls=["https://a.dev/gin"])
    ranked = [h.passage.page.url for h in hits]
    assert ranked == ["https://b.dev/gin2", "https://c.dev/bread"]  # nearest first, source gone
    assert hits[0].score > hits[1].score
    assert 0.0 < hits[1].score < hits[0].score <= 1.0
    assert len({u for u in ranked}) == len(ranked)  # one passage per page
