from collections import Counter

import httpx
import pytest
import respx

from sift.pipeline.models import Page
from sift.seeds.ingest import CrawlReport, crawl_into_index, sitemap_seeds
from sift.seeds.quality import quality_ok

from .conftest import RecordingQueue


def _prose(n: int) -> str:
    """n words of varied, letter-heavy text (so only the rule under test fires)."""
    vocab = (
        "asyncio tasks coroutines schedule concurrently event loop awaitable future "
        "callback cancel timeout gather queue lock semaphore stream protocol transport "
        "server client socket buffer reader writer subprocess signal executor thread"
    ).split()
    return " ".join(vocab[i % len(vocab)] + ("x" * (i // len(vocab))) for i in range(n))


def page(text: str, title: str = "Coroutines and Tasks") -> Page:
    return Page("https://docs.example/p", title, text, "seed")


def test_quality_accepts_real_prose():
    assert quality_ok(page(_prose(300))) == (True, "ok")


def test_quality_accepts_docs_with_code_blocks():
    text = _prose(200) + "\n\n```python\nasync def main():\n    await asyncio.sleep(1)\n```\n"
    assert quality_ok(page(text)) == (True, "ok")


def test_quality_rejects_short_pages():
    assert quality_ok(page(_prose(40))) == (False, "too short")


def test_quality_min_words_is_configurable():
    assert quality_ok(page(_prose(40)), min_words=30) == (True, "ok")


def test_quality_rejects_short_boilerplate_by_title():
    assert quality_ok(page(_prose(200), title="Page not found")) == (False, "boilerplate")


def test_quality_rejects_short_boilerplate_in_body():
    text = "Please enable JavaScript to continue. " + _prose(200)
    assert quality_ok(page(text)) == (False, "boilerplate")


def test_quality_keeps_long_article_that_mentions_cookie_policy():
    text = _prose(900) + " Read our cookie policy."
    assert quality_ok(page(text)) == (True, "ok")


def test_quality_rejects_repetitive_pages():
    assert quality_ok(page("word " * 300)) == (False, "repetitive")


def test_quality_rejects_data_dumps():
    numbers = " ".join(f"{i}.{i % 7}" for i in range(2000, 2300))
    assert quality_ok(page(numbers)) == (False, "not prose")


# ---------------------------------------------------------------- crawl_into_index


class FakeCrawler:
    """Stands in for Crawler: yields prepared pages and counts how many it produced."""

    def __init__(self, pages):
        self.pages = pages
        self.produced = 0
        self.follow_links = None

    async def crawl(self, seeds, *, scope=None, follow_links=True):
        self.follow_links = follow_links
        for p in self.pages:
            self.produced += 1
            yield p


def _pages():
    """2 short pages, 3 good ones, and a copy of the first good page under another URL."""
    good = [Page(f"https://a.dev/g{i}", f"G{i}", _prose(300 + i), "seed") for i in range(3)]
    return [
        Page("https://a.dev/s1", "S1", _prose(20), "seed"),
        good[0],
        Page("https://a.dev/s2", "S2", _prose(30), "seed"),
        Page("https://a.dev/print", "G0 (print)", good[0].text, "seed"),
        good[1],
        good[2],
    ]


async def _crawl(crawler, queue, **kw):
    args = {"scope": None, "source": "label", "max_pages": 10, "min_words": 150} | kw
    return await crawl_into_index(crawler, ["https://a.dev/"], enqueue=queue, **args)


async def test_crawl_queues_good_pages_and_reports_rejections():
    queue = RecordingQueue()
    report = await _crawl(FakeCrawler(_pages()), queue)
    assert (report.fetched, report.queued, report.duplicates) == (6, 3, 1)
    assert dict(report.rejected) == {"too short": 2}
    assert [kind for kind, _ in queue.jobs] == ["index_page"] * 3
    assert {payload["source"] for _, payload in queue.jobs} == {"label"}
    assert [payload["url"] for _, payload in queue.jobs] == [
        "https://a.dev/g0",
        "https://a.dev/g1",
        "https://a.dev/g2",
    ]


async def test_crawl_stops_at_max_pages_without_draining_the_crawler():
    crawler = FakeCrawler(_pages())
    queue = RecordingQueue()
    report = await _crawl(crawler, queue, max_pages=2)
    assert report.queued == 2 and len(queue.jobs) == 2
    assert crawler.produced < len(crawler.pages)


async def test_crawl_dry_run_queues_nothing_but_counts():
    queue = RecordingQueue()
    report = await _crawl(FakeCrawler(_pages()), queue, dry_run=True)
    assert queue.jobs == [] and report.queued == 3


async def test_crawl_passes_follow_links_to_the_crawler():
    crawler = FakeCrawler([])
    await _crawl(crawler, RecordingQueue(), follow_links=False)
    assert crawler.follow_links is False


async def test_crawl_calls_progress_every_25_fetched_pages():
    pages = [Page(f"https://a.dev/{i}", "T", _prose(300 + i), "seed") for i in range(60)]
    seen = []
    await _crawl(
        FakeCrawler(pages),
        RecordingQueue(),
        max_pages=100,
        progress=lambda r: seen.append(r.fetched),
    )
    assert seen == [25, 50]


def test_report_line_summarizes_counts():
    r = CrawlReport(
        fetched=50, queued=41, duplicates=2, rejected=Counter({"too short": 6, "boilerplate": 3})
    )
    assert r.line() == (
        "fetched 50  queued 41  rejected 9 (too short 6, boilerplate 3)  duplicates 2"
    )
    assert CrawlReport(fetched=3, queued=3).line() == "fetched 3  queued 3"


@respx.mock
async def test_sitemap_seeds_keeps_urls_under_scope_up_to_limit():
    respx.get("https://a.dev/sitemap.xml").respond(
        200,
        text=(
            '<?xml version="1.0"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<url><loc>https://a.dev/docs/1</loc></url>"
            "<url><loc>https://a.dev/blog/2</loc></url>"
            "<url><loc>https://other.dev/docs/3</loc></url>"
            "<url><loc>https://a.dev/docs/4</loc></url>"
            "<url><loc>https://a.dev/docs/5</loc></url>"
            "</urlset>"
        ),
    )

    class FakeFetcher:
        def __init__(self, client):
            self.client = client

    async with httpx.AsyncClient() as c:
        urls = await sitemap_seeds(
            FakeFetcher(c), "https://a.dev/sitemap.xml", "https://a.dev/docs", limit=2
        )
    assert urls == ["https://a.dev/docs/1", "https://a.dev/docs/4"]


# ---------------------------------------------------------------------------- CLI


def test_cli_crawl_parses_options():
    from sift.cli.sift import _parser

    args = _parser().parse_args(
        ["crawl", "https://a.dev/docs/", "--max-pages", "5", "--dry-run", "--no-follow"]
    )
    assert args.urls == ["https://a.dev/docs/"]
    assert (args.max_pages, args.dry_run, args.no_follow) == (5, True, True)
    assert args.delay is None and args.min_words is None  # resolved from settings at run time


def test_cli_crawl_parses_collection_and_sitemap():
    from sift.cli.sift import _parser

    p = _parser()
    assert p.parse_args(["crawl", "--collection", "devdocs"]).collection == "devdocs"
    assert p.parse_args(["crawl", "--sitemap", "https://a.dev/s.xml"]).sitemap


def test_cli_index_refresh_parses_options():
    from sift.cli.sift import _parser

    args = _parser().parse_args(["index", "refresh", "--older-than-days", "7", "--prune"])
    assert (args.older_than_days, args.limit, args.prune) == (7, 200, True)


@pytest.mark.parametrize(
    "argv",
    [
        ["crawl"],  # no input
        ["crawl", "https://a.dev/", "--sitemap", "https://a.dev/s.xml"],  # two inputs
        ["crawl", "https://a.dev/", "--collection", "devdocs"],
    ],
)
def test_cli_crawl_needs_exactly_one_input(argv):
    from sift.cli.sift import main

    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_cli_search_parses_index_only():
    from sift.cli.sift import _parser

    assert _parser().parse_args(["search", "q", "--index-only"]).index_only is True
    assert _parser().parse_args(["search", "q"]).index_only is False


def test_cli_similar_parses_options():
    from sift.cli.sift import _parser

    args = _parser().parse_args(["similar", "https://a.dev/x", "--no-live", "--max-results", "3"])
    assert (args.url, args.no_live, args.max_results) == ("https://a.dev/x", True, 3)
