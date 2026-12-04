"""find_similar: a source becomes one vector; neighbours come from the index (and a live search)."""

import math
from contextlib import asynccontextmanager

import fakeredis
import pytest
from fastapi.testclient import TestClient

from sift.api.deps import Engine
from sift.api.main import create_app
from sift.api.ratelimit import RateLimiter
from sift.config import Settings
from sift.pipeline import similar as similar_mod
from sift.pipeline.cache import QueryCache, similar_cache_key
from sift.pipeline.candidates import normalize_url
from sift.pipeline.embed import centroid, cosine
from sift.pipeline.fetch import FetchError
from sift.pipeline.models import Page, Passage, SimilarHit
from sift.pipeline.similar import (
    SourceUnavailable,
    _similarity_query,
    _title_core,
    find_similar_pages,
    merge_hits,
)
from sift.providers.base import Candidate, QuotaManager

from .conftest import FakeEmbedder, FakeIndex, FakeProvider

SRC_URL = "https://docs.dev/asyncio/tasks"
SRC_TEXT = "asyncio task groups cancel sibling tasks when one of them raises an exception"
EMB = FakeEmbedder()


def passage(url: str, text: str, *, origin="index", title=None) -> Passage:
    page = Page(url, title or f"Doc {url}", text, "web", origin=origin, sources=["local"])
    return Passage(page, text, 0, len(text), embedding=EMB._vec(text))


def sim_hit(url: str, score: float, text: str = SRC_TEXT, **kw) -> SimilarHit:
    return SimilarHit(passage(url, text, **kw), score)


def indexed_source(texts: list[str], title="Task groups in asyncio") -> dict:
    page = Page(SRC_URL, title, "\n\n".join(texts), "docs", origin="index", sources=["local"])
    return {
        normalize_url(SRC_URL): [Passage(page, t, 0, len(t), embedding=EMB._vec(t)) for t in texts]
    }


def engine(index=None, providers=(), embedder=None, fetcher=None, **settings):
    return Engine(
        Settings(**settings),
        list(providers),
        QuotaManager(
            fakeredis.FakeAsyncRedis(decode_responses=True),
            {p.name: (p.cap, p.period) for p in providers},
        ),
        embedder=embedder or FakeEmbedder(),
        index=index or FakeIndex(),
        fetcher=fetcher,
    )


async def go(e, **over):
    args = dict(
        url=SRC_URL,
        text=None,
        max_results=5,
        include_domains=[],
        exclude_domains=[],
        exclude_source_domain=False,
        live=False,
        min_score=0.0,
    )
    return await find_similar_pages(e, **(args | over))


# ---------------------------------------------------------------------- helpers


def test_centroid_of_identical_vectors_is_that_vector():
    a = EMB._vec(SRC_TEXT)
    assert centroid([a, a]) == pytest.approx(a)


def test_centroid_is_a_unit_vector_between_its_inputs():
    a, b = EMB._vec("asyncio task groups"), EMB._vec("sourdough bread baking")
    c = centroid([a, b])
    assert math.sqrt(sum(x * x for x in c)) == pytest.approx(1.0)
    assert cosine(c, a) > cosine(a, b) and cosine(c, b) > cosine(a, b)


def test_centroid_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        centroid([])


@pytest.mark.parametrize(
    ("title", "core"),
    [
        ("Coroutines and Tasks — Python 3.12.4 documentation", "Coroutines and Tasks"),
        ("GIN Indexes | PostgreSQL", "GIN Indexes"),
        ("React – A JavaScript library", "React"),
        ("Plain title with no separator", "Plain title with no separator"),
        ("A - B", "A - B"),  # the first part is too short to be the page's name
    ],
)
def test_title_core(title, core):
    assert _title_core(title) == core


def test_similarity_query_prefers_a_real_title_over_passage_keywords():
    src = similar_mod.SourceDoc(
        SRC_URL, "Task groups — Python docs", [passage(SRC_URL, "x y")], True
    )
    assert _similarity_query(src) == "Task groups"


def test_similarity_query_falls_back_to_passage_keywords_for_vague_titles():
    text = "the asyncio TaskGroup waits for every task and cancels the rest on failure"
    src = similar_mod.SourceDoc(
        SRC_URL, "React – A JavaScript library", [passage(SRC_URL, text)], True
    )
    q = _similarity_query(src)
    assert "TaskGroup" in q and "the" not in q.split()


# ------------------------------------------------------------------- merge_hits


def merge(hits, **over):
    args = dict(
        source_url=SRC_URL,
        exclude_source_domain=False,
        include=[],
        exclude=[],
        min_score=0.0,
        per_site=3,
        max_results=10,
    )
    return merge_hits(hits, **(args | over))


def urls(hits):
    return [h.passage.page.url for h in hits]


def test_merge_drops_the_source_under_any_spelling():
    hits = [
        sim_hit("https://docs.dev/asyncio/tasks", 1.0),
        sim_hit("https://www.docs.dev/asyncio/tasks/", 0.99),
        sim_hit("https://docs.dev/asyncio/tasks?utm_source=x", 0.98),
        sim_hit("https://other.dev/a", 0.8),
    ]
    assert urls(merge(hits)) == ["https://other.dev/a"]


def test_merge_keeps_the_higher_score_when_a_page_appears_twice():
    hits = [sim_hit("https://a.dev/p", 0.6), sim_hit("https://a.dev/p/", 0.9, origin="live")]
    [only] = merge(hits)
    assert only.score == 0.9 and only.passage.page.origin == "live"


def test_merge_sorts_by_score_and_applies_the_limit():
    hits = [sim_hit(f"https://s{i}.dev/p", s) for i, s in enumerate([0.5, 0.9, 0.7, 0.8])]
    assert [h.score for h in merge(hits, max_results=3)] == [0.9, 0.8, 0.7]


def test_merge_caps_results_per_site():
    hits = [sim_hit(f"https://docs.dev/p{i}", 0.9 - i / 100) for i in range(5)]
    hits.append(sim_hit("https://other.dev/p", 0.1))
    assert urls(merge(hits, per_site=2)) == [
        "https://docs.dev/p0",
        "https://docs.dev/p1",
        "https://other.dev/p",
    ]


def test_merge_domain_filters_and_min_score():
    hits = [
        sim_hit("https://a.dev/p", 0.9),
        sim_hit("https://b.dev/p", 0.8),
        sim_hit("https://c.dev/p", 0.3),
    ]
    assert urls(merge(hits, include=["a.dev", "c.dev"], min_score=0.5)) == ["https://a.dev/p"]
    assert urls(merge(hits, exclude=["a.dev"], min_score=0.5)) == ["https://b.dev/p"]


def test_merge_can_exclude_the_sources_own_domain():
    hits = [sim_hit("https://docs.dev/other", 0.9), sim_hit("https://x.dev/p", 0.8)]
    assert len(merge(hits)) == 2
    assert urls(merge(hits, exclude_source_domain=True)) == ["https://x.dev/p"]


# ------------------------------------------------------------------ the source


async def test_an_indexed_source_costs_no_embedding_and_pads_the_scan():
    emb = FakeEmbedder()
    texts = [f"asyncio passage {i} about task groups and cancellation" for i in range(10)]
    index = FakeIndex(known=indexed_source(texts))
    out = await go(engine(index, embedder=emb))
    assert emb.passage_calls == 0
    assert out.source.from_index and out.passages_used == 8  # only the first 8 build the vector
    [(_, limit, excluded)] = index.similar_calls
    # max_results x overfetch, plus the source's own 10 passages (the nearest of all)
    assert limit == 5 * Settings().similar_overfetch + 10
    assert excluded == [SRC_URL]


async def test_an_unindexed_source_is_fetched_and_embedded_once(monkeypatch):
    async def fake_extract(engine, urls, budget_s):
        return [{"url": SRC_URL, "title": "Task groups", "raw_content": SRC_TEXT * 3}], []

    monkeypatch.setattr(similar_mod, "extract_urls", fake_extract)
    emb = FakeEmbedder()
    out = await go(engine(embedder=emb))
    assert emb.passage_calls == 1
    assert not out.source.from_index and out.source.title == "Task groups"
    assert out.passages_used >= 1


async def test_a_source_that_cannot_be_read_is_an_error(monkeypatch):
    async def fake_extract(engine, urls, budget_s):
        return [], [{"url": SRC_URL, "error": "timeout"}]

    monkeypatch.setattr(similar_mod, "extract_urls", fake_extract)
    with pytest.raises(SourceUnavailable, match="timeout"):
        await go(engine())


async def test_text_is_a_source_too():
    text = "Asyncio task groups\n\n" + SRC_TEXT * 4
    emb = FakeEmbedder()
    out = await go(engine(embedder=emb), url=None, text=text)
    assert out.source.url is None and out.source.title == "Asyncio task groups"
    assert emb.passage_calls == 1


async def test_a_source_that_cannot_be_embedded_is_an_error(monkeypatch):
    class Broken(FakeEmbedder):
        async def embed_passages(self, texts):
            raise RuntimeError("model crashed")

    with pytest.raises(SourceUnavailable, match="embed"):
        await go(engine(embedder=Broken()), url=None, text=SRC_TEXT * 4)


# ------------------------------------------------------------ index + live search


def live_provider(content=SRC_TEXT * 2):
    cand = Candidate(
        "https://live.dev/task-groups", "Task groups explained", "snippet", "web", content=content
    )
    return FakeProvider("web", [cand])


def confident_index(n):
    return FakeIndex(
        known=indexed_source([SRC_TEXT]),
        similar_hits=[sim_hit(f"https://s{i}.dev/p", 0.9) for i in range(n)],
    )


async def test_index_results_come_back_best_first_without_the_source():
    index = FakeIndex(
        known=indexed_source([SRC_TEXT]),
        similar_hits=[
            sim_hit(SRC_URL, 1.0),
            sim_hit("https://b.dev/p", 0.7),
            sim_hit("https://a.dev/p", 0.9),
        ],
    )
    out = await go(engine(index))
    assert urls(out.results) == ["https://a.dev/p", "https://b.dev/p"]
    assert out.providers_used == ["local"]


async def test_live_search_is_skipped_when_the_index_already_has_enough_close_pages():
    provider = live_provider()
    out = await go(engine(confident_index(5), [provider]), live=True, max_results=5)
    assert provider.calls == 0 and len(out.results) == 5
    assert out.timings_ms["live"] == 0


async def test_live_search_widens_a_thin_index_on_the_same_scale():
    provider = live_provider()
    out = await go(engine(confident_index(2), [provider]), live=True, max_results=5)
    assert provider.calls == 1
    by_url = {h.passage.page.url: h for h in out.results}
    live = by_url["https://live.dev/task-groups"]
    assert live.passage.page.origin != "index"
    assert 0.5 < live.score <= 1.0  # same words as the source: a high cosine, not a rank
    assert {"https://s0.dev/p", "https://s1.dev/p"} <= set(by_url)
    assert "web" in out.providers_used


async def test_live_false_never_touches_providers():
    provider = live_provider()
    out = await go(engine(FakeIndex(known=indexed_source([SRC_TEXT])), [provider]), live=False)
    assert provider.calls == 0 and out.results == []


async def test_a_failing_live_search_still_returns_the_index_results():
    broken = FakeProvider("web", error=RuntimeError("down"))
    out = await go(engine(confident_index(2), [broken]), live=True, max_results=5)
    assert len(out.results) == 2


async def test_results_from_the_index_are_touched_for_lru():
    index = confident_index(2)
    e = engine(index)
    await go(e)
    await __import__("asyncio").sleep(0)  # let the background touch run
    assert set(index.touched) == {"https://s0.dev/p", "https://s1.dev/p"}


# --------------------------------------------------------------------- cache key


KEY = dict(
    url=SRC_URL,
    text=None,
    max_results=10,
    include_domains=[],
    exclude_domains=[],
    exclude_source_domain=False,
    live=True,
    min_score=0.0,
)


def test_similar_cache_key_ignores_url_spelling_and_domain_order():
    a = similar_cache_key(**KEY)
    assert similar_cache_key(**{**KEY, "url": "https://www.docs.dev/asyncio/tasks/?utm_x=1"}) == a
    d1 = similar_cache_key(**{**KEY, "include_domains": ["A.dev", "b.dev"]})
    d2 = similar_cache_key(**{**KEY, "include_domains": ["b.dev", "a.dev"]})
    assert d1 == d2 != a


@pytest.mark.parametrize(
    "change",
    [
        {"max_results": 5},
        {"exclude_domains": ["x.dev"]},
        {"exclude_source_domain": True},
        {"live": False},
        {"min_score": 0.5},
        {"url": None, "text": "some text " * 10},
    ],
)
def test_similar_cache_key_changes_with_every_parameter(change):
    assert similar_cache_key(**{**KEY, **change}) != similar_cache_key(**KEY)


def test_similar_cache_key_does_not_store_the_text():
    key = similar_cache_key(**{**KEY, "url": None, "text": "private words " * 10})
    assert key.startswith("sift:qcache:") and "private" not in key


# ------------------------------------------------------------------------ the route


def client_for(index, embedder="default", fetcher=None):
    @asynccontextmanager
    async def lifespan(app):
        r = fakeredis.FakeAsyncRedis(decode_responses=True)
        eng = engine(index, fetcher=fetcher)
        if embedder is None:
            eng.embedder = None
        app.state.engine = eng
        app.state.query_cache = QueryCache(r)
        app.state.rate_limiter = RateLimiter(r)
        yield

    return TestClient(create_app(lifespan))


def test_route_returns_neighbours_with_the_source_described():
    with client_for(confident_index(3)) as c:
        r = c.post("/v1/find_similar", json={"url": SRC_URL, "live": False})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == {
        "url": SRC_URL,
        "title": "Task groups in asyncio",
        "passages_used": 1,
        "from_index": True,
    }
    assert [x["url"] for x in body["results"]] == [f"https://s{i}.dev/p" for i in range(3)]
    top = body["results"][0]
    assert top["origin"] == "index" and 0 < top["score"] <= 1
    assert (body["index_hits"], body["live_hits"], body["cache_hit"]) == (3, 0, False)
    assert {"source", "embed", "index", "live"} <= body["timings_ms"].keys()


def test_route_second_identical_call_is_a_cache_hit():
    with client_for(confident_index(3)) as c:
        first = c.post("/v1/find_similar", json={"url": SRC_URL, "live": False}).json()
        second = c.post("/v1/find_similar", json={"url": SRC_URL, "live": False}).json()
    assert first["cache_hit"] is False and second["cache_hit"] is True
    assert second["results"] == first["results"]


@pytest.mark.parametrize(
    "body",
    [
        {},  # neither url nor text
        {"url": SRC_URL, "text": "x" * 60},  # both
        {"url": "ftp://docs.dev/a"},  # not http(s)
        {"url": SRC_URL, "max_results": 0},
        {"url": SRC_URL, "min_score": 2},
        {"text": "too short"},
    ],
)
def test_route_rejects_bad_requests(body):
    with client_for(FakeIndex()) as c:
        assert c.post("/v1/find_similar", json=body).status_code == 422


def test_route_explains_an_unreadable_source():
    class Failing:
        async def fetch(self, url):
            raise FetchError("disallowed by robots.txt")

    with client_for(FakeIndex(), fetcher=Failing()) as c:
        r = c.post("/v1/find_similar", json={"url": "https://blocked.dev/x"})
    assert r.status_code == 422
    assert r.json()["detail"].startswith("could not read source:")
    assert "robots" in r.json()["detail"]


def test_route_needs_the_embedding_model():
    with client_for(FakeIndex(), embedder=None) as c:
        assert c.post("/v1/find_similar", json={"url": SRC_URL}).status_code == 503


def test_route_accepts_text():
    with client_for(confident_index(2)) as c:
        r = c.post("/v1/find_similar", json={"text": SRC_TEXT * 3, "live": False})
    assert r.status_code == 200
    assert r.json()["source"]["url"] is None
    assert r.json()["source"]["from_index"] is False


async def test_a_slow_source_still_yields_a_vector_from_what_finished():
    class FlakyAfterOneBatch(FakeEmbedder):
        """Embeds the first batch, then fails (a timeout or a crash mid-way)."""

        async def embed_passages(self, texts):
            if self.passage_calls >= 1:
                raise TimeoutError
            return await super().embed_passages(texts)

    words = [f"w{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(4000)]
    long_text = " ".join(words)  # many passages, none indexed
    emb = FlakyAfterOneBatch()
    src = similar_mod.SourceDoc(
        None, "Long page", similar_mod._passages([Page("", "Long page", long_text, "text")]), False
    )
    assert len(src.passages) > similar_mod._EMBED_BATCH  # needs more than one batch
    vec, used = await similar_mod.source_vector(engine(embedder=emb), src)
    assert used == similar_mod._EMBED_BATCH  # the first batch only
    assert len(vec) == len(EMB._vec("x"))


async def test_a_source_whose_first_batch_fails_is_still_an_error():
    class AlwaysFails(FakeEmbedder):
        async def embed_passages(self, texts):
            raise TimeoutError

    src = similar_mod.SourceDoc(
        None, "T", similar_mod._passages([Page("", "T", SRC_TEXT * 3, "text")]), False
    )
    with pytest.raises(SourceUnavailable, match="embed"):
        await similar_mod.source_vector(engine(embedder=AlwaysFails()), src)
