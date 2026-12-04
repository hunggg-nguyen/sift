"""index_only (no live engines at all) and index-first (skip them when the index is sure)."""

import pytest

from sift.api.deps import Engine
from sift.config import Settings
from sift.pipeline.models import Page, Passage
from sift.pipeline.search import run_search
from sift.providers.base import Candidate, QuotaManager

from .conftest import FakeEmbedder, FakeIndex, FakeProvider

QUERY = "asyncio task groups exceptions"
EMB = FakeEmbedder()


def engine(providers, index=None, settings=None, llm=None):
    import fakeredis

    return Engine(
        settings=settings or Settings(),
        providers=providers,
        quota=QuotaManager(
            fakeredis.FakeAsyncRedis(decode_responses=True),
            {p.name: (p.cap, p.period) for p in providers},
        ),
        embedder=EMB,
        index=index or FakeIndex(),
        llm=llm,
    )


def hit(url: str, text: str) -> Passage:
    """An indexed passage, embedded like the worker would (so cosine to a query works)."""
    page = Page(url, "Doc " + url, text, "web", origin="index", sources=["local"])
    return Passage(page, text, 0, len(text), embedding=EMB._vec(text))


def live_provider(name="web"):
    c = Candidate("https://live.example/page", "Live page", f"{QUERY} live snippet", name)
    return FakeProvider(name, [c])


class SpyLLM:
    """Records planner calls (a configured LLM is how the planner would go remote)."""

    configured = True

    def __init__(self):
        self.calls = 0

    async def chat_json(self, system, user):
        self.calls += 1
        return None


# ------------------------------------------------------------------ index_only


async def test_index_only_answers_from_the_index_without_touching_providers():
    provider = live_provider()
    index = FakeIndex(
        hits=[
            hit("https://docs.a.dev/tg", "asyncio task groups cancel siblings when one raises"),
            hit("https://docs.b.dev/exc", "exception groups collect asyncio task exceptions"),
        ]
    )
    out = await run_search(engine([provider], index), QUERY, index_only=True)
    assert provider.calls == 0
    assert {r.passage.page.url for r in out.results} == {
        "https://docs.a.dev/tg",
        "https://docs.b.dev/exc",
    }
    assert out.providers_used == ["local"]
    assert out.providers_skipped == {"live": "index_only"}
    assert out.cache_hit is False  # nothing was fetched, but this isn't a cached answer


async def test_index_only_with_an_empty_index_returns_nothing_not_an_error():
    provider = live_provider()
    out = await run_search(engine([provider]), QUERY, index_only=True)
    assert out.results == [] and provider.calls == 0
    assert out.providers_used == []


async def test_index_only_never_calls_the_llm_planner():
    spy = SpyLLM()
    index = FakeIndex(hits=[hit("https://docs.a.dev/tg", "asyncio task groups exceptions")])
    await run_search(engine([live_provider()], index, llm=spy), QUERY, index_only=True)
    assert spy.calls == 0


async def test_planner_runs_without_index_only():  # control for the test above
    spy = SpyLLM()
    await run_search(engine([live_provider()], llm=spy), QUERY)
    assert spy.calls == 1


async def test_index_only_turns_list_verticals_into_a_web_answer():
    provider = live_provider()
    index = FakeIndex(hits=[hit("https://docs.a.dev/py", "remote python jobs board listing")])
    out = await run_search(engine([provider], index), "remote python jobs", index_only=True)
    assert out.vertical == "web"
    assert out.detected_vertical == "jobs"
    assert out.fell_back_to_web is False  # the vertical never ran, so nothing "fell back"
    assert "vertical:jobs" in out.providers_skipped
    assert provider.calls == 0


async def test_index_still_answers_when_every_live_provider_is_down():
    down = [
        FakeProvider("a", error=RuntimeError("down")),
        FakeProvider("b", error=RuntimeError("down")),
    ]
    index = FakeIndex(hits=[hit("https://docs.a.dev/tg", "asyncio task groups exceptions")])
    out = await run_search(engine(down, index), QUERY)  # a normal search, not index_only
    assert [r.passage.page.url for r in out.results] == ["https://docs.a.dev/tg"]
    assert {"a", "b"} <= set(out.providers_skipped)


# ----------------------------------------------------------------- index-first


def confident_hits(n: int) -> list[Passage]:
    """n distinct pages whose passage text equals the query (cosine 1.0)."""
    return [hit(f"https://site{i}.dev/p", QUERY) for i in range(n)]


def first_engine(provider, hits, **settings):
    return engine([provider], FakeIndex(hits=hits), Settings(index_first=True, **settings))


async def test_index_first_skips_live_engines_when_the_index_is_confident():
    provider = live_provider()
    out = await run_search(first_engine(provider, confident_hits(3)), QUERY)
    assert provider.calls == 0
    assert out.providers_skipped == {"live": "index_first"}
    assert out.results


async def test_index_first_still_goes_live_when_the_index_is_thin():
    provider = live_provider()
    await run_search(first_engine(provider, confident_hits(2)), QUERY)  # needs 3 pages
    assert provider.calls == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_range": "week"},
        {"fresh_only": True},
        {"include_domains": ["site0.dev", "site1.dev"]},  # leaves only 2 qualifying pages
    ],
)
async def test_index_first_goes_live_for_fresh_or_filtered_asks(kwargs):
    provider = live_provider()
    await run_search(first_engine(provider, confident_hits(3)), QUERY, **kwargs)
    assert provider.calls == 1


async def test_index_first_goes_live_for_recency_words():
    provider = live_provider()
    query = "latest " + QUERY
    hits = [hit(f"https://site{i}.dev/p", query) for i in range(3)]
    await run_search(first_engine(provider, hits), query)
    assert provider.calls == 1


async def test_index_first_ignores_passages_that_are_not_close_to_the_query():
    provider = live_provider()
    far = [hit(f"https://site{i}.dev/p", "sourdough bread baking hydration") for i in range(3)]
    await run_search(first_engine(provider, far), QUERY)
    assert provider.calls == 1


async def test_index_first_is_off_by_default():
    provider = live_provider()
    await run_search(engine([provider], FakeIndex(hits=confident_hits(3))), QUERY)
    assert provider.calls == 1
