import asyncio

import fakeredis
import pytest

from sift.providers.base import Candidate, Provider, QuotaManager


class FakeProvider(Provider):
    def __init__(self, name, results=(), *, delay=0.0, error=None, cap=None, period="month"):
        self.name = name
        self.results = list(results)
        self.delay = delay
        self.error = error
        self.cap = cap
        self.period = period
        self.calls = 0

    async def search(self, query, limit, time_range=None):
        self.calls += 1
        self.last_time_range = time_range
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.results[:limit]


def cand(url, source="x", title=None, snippet=""):
    return Candidate(url=url, title=title or url, snippet=snippet, source=source)


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


@pytest.fixture
def quota_for(redis):
    def make(providers):
        return QuotaManager(redis, {p.name: (p.cap, p.period) for p in providers})

    return make


class FakeEmbedder:
    """Deterministic hashed bag-of-words vectors: similar words → similar vectors."""

    def __init__(self):
        self.passage_calls = 0

    def _vec(self, text):
        import hashlib

        from sift.pipeline.embed import DIM, normalize
        from sift.pipeline.rank import tokenize

        v = [0.0] * DIM
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        return normalize(v)

    async def embed_query(self, query):
        return self._vec(query)

    async def embed_passages(self, texts):
        self.passage_calls += 1
        return [self._vec(t) for t in texts]

    def estimate_ms(self, texts):
        return 0.0


class FakeIndex:
    def __init__(self, hits=(), known=None, texts=None, extractable=None, similar_hits=()):
        self.hits = list(hits)
        self.similar_hits = list(similar_hits)
        self.similar_calls = []
        self.known = known or {}
        self.texts = texts or {}
        self.extractable_pages = extractable or {}
        self.touched = []

    async def search(self, query, qvec, limit):
        return self.hits[:limit]

    async def touch(self, urls):
        self.touched.extend(urls)

    async def similar(self, vec, limit, exclude_urls=()):
        from sift.pipeline.candidates import normalize_url

        self.similar_calls.append((vec, limit, list(exclude_urls)))
        excluded = {normalize_url(u) for u in exclude_urls}
        return [h for h in self.similar_hits if normalize_url(h.passage.page.url) not in excluded]

    async def extractable(self, urls, max_age_days=7):
        from sift.pipeline.candidates import normalize_url

        return {
            normalize_url(u): self.extractable_pages[normalize_url(u)]
            for u in urls
            if normalize_url(u) in self.extractable_pages
        }

    async def known_pages(self, urls):
        from sift.pipeline.candidates import normalize_url

        return {
            normalize_url(u): self.known[normalize_url(u)]
            for u in urls
            if normalize_url(u) in self.known
        }

    async def page_texts(self, urls):
        from sift.pipeline.candidates import normalize_url

        return {
            normalize_url(u): self.texts[normalize_url(u)]
            for u in urls
            if normalize_url(u) in self.texts
        }


class RecordingQueue:
    def __init__(self):
        self.jobs = []

    async def __call__(self, kind, payload):
        self.jobs.append((kind, payload))


@pytest.fixture(autouse=True)
def _fresh_settings():
    """Tests that monkeypatch SIFT_* env vars must not leak cached settings."""
    from sift.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
