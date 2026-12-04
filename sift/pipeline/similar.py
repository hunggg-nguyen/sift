"""Find pages similar to a URL or a passage of text ("more like this").

Neural, not keyword: the source becomes one vector, the normalized centroid of
its first passages' embeddings, and the local index is searched by vector
distance alone (HNSW), one best passage per page. When the index is thin, a live
web search seeded with the source's title widens the pool, and every live
passage is scored against the same vector, so local and live results share one
cosine scale and merge honestly. Each call also grows the index: the source and
the live pages are queued for indexing as a side effect of reading them.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sift.pipeline.candidates import domain_of, domain_ok, normalize_url
from sift.pipeline.embed import centroid, cosine, embedding_input
from sift.pipeline.extract import extract_urls
from sift.pipeline.keywords import keyword_query
from sift.pipeline.materialize import _known_pages, _passages
from sift.pipeline.models import Page, Passage, SimilarHit
from sift.pipeline.search import run_search
from sift.pipeline.shared import _ms

if TYPE_CHECKING:
    from sift.api.deps import Engine

log = logging.getLogger(__name__)

_TEXT_TITLE_CHARS = 120  # a text source's title is its first line, cut to this
# " | ", " - ", " — ", " · " between a page's own name and its site's name.
_TITLE_SEP = re.compile(r"\s+[|–—·-]\s+")
_MIN_TITLE_WORDS = 2  # a one-word title ("React") is too vague to search the web with
_SEED_WORDS = 40  # words of the first passage used when the title can't seed a search
# Source passages embedded per call. Small batches mean a slow page still yields
# a vector from whatever finished within the budget, instead of nothing.
_EMBED_BATCH = 4


class SourceUnavailable(Exception):
    """The source couldn't be fetched, cleaned or embedded."""


@dataclass(slots=True)
class SourceDoc:
    url: str | None
    title: str
    passages: list[Passage]  # every passage we have for it (indexed, or freshly chunked)
    from_index: bool


@dataclass(slots=True)
class SimilarOutcome:
    source: SourceDoc
    passages_used: int
    results: list[SimilarHit]
    providers_used: list[str]
    providers_skipped: dict[str, str]
    timings_ms: dict[str, int]


# ------------------------------------------------------------------- the source


async def resolve_source(engine: Engine, *, url: str | None, text: str | None) -> SourceDoc:
    """The source's passages. An indexed page costs nothing: its passages come
    with their stored embeddings. Otherwise it's fetched (which also queues it
    for indexing, so the next call for it is free) and chunked."""
    if text is not None:
        title = text.strip().splitlines()[0][:_TEXT_TITLE_CHARS] or "(text)"
        page = Page(url="", title=title, text=text, source="text")
        return SourceDoc(None, title, _passages([page]), from_index=False)

    if url is None:
        raise SourceUnavailable("give a url or text")
    indexed = (await _known_pages(engine, [url])).get(normalize_url(url))
    if indexed:
        return SourceDoc(url, indexed[0].page.title, indexed, from_index=True)

    results, failed = await extract_urls(
        engine, [url], budget_s=engine.settings.similar_fetch_budget
    )
    if not results:
        raise SourceUnavailable(failed[0]["error"] if failed else "no content")
    r = results[0]
    page = Page(r["url"], r.get("title") or url, r["raw_content"], r.get("source", "extract"))
    return SourceDoc(url, page.title, _passages([page]), from_index=False)


async def source_vector(engine: Engine, src: SourceDoc) -> tuple[list[float], int]:
    """One vector for the source and how many passages built it. Uses passage
    embeddings (symmetric, no query prefix): this compares documents, not a
    question to a document. Stored embeddings are reused; the rest are embedded
    in small batches until the budget runs out, and whatever finished is used."""
    cfg = engine.settings
    if engine.embedder is None:
        raise SourceUnavailable("no embedding model")
    used = src.passages[: cfg.similar_source_passages]
    vecs = [p.embedding for p in used if p.embedding is not None]
    missing = [p for p in used if p.embedding is None]
    if missing:
        texts = [
            embedding_input(p.page.title, p.heading, p.text, cfg.similar_source_words)
            for p in missing
        ]
        deadline = time.perf_counter() + cfg.similar_embed_budget
        for i in range(0, len(texts), _EMBED_BATCH):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                vecs += await asyncio.wait_for(
                    engine.embedder.embed_passages(texts[i : i + _EMBED_BATCH]), remaining
                )
            except Exception as e:  # a timeout or model error: use what we have
                log.warning("source embedding stopped after %s passages: %r", len(vecs), e)
                break
    if not vecs:
        raise SourceUnavailable("could not embed the source")
    return centroid(vecs), len(vecs)


# ------------------------------------------------------------- widening: live


def _title_core(title: str) -> str:
    """'Coroutines and Tasks — Python 3.12.4 documentation' → 'Coroutines and
    Tasks'. Most sites put the page's own name first and the site's last."""
    first = _TITLE_SEP.split(title.strip(), maxsplit=1)[0].strip()
    return first if len(first) > 2 else title.strip()


def _similarity_query(src: SourceDoc) -> str:
    """Keywords that find the source's neighbours on the live web."""
    core = _title_core(src.title)
    if core and core != src.url and len(core.split()) >= _MIN_TITLE_WORDS:
        return core
    words = " ".join(p.text for p in src.passages[:1]).split()[:_SEED_WORDS]
    return keyword_query(" ".join(words))


async def _live_similar(
    engine: Engine,
    src: SourceDoc,
    vec: list[float],
    max_results: int,
    include: list[str],
    exclude: list[str],
) -> tuple[list[SimilarHit], list[str], dict[str, str]]:
    """Hits from a live web search, each scored against the source vector.
    Returns (hits, providers used, providers skipped)."""
    cfg = engine.settings
    try:
        outcome = await run_search(
            engine,
            _similarity_query(src),
            max_results=min(2 * max_results, cfg.answer_max_results),
            depth="basic",
            include_domains=include,
            exclude_domains=exclude,
            vertical="web",
        )
    except Exception as e:  # the live step only widens; never fail the request over it
        log.warning("live similar search failed: %r", e)
        return [], [], {"live": f"error: {type(e).__name__}"}
    passages = [r.passage for r in outcome.results]
    need = [p for p in passages if p.embedding is None]
    if need and engine.embedder is not None:
        texts = [
            embedding_input(p.page.title, p.heading, p.text, cfg.similar_source_words) for p in need
        ]
        try:
            vecs = await asyncio.wait_for(
                engine.embedder.embed_passages(texts), cfg.similar_embed_budget
            )
            for p, v in zip(need, vecs, strict=True):
                p.embedding = v
        except Exception as e:  # unscored passages are dropped below
            log.warning("live passage embedding failed: %r", e)
    # A passage that couldn't be embedded has no score on the shared scale: drop it.
    hits = [SimilarHit(p, cosine(vec, p.embedding)) for p in passages if p.embedding is not None]
    return hits, outcome.providers_used, outcome.providers_skipped


# ---------------------------------------------------------------------- merging


def merge_hits(
    hits: list[SimilarHit],
    *,
    source_url: str | None,
    exclude_source_domain: bool,
    include: list[str],
    exclude: list[str],
    min_score: float,
    per_site: int,
    max_results: int,
) -> list[SimilarHit]:
    """One best passage per page, best first: the source itself is dropped, the
    domain filters and ``min_score`` applied, and no site takes more than
    ``per_site`` slots."""
    src_norm = normalize_url(source_url) if source_url else None
    src_domain = domain_of(source_url) if source_url else None
    best: dict[str, SimilarHit] = {}
    for h in hits:
        url = h.passage.page.url
        key = normalize_url(url)
        if key == src_norm or h.score < min_score or not domain_ok(url, include, exclude):
            continue
        if exclude_source_domain and src_domain and domain_of(url) == src_domain:
            continue
        if key not in best or h.score > best[key].score:
            best[key] = h
    out: list[SimilarHit] = []
    per_domain: Counter[str] = Counter()
    for h in sorted(best.values(), key=lambda h: -h.score):
        domain = domain_of(h.passage.page.url)
        if per_domain[domain] >= per_site:
            continue
        per_domain[domain] += 1
        out.append(h)
        if len(out) >= max_results:
            break
    return out


# ------------------------------------------------------------------ orchestrator


async def find_similar_pages(
    engine: Engine,
    *,
    url: str | None,
    text: str | None,
    max_results: int,
    include_domains: list[str],
    exclude_domains: list[str],
    exclude_source_domain: bool,
    live: bool,
    min_score: float,
) -> SimilarOutcome:
    cfg = engine.settings
    timings: dict[str, int] = {}

    t = time.perf_counter()
    src = await resolve_source(engine, url=url, text=text)
    timings["source"] = _ms(t)

    t = time.perf_counter()
    vec, passages_used = await source_vector(engine, src)
    timings["embed"] = _ms(t)

    merge = dict(
        source_url=src.url,
        exclude_source_domain=exclude_source_domain,
        include=include_domains,
        exclude=exclude_domains,
        min_score=min_score,
        per_site=cfg.similar_per_site,
        max_results=max_results,
    )

    # The source's own passages are the nearest of all; pad the scan so they
    # can't crowd out the neighbours.
    t = time.perf_counter()
    limit = max_results * cfg.similar_overfetch + (len(src.passages) if src.from_index else 0)
    index_hits: list[SimilarHit] = []
    if engine.index is not None:
        try:
            index_hits = await engine.index.similar(vec, limit, [src.url] if src.url else [])
        except Exception as e:  # a missing index just means a thinner answer
            log.warning("local similar search failed: %r", e)
    timings["index"] = _ms(t)

    used: list[str] = ["local"] if index_hits else []
    skipped: dict[str, str] = {}
    live_hits: list[SimilarHit] = []
    t = time.perf_counter()
    confident = [h for h in merge_hits(index_hits, **merge) if h.score >= cfg.similar_live_floor]
    if live and len(confident) < max_results:
        live_hits, live_used, skipped = await _live_similar(
            engine, src, vec, max_results, include_domains, exclude_domains
        )
        used += [name for name in live_used if name not in used]
    timings["live"] = _ms(t) if live and len(confident) < max_results else 0

    results = merge_hits([*index_hits, *live_hits], **merge)
    engine.schedule_touch([h.passage.page.url for h in results if h.passage.page.origin == "index"])
    return SimilarOutcome(src, passages_used, results, used, skipped, timings)
