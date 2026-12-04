from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Annotated, Protocol

from fastapi import Depends, Request

from sift.config import Settings
from sift.pipeline.embed import Embedder
from sift.pipeline.fetch import Fetcher
from sift.pipeline.models import Page, Passage, SimilarHit
from sift.providers import Provider, QuotaManager

log = logging.getLogger(__name__)


class Index(Protocol):
    async def search(self, query: str, query_vec, limit: int) -> list[Passage]: ...
    async def known_pages(self, urls: list[str]) -> dict[str, list[Passage]]: ...
    async def page_texts(self, urls: list[str]) -> dict[str, str]: ...
    async def touch(self, urls: list[str]) -> None: ...
    async def similar(
        self, vec: list[float], limit: int, exclude_urls: list[str]
    ) -> list[SimilarHit]: ...


class Enqueuer(Protocol):
    async def __call__(self, kind: str, payload: dict) -> object: ...


@dataclass
class Engine:
    """Everything a request needs, built once at startup."""

    settings: Settings
    providers: list[Provider]
    quota: QuotaManager
    fallbacks: list[Provider] = field(default_factory=list)
    # Providers only some verticals use (job feeds, travel guides), by name.
    vertical_providers: dict[str, Provider] = field(default_factory=dict)
    fetcher: Fetcher | None = None
    embedder: Embedder | None = None
    index: Index | None = None
    enqueue: Enqueuer | None = None
    clean_executor: Executor | None = None
    page_cache: object | None = None
    reranker: object | None = None
    llm: object | None = None
    # Embedding-based second opinion on vertical detection (VerticalKNN).
    vertical_knn: object | None = None
    _bg: set = field(default_factory=set)

    def schedule_index(self, pages: list[Page]) -> None:
        """Queue pages for the index writer without making the request wait."""
        if self.enqueue is None or not pages:
            return
        from sift.worker.jobs import page_payload

        async def run():
            for page in pages:
                try:
                    await self.enqueue("index_page", page_payload(page))
                except Exception as e:
                    log.warning("could not enqueue %s: %r", page.url, e)

        task = asyncio.create_task(run())
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    def schedule_touch(self, urls: list[str]) -> None:
        """Mark returned pages as recently used (LRU), off the request path."""
        index = self.index
        if index is None or not urls:
            return

        async def run():
            try:
                await index.touch(urls)
            except Exception as e:
                log.warning("could not touch pages: %r", e)

        task = asyncio.create_task(run())
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)


def get_engine(request: Request) -> Engine:
    return request.app.state.engine


EngineDep = Annotated[Engine, Depends(get_engine)]
