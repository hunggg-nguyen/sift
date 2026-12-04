"""Request/response models. Field names follow Tavily's API so existing Tavily
clients (LangChain, CrewAI) work by changing the base URL."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SearchRequest(BaseModel):
    # Tavily clients send fields we don't use yet (api_key, topic, days, ...).
    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1, max_length=2000)
    # Up to 20 for answer searches; list verticals (people, jobs, …) go to 100.
    max_results: int = Field(5, ge=1, le=100)
    max_tokens: int | None = Field(None, ge=50, le=50_000)
    search_depth: Literal["basic", "advanced"] = "basic"
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    fresh_only: bool = False
    time_range: Literal["day", "week", "month", "year", "d", "w", "m", "y"] | None = None
    include_raw_content: bool = False
    include_answer: bool = False
    # Answer only from the local index: no live engines, no page fetches, no
    # query planner. Works offline; quality depends on what has been indexed.
    index_only: bool = False
    # Which kind of result: "auto" detects it from the query. Answer verticals
    # (web, news, travel, academic, code) quote fetched pages; list verticals
    # (people, videos, social, jobs, shopping, places, site) return many entries
    # from search snippets, with structured `fields`.
    vertical: Literal[
        "auto",
        "web",
        "news",
        "travel",
        "academic",
        "code",
        "people",
        "videos",
        "social",
        "jobs",
        "shopping",
        "places",
        "site",
    ] = "auto"


class SearchResult(BaseModel):
    title: str
    url: str
    content: str
    score: float
    source: str
    sources: list[str]
    published: datetime | None = None
    updated: datetime | None = None
    # raw_content[quote_start:quote_end] == content. Null when the page couldn't
    # be fetched and the provider snippet stands in for it.
    quote_start: int | None = None
    quote_end: int | None = None
    section: str | None = None
    raw_content: str | None = None
    # Structured data for vertical results: channel/duration (videos), name/
    # headline/company (people), salary/location (jobs), price/currency
    # (shopping), address/lat/lon (places). Null for plain web results.
    fields: dict | None = None


class SearchResponse(BaseModel):
    query: str
    answer: str | None = None
    images: list[str] = Field(default_factory=list)
    results: list[SearchResult]
    sub_queries: list[str] | None = None
    vertical: str = "web"
    # Set when auto-detection picked a list vertical that found nothing and the
    # query was retried as web: `vertical` is then "web" and this is the guess.
    detected_vertical: str | None = None
    fell_back_to_web: bool = False
    response_time: float
    providers_used: list[str]
    providers_skipped: dict[str, str]
    cache_hit: bool = False
    # True when live search found nothing (engines rate-limiting, an outage) and
    # this is the last good response for the query, made stale_age_s ago.
    stale: bool = False
    stale_age_s: int | None = None
    cost_usd: float = 0.0
    timings_ms: dict[str, int] = Field(default_factory=dict)
    tokens_used: int | None = None


class FindSimilarRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # Exactly one of these: a page to find neighbours of, or a passage of text.
    url: str | None = Field(None, max_length=2000)
    text: str | None = Field(None, min_length=50, max_length=50_000)
    max_results: int = Field(10, ge=1, le=50)
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    exclude_source_domain: bool = False
    # Widen with a live web search when the index doesn't hold enough close pages.
    live: bool = True
    min_score: float = Field(0.0, ge=0.0, le=1.0)  # drop results below this cosine

    @model_validator(mode="after")
    def _exactly_one_source(self):
        if (self.url is None) == (self.text is None):
            raise ValueError("give exactly one of url or text")
        if self.url is not None and not self.url.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        return self


class SimilarSource(BaseModel):
    url: str | None
    title: str
    passages_used: int  # passages averaged into the source vector
    from_index: bool  # True: the page was already indexed (no fetching or embedding)


class SimilarResult(BaseModel):
    title: str
    url: str
    content: str  # the passage closest to the source
    score: float  # cosine similarity to the source, 0..1
    origin: Literal["index", "live"]
    published: datetime | None = None
    updated: datetime | None = None
    quote_start: int | None = None
    quote_end: int | None = None
    section: str | None = None


class FindSimilarResponse(BaseModel):
    source: SimilarSource
    results: list[SimilarResult]
    index_hits: int
    live_hits: int
    response_time: float
    cache_hit: bool = False
    providers_used: list[str]
    providers_skipped: dict[str, str]
    timings_ms: dict[str, int] = Field(default_factory=dict)


class ExtractRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=20)


class ExtractResult(BaseModel):
    url: str
    title: str
    raw_content: str
    published: datetime | None = None
    updated: datetime | None = None


class ExtractFailedResult(BaseModel):
    url: str
    error: str


class ExtractResponse(BaseModel):
    results: list[ExtractResult]
    failed_results: list[ExtractFailedResult]
    response_time: float


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)
    max_sources: int = Field(5, ge=1, le=10)


class VerifyEvidence(BaseModel):
    url: str
    title: str
    quote: str
    quote_start: int
    quote_end: int
    confidence: float


class VerifyResponse(BaseModel):
    verdict: Literal["supported", "contradicted", "unclear"]
    confidence: float
    supporting: list[VerifyEvidence]
    contradicting: list[VerifyEvidence]
    response_time: float
