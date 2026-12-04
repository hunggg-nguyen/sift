from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIFT_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://sift:sift@localhost:5432/sift"
    redis_url: str = "redis://localhost:6379/0"
    user_agent: str = "Sift/0.1 (+https://github.com/hungnguyen1607/sift)"

    # Total time budget for the candidate stage (all providers run in parallel).
    provider_timeout: float = 1.5
    candidates_per_provider: int = 10

    wikipedia_lang: str = "en"
    stackexchange_key: str | None = None
    stackexchange_site: str = "stackoverflow"
    marginalia_key: str = "public"

    # Free web-search fallback tiers (an empty key leaves the tier unbuilt).
    github_token: str | None = None
    openalex_mailto: str | None = None
    brave_key: str | None = None
    tavily_key: str | None = None
    serper_key: str | None = None

    # Self-hosted SearXNG web backend (no keys, no vendor). Set the URL to enable
    # it, e.g. "http://searxng:8080". `search_web` controls when it fires:
    #   "always" — every cache miss (default); "auto" — thin/recency/advanced;
    #   "off" — never.
    searxng_url: str | None = None
    search_web: str = "always"

    # Live page fetching (per search request).
    fetch_timeout: float = 3.0
    fetch_budget: float = 3.0  # whole fetch + clean stage (advanced)
    fetch_budget_basic: float = 2.0  # tighter budget for basic searches
    fetch_max_bytes: int = 3_000_000
    fetch_pages_basic: int = 5
    fetch_pages_advanced: int = 10
    clean_workers: int = 2

    # Embeddings. The API embeds only the opening words of the top live
    # passages, within a time budget; the worker embeds full passages for the index.
    model_cache: str | None = None
    embed_threads: int = 2
    worker_embed_threads: int = 1
    embed_live_passages: int = 12
    embed_live_words: int = 64
    embed_budget: float = 0.8

    # Ranking.
    local_candidates: int = 30
    per_site_limit: int = 2
    answer_max_results: int = 20
    # List verticals (people, videos, jobs, …): snippet-only entries, paged.
    listing_candidates: int = 20  # per provider
    listing_max_results: int = 100
    listing_max_pages: int = 5  # SearXNG result pages per source
    listing_budget: float = 6.0  # seconds for each of a list vertical's sources
    vertical_budget: float = 4.0  # same, for the sources of news/travel (they rely on them)
    vertical_extra_budget: float = 2.5  # optional extra sources (academic, code)

    # Index growth bound: evict least-recently-used pages beyond `max_pages`
    # and/or pages unused for `page_retention_days`. 0 disables that rule.
    max_pages: int = 0
    page_retention_days: int = 0

    # Index-only / index-first. An `index_only` request searches this many local
    # passages (more than the usual 30: no live candidates add to them).
    index_only_candidates: int = 60
    # Skip live engines when the local index already has `index_first_min_pages`
    # distinct pages whose best passage has cosine >= `index_first_min_cosine`
    # with the query. Off by default: calibrate the threshold with eval/run.py.
    index_first: bool = False
    index_first_min_pages: int = 3
    index_first_min_cosine: float = 0.78

    # Find-similar. The source vector is the centroid of its first passages. The
    # index is scanned for max_results x overfetch passages (then one per page); a
    # live search widens the answer when fewer than max_results index pages reach
    # `similar_live_floor` cosine (bge-small scores unrelated English text around
    # 0.45-0.6 and close topical matches 0.75+).
    similar_source_passages: int = 8
    similar_source_words: int = 128
    similar_embed_budget: float = 4.0
    similar_fetch_budget: float = 4.0
    similar_overfetch: int = 6
    similar_per_site: int = 3
    similar_live_floor: float = 0.70

    # Crawling into the index (`sift crawl`). Pages under this many words are
    # dropped as shells (404s, link lists, login walls); one request per
    # `crawl_delay` seconds to any one host.
    crawl_min_words: int = 150
    crawl_delay: float = 1.0

    # Reranker (advanced depth only), loaded lazily in the API process.
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_passages: int = 15
    rerank_budget: float = 1.5
    rerank_tokens: int = 256

    # Caches.
    query_cache_ttl: int = 24 * 3600
    query_cache_short_ttl: int = 3600
    # Fresh-cache TTL per vertical (others use query_cache_ttl): news goes
    # stale fast, travel guides and papers barely change.
    vertical_cache_ttl: dict[str, int] = {
        "news": 3600,
        "social": 3 * 3600,
        "travel": 7 * 24 * 3600,
        "academic": 7 * 24 * 3600,
    }
    # The last good response for a query is kept this long and served (marked
    # stale) when a live search comes back empty, e.g. while engines rate-limit.
    stale_cache_ttl: int = 7 * 24 * 3600
    url_cache_ttl: int = 24 * 3600

    # SearXNG + vertical tuning.
    # How long SearXNG waits for its engines before answering with what it has
    # (its `timeout_limit`); vertical categories include slow ones like Vimeo.
    searxng_engine_timeout: float = 2.0
    searxng_category_engine_timeout: float = 1.5
    # Engine cutoff for shopping's extra "<item> price" query. 1.2 s was
    # measured: the engines that find store pages often miss it, and price
    # fields fell from 0.50 to 0.06.
    shopping_price_query_timeout: float = 2.0
    # Fetching product/job pages for their JSON-LD (prices, salaries).
    structured_fetch_budget: float = 1.3
    # Web search: if the free providers look thin after this long, start the
    # web backend alongside them instead of after them.
    fallback_hedge: float = 0.5
    # Embedding second opinion when the vertical rules say plain web (VerticalKNN).
    vertical_knn: bool = True

    # Auth + rate limit.
    auth: str = "off"  # "off" (anonymous) or "on" (require a Bearer/body key)
    rpm_limit: int = 60
    key_cache_ttl: int = 60

    # Optional answer/planner/verify model (off by default; self-hosters point it
    # at any Anthropic or OpenAI-compatible endpoint).
    llm_provider: str | None = None  # "anthropic" | "openai"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_timeout: float = 4.0

    # Set to a comma-separated list to restrict providers, e.g. "local,wikipedia".
    enabled_providers: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
