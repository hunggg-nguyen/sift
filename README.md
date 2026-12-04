# Sift
Cute little project for anyone needing web search engine for their ai agents

A self-hosted web-search engine for AI agents. Returns the best web passages with exact quote citations, inside a token budget — free, no vendor keys.

## How it works

clone → configure → start → check → search → connect your agent

1. **clone** — `git clone https://github.com/hungnguyen1607/sift && cd sift` — gets the code.
2. **configure** — `cp .env.example .env` — defaults work; all keys optional. Set a SearXNG secret: `SEARXNG_SECRET=$(openssl rand -hex 32) && sed -i "s/CHANGE_ME/$SEARXNG_SECRET/" searxng-settings.yml`.
3. **start** — `docker compose up -d --build` — runs api, worker, postgres, redis, searxng.
4. **check** — `docker compose exec api sift doctor` — verifies DB, Redis, SearXNG, and outbound access.
5. **search** — `curl -s localhost:8000/v1/search -H 'content-type: application/json' -d '{"query":"how do I reverse a list in python"}'` — returns cited passages.
6. **connect** — `claude mcp add sift -- python -m sift.mcp_server`, or `from sift import search` — lets your agent search through it.

Port 8000 taken? use `SIFT_PORT=8077 docker compose up -d --build`. API docs at `/docs`.

## Build your own index

Everything Sift fetches is kept in a local index (Postgres + pgvector). You can also fill it on purpose: `sift crawl` crawls the sites you choose, drops pages that aren't worth indexing (404s, login walls, link lists, data dumps), and queues the rest for the worker to embed in the background.

```bash
# One docs section. The scope is a URL prefix, so give it explicitly.
docker compose exec api sift crawl https://docs.python.org/3/library/asyncio.html \
    --scope https://docs.python.org/3/library/asyncio --max-pages 40
docker compose exec api sift crawl --sitemap https://example.com/sitemap.xml --max-pages 200
docker compose exec api sift crawl --collection devdocs --max-pages 20   # ten official docs sites
docker compose exec api sift stats                        # pages by source, worker queue
docker compose exec api sift index refresh --older-than-days 30   # re-crawl the stalest pages
```

It is polite: robots.txt is honoured on every fetch (a site that disallows crawlers is skipped; nodejs.org does), at one request per second per host. It reads HTML only, so a site that serves Markdown to crawlers (docs.docker.com) yields nothing. Embedding runs on one CPU thread at roughly 0.7 seconds per passage (measured on the worker container's 1-CPU limit), so a typical docs page takes 5 to 15 seconds and a long one up to a minute; a 150-page crawl takes the worker about half an hour. If you set `SIFT_MAX_PAGES` or `SIFT_PAGE_RETENTION_DAYS`, the worker evicts least-recently-used pages, so leave both at `0` for a curated corpus.

## Index-only search

```bash
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
  -d '{"query":"how do asyncio task groups handle exceptions","index_only":true}'
```

`index_only` answers from the local index alone: no search engines, no page fetches, no query-planning LLM. It works offline and `providers_used` is `["local"]`. It is only as good as what you have indexed (check with `sift doctor` or `sift stats`), and list verticals such as jobs and shopping fall back to a plain web-shaped answer because their results are built from live engine snippets.

Measured on 20 coding questions against an index of about 1,700 pages: a normal search took 2.33 s at p50 (4.07 s p95) and index-only took 0.11 s (0.14 s p95), and both returned results for every question. That is a speed figure, not a quality one: relevance was not judged (the judge needs an LLM key). Reading the top result of 10 of those questions by hand, 5 were clearly on topic, 3 loosely related and 2 off topic, so expect index-only to be faster and thinner. Reproduce with `python eval/run.py --systems sift_basic,sift_index --category coding`.

`SIFT_INDEX_FIRST=true` goes one step further for normal searches: when the index already holds 3 pages with a passage within cosine 0.78 of the query, the live engines are skipped (never for recent or time-ranged asks). It is off by default, and the thresholds are starting points that have not been calibrated against a relevance eval.

## Find similar

```bash
curl -s localhost:8000/v1/find_similar -H 'content-type: application/json' \
  -d '{"url":"https://docs.python.org/3/library/asyncio-task.html","max_results":8}'
```

Give a `url` (or a passage of `text`) and get back the pages closest to it in meaning. The source becomes one vector, the centroid of its first passages' embeddings, and the index is searched by vector distance alone, with no keywords, returning the best passage per page and the cosine similarity as `score`. If fewer than `max_results` index pages are close enough, a live web search seeded with the source's title widens the answer, and its passages are scored against the same vector so the two kinds merge on one scale (`origin` says which is which). Every call also grows the index: the source and any live pages are queued for indexing.

This is neural retrieval over *your* index, not over the web: recall is bounded by what you have crawled. Measured with `python eval/similar_eval.py` on 18 documentation and Wikipedia pages against an index of about 1,700 pages: 17 sources were readable (one page exceeded the 3 MB fetch limit), 93% of index-only results mentioned a term from the source's topic (a lenient check), and latency was 1.0 s at p95 index-only and 3.0 s with live widening. Most of those sources were already indexed, which is why the median is near zero; an unindexed page costs a fetch plus about 1.5 s of embedding the first time. `sift similar URL` and an MCP `find_similar` tool do the same from the CLI and from agents.

## Development

```bash
pip install -e '.[dev]'
pytest -q                                      # 750+ tests
pytest --cov=sift --cov-report=term-missing    # 84% coverage (branch)
```

The Postgres integration tests are skipped unless `SIFT_TEST_DATABASE_URL` points at a database; they **truncate its tables**, so use a throwaway one (coverage is 86% with them):

```bash
docker run -d --rm --name sift-testdb -p 55432:5432 -e POSTGRES_USER=sift \
  -e POSTGRES_PASSWORD=sift -e POSTGRES_DB=sift_test pgvector/pgvector:pg16
SIFT_TEST_DATABASE_URL=postgresql://sift:sift@localhost:55432/sift_test pytest -q
```
