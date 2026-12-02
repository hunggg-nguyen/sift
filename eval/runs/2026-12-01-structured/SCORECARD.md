# Sift vs Tavily — structured results (2026-12-01)

**Structured coverage** = share of top-k results (k = max(5, min_results)) carrying >=1 of the vertical's expected typed `fields` (price, company, duration, address, …). Tavily's `/search` returns only title/url/content/score, so it has no typed fields and its coverage is 0 *by design*: that is what the API returns, not a handicap we imposed. `on-topic` (every `must` term present in title+content+fields of the top 5) is a fair relevance proxy both systems can win, not a full relevance judgement; places queries define no `must` terms, so their on-topic cell is `—`. Sift's vertical is auto-detected, never forced. **Tavily was not run live (no `TAVILY_API_KEY`)**; its cells read `n/a (no key)`. Its structured coverage is still 0 by design, since the API has no typed fields.

| vertical | queries | Sift coverage | Tavily coverage | Sift detected | Sift on-topic | Tavily on-topic |
|---|---|---|---|---|---|---|
| news | 5 | **1.00** | n/a (no key) | 1.00 | 1.00 | n/a |
| videos | 5 | **1.00** | n/a (no key) | 1.00 | 1.00 | n/a |
| people | 5 | **0.79** | n/a (no key) | 1.00 | 0.80 | n/a |
| social | 5 | **1.00** | n/a (no key) | 1.00 | 0.92 | n/a |
| jobs | 5 | **0.80** | n/a (no key) | 0.80 | 1.00 | n/a |
| shopping | 5 | **0.08** | n/a (no key) | 1.00 | 1.00 | n/a |
| places | 5 | **0.80** | n/a (no key) | 0.80 | — | n/a |

Sift: 35 queries, 0 errors, 0 stale (scored as misses), 2 cache hits (excluded from latency).

## Latency

Wall time per request from the benchmark client. Sift ran self-hosted on the benchmark machine; Tavily is a remote managed API, so its numbers include the network round trip.

| system | samples | p50 s | p95 s |
|---|---|---|---|
| Sift | 33 | 1.6 | 3.0 |
| Tavily | 0 | n/a (no key) | n/a (no key) |

## Examples — Sift returns typed fields; Tavily returns prose

For each vertical: the first query whose Sift results carry an expected field, Sift's first such result, and Tavily's top result for the same query.

**shopping** — query: `buy keychron k2 keyboard`
- Sift: `Keychron K2 HE review: Analog switches come to Keychron's most p…` — fields: `{"platform": "xda-developers", "name": "Keychron K2 HE", "price": 125.0, "currency": "USD", "price_checked_at": "2026-12-01T19:36:01Z"}`
- Tavily: n/a (no key)

**jobs** — query: `remote python jobs`
- Sift: `Senior Software Engineer (Python) - Remote` — fields: `{"platform": "greenhouse", "company": "Mitratech", "remote": true}`
- Tavily: n/a (no key)

**places** — query: `cafes near Concordia University`
- Sift: `Tim Hortons` — fields: `{"type": "coffeehouse", "address": "1550 Boulevard De Maisonneuve Ouest, Montreal, H3G 1N2, Canada", "lat": 45.4958492, "lon": -73.5786315, "cuisine": "coffee_shop", "opening_hours": "Mo-Su 06:00-21:00", "level": "-2"}`
- Tavily: n/a (no key)

