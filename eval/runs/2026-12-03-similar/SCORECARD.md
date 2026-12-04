# find_similar scorecard (2026-12-03)

Rule-based (see `eval/similar_eval.py`); 1.00 is perfect. `on-topic` is a lenient
proxy and the numbers describe *this* index, so read them with its size in mind.
Latency excludes cache hits.

| mode | sources | answered | non-empty | on-topic@10 | same-site@10 | index share | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|
| index | 18 | 0.94 | 0.94 | 0.93 | 0.33 | 1.00 | 0.0 | 1.0 |
| live | 18 | 0.94 | 0.94 | 0.92 | 0.26 | 0.94 | 0.0 | 3.0 |

## Sources that could not be read

- `redis-streams` (index): {"detail":"could not read source: page too large"}
- `redis-streams` (live): {"detail":"could not read source: failed recently; skipping"}
