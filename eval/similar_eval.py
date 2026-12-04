"""Score /v1/find_similar with rules (no LLM, no API keys) and write a scorecard.

    SIFT_URL=http://localhost:8077 python eval/similar_eval.py
    python eval/similar_eval.py --only py-asyncio-task,wiki-redis --gap 3
    python eval/similar_eval.py --rescore eval/runs/2026-12-04-similar/similar.jsonl

Each row of ``eval/similar.jsonl`` is a source page with ``topic`` terms that
its neighbours should mention. Every row runs twice: ``index`` (``live: false``,
the local index alone) and ``live`` (widened by a live search when the index is
thin). Per mode:

- ``answered``: the source could be read and the call succeeded
- ``non-empty``: answered with at least one result
- ``on-topic@10``: share of results whose title or passage mentions any topic
  term (a lenient proxy: it catches wrong-subject neighbours, not subtle ones)
- ``same-site@10``: share on the source's own site (docs neighbours live there)
- ``index share``: share of results that came from the local index
- latency p50/p95, cache hits excluded

Run it after crawling (``sift crawl --collection devdocs`` and let ``sift stats``
show an empty queue): the index is the corpus these numbers describe. Raw
responses are saved, so a rescore costs nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import date
from pathlib import Path

import httpx

HERE = Path(__file__).parent
ROWS = HERE / "similar.jsonl"
MODES = {"index": {"live": False}, "live": {"live": True}}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _hay(r: dict) -> str:
    return f"{r.get('title', '')} {r.get('content', '')}".lower()


def score(row: dict) -> dict[str, float]:
    """Per-row checks (0..1); a check that doesn't apply is left out."""
    resp = row["response"]
    out = {"answered": float(resp is not None)}
    results = (resp or {}).get("results") or []
    out["non-empty"] = float(bool(results))
    if results:
        terms = [t.lower() for t in row["topic"]]
        out["on-topic"] = sum(any(t in _hay(r) for t in terms) for r in results) / len(results)
        site = row.get("site")
        if site:
            out["same-site"] = sum(site in r["url"] for r in results) / len(results)
        out["index share"] = sum(r["origin"] == "index" for r in results) / len(results)
    return out


def run(rows: list[dict], base: str, gap: float, out: Path) -> list[dict]:
    headers = (
        {"Authorization": f"Bearer {os.environ['SIFT_API_KEY']}"}
        if os.environ.get("SIFT_API_KEY")
        else {}
    )
    done: list[dict] = []
    first = True
    with httpx.Client(timeout=90) as client, out.open("w") as f:
        for q in rows:
            for mode, extra in MODES.items():
                if not first:
                    time.sleep(gap)
                first = False
                t = time.perf_counter()
                try:
                    r = client.post(
                        f"{base}/v1/find_similar",
                        json={"url": q["url"], "max_results": 10, **extra},
                        headers=headers,
                    )
                    resp, err = (r.json(), None) if r.status_code == 200 else (None, r.text[:200])
                except Exception as e:  # recorded, scored as a miss
                    resp, err = None, str(e)[:200]
                row = {**q, "mode": mode, "elapsed": round(time.perf_counter() - t, 3)}
                row |= {"error": err, "response": resp}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done.append(row)
                n = len((resp or {}).get("results") or [])
                print(f"{q['id']:18} {mode:5} {n:2} results {row['elapsed']:5.1f}s {err or ''}")
    return done


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]


def scorecard(rows: list[dict]) -> str:
    lines = [
        f"# find_similar scorecard ({date.today().isoformat()})",
        "",
        "Rule-based (see `eval/similar_eval.py`); 1.00 is perfect. `on-topic` is a lenient",
        "proxy and the numbers describe *this* index, so read them with its size in mind.",
        "Latency excludes cache hits.",
        "",
        "| mode | sources | answered | non-empty | on-topic@10 | same-site@10 "
        "| index share | p50 s | p95 s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        per = [score(r) for r in rs]

        def col(name: str, per=per) -> str:
            xs = [s[name] for s in per if name in s]
            return f"{statistics.mean(xs):.2f}" if xs else "n/a"

        ts = [r["elapsed"] for r in rs if r["response"] and not r["response"].get("cache_hit")]
        lines.append(
            f"| {mode} | {len(rs)} | {col('answered')} | {col('non-empty')} | {col('on-topic')} "
            f"| {col('same-site')} | {col('index share')} | {_pct(ts, 0.5):.1f} "
            f"| {_pct(ts, 0.95):.1f} |"
        )
    failed = [r for r in rows if r["response"] is None]
    if failed:
        lines += ["", "## Sources that could not be read", ""]
        for r in failed:
            lines.append(f"- `{r['id']}` ({r['mode']}): {(r['error'] or '')[:110]}")
    thin = [
        r for r in rows if r["mode"] == "index" and r["response"] and not r["response"]["results"]
    ]
    if thin:
        lines += ["", "## Index-only answers that came back empty", ""]
        lines += [f"- `{r['id']}` {r['url']}" for r in thin]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated row ids")
    ap.add_argument("--gap", type=float, default=2.0, help="seconds between calls")
    ap.add_argument("--rescore", type=Path, help="score a saved similar.jsonl run")
    today = date.today().isoformat()
    ap.add_argument("--out", type=Path, default=HERE / "runs" / f"{today}-similar")
    args = ap.parse_args()
    if args.rescore:
        rows, out_dir = load(args.rescore), args.rescore.parent
    else:
        queries = load(ROWS)
        if args.only:
            keep = set(args.only.split(","))
            queries = [q for q in queries if q["id"] in keep]
        args.out.mkdir(parents=True, exist_ok=True)
        base = os.environ.get("SIFT_URL", "http://localhost:8000").rstrip("/")
        rows, out_dir = run(queries, base, args.gap, args.out / "similar.jsonl"), args.out
    card = scorecard(rows)
    (out_dir / "SCORECARD.md").write_text(card)
    print("\n" + card)


if __name__ == "__main__":
    main()
