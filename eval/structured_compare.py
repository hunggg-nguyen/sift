"""Sift vs Tavily on structured vertical results: the typed ``fields`` Sift
returns that Tavily's API does not. Rule-based, no LLM.

    SIFT_URL=http://localhost:8077 TAVILY_API_KEY=... python eval/structured_compare.py
    python eval/structured_compare.py --only shopping,jobs --gap 5
    python eval/structured_compare.py --rescore eval/runs/2026-12-01-structured/structured.jsonl

Runs every query in ``eval/verticals.jsonl`` that defines ``fields_any`` (the
structured verticals) through both systems and scores, per vertical:

- ``coverage``: share of the top-k results carrying >=1 of the vertical's
  ``fields_any`` keys. Tavily's ``/search`` returns title/url/content/score only
  (no typed fields), so its coverage is 0 by design, not by our scoring. Sift
  responses served ``stale`` (live search failed) count as misses.
- ``on_topic``: share of the top 5 whose title+content+fields contain every
  ``must`` term -- a fair proxy both systems can win.
- ``detected`` (Sift only): the auto-detected vertical is the expected one.
- latency p50/p95 per system; Sift cache hits are excluded.

The vertical is never forced: auto-detection is part of what is measured.
Raw responses are saved next to the scorecard, so a rescore spends no credits.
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

try:
    from .vertical_score import _hay, _pct, load  # package import
except ImportError:
    from vertical_score import _hay, _pct, load  # script run

HERE = Path(__file__).parent
QUERIES = HERE / "verticals.jsonl"
TAVILY_URL = "https://api.tavily.com/search"
NO_KEY = "no TAVILY_API_KEY"


def _topk(q: dict) -> int:
    return max(5, q.get("min_results", 3))


def _max_results(q: dict) -> int:
    return max(10, q.get("min_results", 3))


def coverage(q: dict, res: list[dict]) -> float:
    want = set(q["fields_any"])
    top = res[: _topk(q)]
    return sum(bool(want & set(r.get("fields") or {})) for r in top) / len(top) if top else 0.0


def on_topic(q: dict, res: list[dict]) -> float:
    must = q.get("must")
    top = res[:5]
    if not top or not must:
        return 0.0
    return sum(all(t in _hay(r) for t in must) for r in top) / len(top)


def _timed(fn) -> dict:
    t = time.perf_counter()
    try:
        r = fn()
        r.raise_for_status()
        resp, err = r.json(), None
    except Exception as e:  # recorded, scored as a miss
        resp, err = None, str(e)[:200]
    return {"elapsed": round(time.perf_counter() - t, 3), "error": err, "response": resp}


def call_sift(client: httpx.Client, base: str, q: dict) -> dict:
    headers = (
        {"Authorization": f"Bearer {os.environ['SIFT_API_KEY']}"}
        if os.environ.get("SIFT_API_KEY")
        else {}
    )
    body = {"query": q["query"], "max_results": _max_results(q)}
    return _timed(lambda: client.post(f"{base}/v1/search", json=body, headers=headers))


def call_tavily(client: httpx.Client, key: str, q: dict) -> dict:
    body = {"api_key": key, "query": q["query"], "max_results": _max_results(q)}
    return _timed(lambda: client.post(TAVILY_URL, json=body))


def _sift_results(row: dict) -> list[dict]:
    resp = row["sift"].get("response") or {}
    return [] if resp.get("stale") else resp.get("results") or []


def _tavily_results(row: dict) -> list[dict]:
    return (row["tavily"].get("response") or {}).get("results") or []


def run(queries: list[dict], base: str, key: str | None, gap: float, out: Path) -> list[dict]:
    rows = []
    with httpx.Client(timeout=60) as client, out.open("w") as f:
        for i, q in enumerate(queries):
            if i:
                time.sleep(gap)
            sift = call_sift(client, base, q)
            tav = (
                call_tavily(client, key, q)
                if key
                else {"elapsed": None, "error": NO_KEY, "response": None}
            )
            row = {**q, "sift": sift, "tavily": tav}
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            tc = f"{coverage(q, _tavily_results(row)):.2f}" if key else "n/a"
            print(
                f"{q['id']:12} sift_cov={coverage(q, _sift_results(row)):.2f} "
                f"tavily_cov={tc} sift={sift['elapsed']}s tavily={tav['elapsed']}s "
                f"{sift['error'] or ''}{tav['error'] if key and tav['error'] else ''}"
            )
    return rows


def _example(rows: list[dict], v: str) -> dict | None:
    """First query of the vertical whose Sift results carry an expected field."""
    rs = [r for r in rows if r["vertical"] == v]
    for r in rs:
        if coverage(r, _sift_results(r)) > 0:
            return r
    return rs[0] if rs else None


def scorecard(rows: list[dict], had_key: bool, run_date: str) -> str:
    by_v: dict[str, list[dict]] = {}
    for r in rows:
        by_v.setdefault(r["vertical"], []).append(r)
    tavily_note = (
        "Tavily was queried live with the same queries and `max_results`."
        if had_key
        else "**Tavily was not run live (no `TAVILY_API_KEY`)**; its cells read `n/a (no key)`. "
        "Its structured coverage is still 0 by design, since the API has no typed fields."
    )
    out = [
        f"# Sift vs Tavily — structured results ({run_date})",
        "",
        "**Structured coverage** = share of top-k results (k = max(5, min_results)) carrying "
        ">=1 of the vertical's expected typed `fields` (price, company, duration, address, …). "
        "Tavily's `/search` returns only title/url/content/score, so it has no typed fields "
        "and its coverage is 0 *by design*: that is what the API returns, not a handicap we "
        "imposed. `on-topic` (every `must` term present in title+content+fields of the top 5) "
        "is a fair relevance proxy both systems can win, not a full relevance judgement; "
        "places queries define no `must` terms, so their on-topic cell is `—`. Sift's vertical "
        "is auto-detected, never forced. " + tavily_note,
        "",
        "| vertical | queries | Sift coverage | Tavily coverage | Sift detected "
        "| Sift on-topic | Tavily on-topic |",
        "|---|---|---|---|---|---|---|",
    ]
    sift_lat: list[float] = []
    tav_lat: list[float] = []
    for v, rs in by_v.items():
        sift_cov = statistics.mean(coverage(r, _sift_results(r)) for r in rs)
        tav_cov = (
            f"{statistics.mean(coverage(r, _tavily_results(r)) for r in rs):.2f}"
            if had_key
            else "n/a (no key)"
        )
        detected = statistics.mean(
            float((r["sift"].get("response") or {}).get("vertical") == v) for r in rs
        )
        has_must = any(r.get("must") for r in rs)
        sift_ot = (
            f"{statistics.mean(on_topic(r, _sift_results(r)) for r in rs):.2f}" if has_must else "—"
        )
        if not had_key:
            tav_ot = "n/a"
        elif has_must:
            tav_ot = f"{statistics.mean(on_topic(r, _tavily_results(r)) for r in rs):.2f}"
        else:
            tav_ot = "—"
        out.append(
            f"| {v} | {len(rs)} | **{sift_cov:.2f}** | {tav_cov} | {detected:.2f} | "
            f"{sift_ot} | {tav_ot} |"
        )
        sift_lat += [
            r["sift"]["elapsed"]
            for r in rs
            if r["sift"].get("response") and not r["sift"]["response"].get("cache_hit")
        ]
        tav_lat += [r["tavily"]["elapsed"] for r in rs if r["tavily"].get("response")]

    sift_resps = [r["sift"].get("response") for r in rows]
    hits = sum(1 for s in sift_resps if s and s.get("cache_hit"))
    stale = sum(1 for s in sift_resps if s and s.get("stale"))
    s_err = sum(1 for r in rows if r["sift"].get("error"))
    t_err = sum(1 for r in rows if r["tavily"].get("error") not in (None, NO_KEY))
    out += [
        "",
        f"Sift: {len(rows)} queries, {s_err} errors, {stale} stale (scored as misses), "
        f"{hits} cache hits (excluded from latency)."
        + (f" Tavily: {t_err} errors." if had_key else ""),
        "",
        "## Latency",
        "",
        "Wall time per request from the benchmark client. Sift ran self-hosted on the "
        "benchmark machine; Tavily is a remote managed API, so its numbers include the "
        "network round trip.",
        "",
        "| system | samples | p50 s | p95 s |",
        "|---|---|---|---|",
        f"| Sift | {len(sift_lat)} | {_pct(sift_lat, 0.5):.1f} | {_pct(sift_lat, 0.95):.1f} |",
    ]
    if had_key:
        out.append(
            f"| Tavily | {len(tav_lat)} | {_pct(tav_lat, 0.5):.1f} | {_pct(tav_lat, 0.95):.1f} |"
        )
    else:
        out.append("| Tavily | 0 | n/a (no key) | n/a (no key) |")

    out += [
        "",
        "## Examples — Sift returns typed fields; Tavily returns prose",
        "",
        "For each vertical: the first query whose Sift results carry an expected field, "
        "Sift's first such result, and Tavily's top result for the same query.",
        "",
    ]
    for v in ("shopping", "jobs", "places"):
        ex = _example(rows, v)
        if not ex:
            continue
        want = set(ex["fields_any"])
        sres = _sift_results(ex)
        hit = next((r for r in sres if want & set(r.get("fields") or {})), None)
        out.append(f"**{v}** — query: `{ex['query']}`")
        if hit:
            out.append(
                f"- Sift: `{hit.get('title', '')[:90]}` — fields: `{json.dumps(hit['fields'])}`"
            )
        else:
            out.append("- Sift: no result carried an expected field")
        tres = _tavily_results(ex)
        if had_key and tres:
            t0 = tres[0]
            content = " ".join((t0.get("content") or "").split())[:140]
            keys = ", ".join(sorted(t0))
            out.append(f"- Tavily: `{t0.get('title', '')[:90]}` — {content}… (keys: {keys})")
        elif had_key:
            out.append(f"- Tavily: no results ({ex['tavily'].get('error') or 'empty'})")
        else:
            out.append("- Tavily: n/a (no key)")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated verticals")
    ap.add_argument("--gap", type=float, default=4.0, help="seconds between queries")
    ap.add_argument("--rescore", type=Path, help="score a saved structured.jsonl run")
    ap.add_argument("--out", type=Path, help="output dir (default eval/runs/<date>-structured)")
    args = ap.parse_args()
    if args.rescore:
        rows = load(args.rescore)
        out_dir = args.rescore.parent
        had_key = any(r["tavily"].get("error") != NO_KEY for r in rows)
    else:
        queries = [q for q in load(QUERIES) if q.get("fields_any")]
        if args.only:
            keep = set(args.only.split(","))
            queries = [q for q in queries if q["vertical"] in keep]
        out_dir = args.out or HERE / "runs" / f"{date.today().isoformat()}-structured"
        out_dir.mkdir(parents=True, exist_ok=True)
        base = os.environ.get("SIFT_URL", "http://localhost:8000").rstrip("/")
        key = os.environ.get("TAVILY_API_KEY") or None
        rows = run(queries, base, key, args.gap, out_dir / "structured.jsonl")
        had_key = bool(key)
    try:  # runs live in eval/runs/<date>-structured; keep that date on rescore
        run_date = date.fromisoformat(out_dir.name[:10]).isoformat()
    except ValueError:
        run_date = date.today().isoformat()
    card = scorecard(rows, had_key, run_date)
    (out_dir / "SCORECARD.md").write_text(card)
    print("\n" + card)


if __name__ == "__main__":
    main()
