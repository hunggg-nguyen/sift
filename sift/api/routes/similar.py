import time

from fastapi import APIRouter, Depends, HTTPException, Request

from sift.api.deps import EngineDep
from sift.api.ratelimit import enforce_rate_limit
from sift.api.schemas import (
    FindSimilarRequest,
    FindSimilarResponse,
    SimilarResult,
    SimilarSource,
)
from sift.pipeline.cache import QueryCache, similar_cache_key
from sift.pipeline.similar import SimilarOutcome, SourceUnavailable, find_similar_pages

router = APIRouter(dependencies=[Depends(enforce_rate_limit)])


def _build(out: SimilarOutcome, elapsed: float) -> FindSimilarResponse:
    results = []
    for hit in out.results:
        p, page = hit.passage, hit.passage.page
        exact = page.origin != "snippet"  # offsets only mean something for a real page
        results.append(
            SimilarResult(
                title=page.title,
                url=page.url,
                content=p.text,
                score=round(max(0.0, min(hit.score, 1.0)), 4),
                origin="index" if page.origin == "index" else "live",
                published=page.published,
                updated=page.updated,
                quote_start=p.start if exact else None,
                quote_end=p.end if exact else None,
                section=p.heading,
            )
        )
    n_index = sum(r.origin == "index" for r in results)
    return FindSimilarResponse(
        source=SimilarSource(
            url=out.source.url,
            title=out.source.title,
            passages_used=out.passages_used,
            from_index=out.source.from_index,
        ),
        results=results,
        index_hits=n_index,
        live_hits=len(results) - n_index,
        response_time=round(elapsed, 3),
        providers_used=out.providers_used,
        providers_skipped=out.providers_skipped,
        timings_ms=out.timings_ms,
    )


@router.post("/v1/find_similar", response_model=FindSimilarResponse)
async def find_similar(
    req: FindSimilarRequest, request: Request, engine: EngineDep
) -> FindSimilarResponse:
    t0 = time.perf_counter()
    if engine.embedder is None:
        raise HTTPException(503, "find_similar needs the embedding model")
    qcache: QueryCache = request.app.state.query_cache
    key = similar_cache_key(
        url=req.url,
        text=req.text,
        max_results=req.max_results,
        include_domains=req.include_domains,
        exclude_domains=req.exclude_domains,
        exclude_source_domain=req.exclude_source_domain,
        live=req.live,
        min_score=req.min_score,
    )
    cached = await qcache.get(key)
    if cached is not None:
        cached.update(response_time=round(time.perf_counter() - t0, 3), cache_hit=True)
        return FindSimilarResponse(**cached)
    try:
        out = await find_similar_pages(
            engine,
            url=req.url,
            text=req.text,
            max_results=req.max_results,
            include_domains=req.include_domains,
            exclude_domains=req.exclude_domains,
            exclude_source_domain=req.exclude_source_domain,
            live=req.live,
            min_score=req.min_score,
        )
    except SourceUnavailable as e:
        raise HTTPException(422, f"could not read source: {e}") from e
    resp = _build(out, time.perf_counter() - t0)
    if resp.results:  # an empty answer is usually a thin index or a transient failure
        await qcache.set(key, resp.model_dump(mode="json"), engine.settings.query_cache_ttl)
    return resp
