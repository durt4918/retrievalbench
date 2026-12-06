"""FastAPI API, health, and Prometheus metrics routes for RetrievalBench."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response

from packages.contracts.schemas import (
    AutopsySummary,
    CompareResponse,
    CorpusStats,
    EngineId,
    FailureClass,
    GoldenQuery,
    HealthResponse,
    LeaderboardResponse,
    OptimizationHistory,
    PassageSpan,
    QueryRunRequest,
    QueryRunResponse,
    RetrievalTrace,
    RuntimeMode,
)
from packages.evals.metrics import evaluate_single_query
from services.api.gemini_client import GeminiClientError, synthesize_traces
from services.api.state import AppState, PresetQuery

router = APIRouter()


def _get_state(request: Request) -> AppState:
    state: AppState | None = getattr(request.app.state, "rb_state", None)
    if state is None:
        raise HTTPException(status_code=503, detail="Service state not initialized")
    return state


def _apply_golden_faithfulness(
    trace: RetrievalTrace,
    golden: GoldenQuery,
    passages_by_id: dict[str, PassageSpan],
) -> RetrievalTrace:
    """Evaluate trace faithfulness against golden required_facts (matching packages/evals)."""
    eval_res = evaluate_single_query(golden, trace, passages_by_id=passages_by_id)
    if golden.expected_abstention:
        if trace.abstained:
            supported, total = 0, 0
        else:
            supported, total = 0, max(1, trace.total_claims)
    elif trace.abstained:
        supported, total = 0, max(1, len(golden.required_facts))
    elif golden.required_facts:
        concat_top5 = "\n".join(hit.text for hit in trace.hits[:5])
        supported = sum(1 for fact in golden.required_facts if fact in concat_top5)
        total = len(golden.required_facts)
    else:
        total = 1
        supported = 1 if eval_res.matched_gt_in_top5 else 0

    return trace.model_copy(
        update={
            "query_id": golden.query_id,
            "faithfulness_score": round(eval_res.faithfulness, 4),
            "supported_claims": supported,
            "total_claims": total,
        }
    )


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Service health and readiness metadata."""
    state = _get_state(request)
    settings = state.effective_settings()
    return HealthResponse(
        status="ok",
        mode=settings.mode,
        gemini_configured=settings.gemini_configured,
        engines_loaded=list(state.engines.keys()),
        corpus_docs=len(state.documents),
        golden_queries=len(state.queries),
    )


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    """Expose Prometheus exposition metrics for all 5 engines and runtime counters."""
    state = _get_state(request)
    lines: list[str] = [
        "# HELP retrievalbench_engine_recall_at_5 Recall@5 per retrieval engine",
        "# TYPE retrievalbench_engine_recall_at_5 gauge",
    ]
    for em in state.leaderboard.engines:
        lines.append(
            f'retrievalbench_engine_recall_at_5{{engine="{em.engine_id.value}"}} '
            f"{em.recall_at_5}"
        )

    lines.extend(
        [
            "# HELP retrievalbench_engine_faithfulness Faithfulness per retrieval engine",
            "# TYPE retrievalbench_engine_faithfulness gauge",
        ]
    )
    for em in state.leaderboard.engines:
        lines.append(
            f'retrievalbench_engine_faithfulness{{engine="{em.engine_id.value}"}} '
            f"{em.faithfulness}"
        )

    lines.extend(
        [
            "# HELP retrievalbench_engine_p95_latency_ms p95 retrieval latency in ms per engine",
            "# TYPE retrievalbench_engine_p95_latency_ms gauge",
        ]
    )
    for em in state.leaderboard.engines:
        lines.append(
            f'retrievalbench_engine_p95_latency_ms{{engine="{em.engine_id.value}"}} '
            f"{em.p95_latency_ms}"
        )

    lines.extend(
        [
            "# HELP retrievalbench_live_queries_total Total interactive /api/query/run requests",
            "# TYPE retrievalbench_live_queries_total counter",
            f"retrievalbench_live_queries_total {state.live_queries_total}",
            "# HELP retrievalbench_corpus_documents_total Total documents indexed in corpus",
            "# TYPE retrievalbench_corpus_documents_total gauge",
            f"retrievalbench_corpus_documents_total {len(state.documents)}",
            "# HELP retrievalbench_engines_warmed_total Live retrieval engines warmed in memory",
            "# TYPE retrievalbench_engines_warmed_total gauge",
            f"retrievalbench_engines_warmed_total {len(state.warmed_engine_ids())}",
        ]
    )

    body = "\n".join(lines) + "\n"
    return Response(content=body, media_type="text/plain; version=0.0.4")


@router.get("/api/leaderboard", response_model=LeaderboardResponse)
async def get_leaderboard(request: Request) -> LeaderboardResponse:
    """Return precomputed 5-engine arena metrics and headline KPIs."""
    return _get_state(request).leaderboard


@router.get("/api/corpus/stats", response_model=CorpusStats)
async def get_corpus_stats(request: Request) -> CorpusStats:
    """Return deterministic corpus and knowledge-graph statistics."""
    return _get_state(request).corpus_stats


@router.get("/api/optimization/history", response_model=OptimizationHistory)
async def get_optimization_history(request: Request) -> OptimizationHistory:
    """Return v0 -> v4 retrieval optimization trajectory."""
    return _get_state(request).optimization_history


@router.get("/api/autopsy", response_model=AutopsySummary)
async def get_autopsy(
    request: Request,
    filter: Annotated[
        Literal["all", "recovered", "all_failed"],
        Query(),
    ] = "all",
    engine: EngineId | None = None,
    failure_class: FailureClass | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> AutopsySummary:
    """Return 7-class failure autopsy summary with optional record filters."""
    autopsy = _get_state(request).autopsy
    filtered = autopsy.records

    if filter == "recovered":
        filtered = [
            rec for rec in filtered if not rec.all_engines_failed and len(rec.recovered_by) > 0
        ]
    elif filter == "all_failed":
        filtered = [rec for rec in filtered if rec.all_engines_failed]

    if engine is not None:
        filtered = [rec for rec in filtered if rec.engine_id == engine]

    if failure_class is not None:
        filtered = [rec for rec in filtered if rec.failure_class == failure_class]

    return AutopsySummary(
        total_queries=autopsy.total_queries,
        total_evaluations=autopsy.total_evaluations,
        failure_counts_by_class=autopsy.failure_counts_by_class,
        failure_counts_by_engine=autopsy.failure_counts_by_engine,
        recovered_count=autopsy.recovered_count,
        all_engine_fail_count=autopsy.all_engine_fail_count,
        default_showcase_query_id=autopsy.default_showcase_query_id,
        showcase_records=autopsy.showcase_records,
        records=filtered[:limit],
    )


@router.get("/api/presets", response_model=list[PresetQuery])
async def get_presets(request: Request) -> list[PresetQuery]:
    """Return curated hard preset queries across all 6 categories."""
    return _get_state(request).presets


@router.get("/api/compare", response_model=CompareResponse)
async def compare_engines(
    request: Request,
    query_id: str | None = None,
    q: str | None = None,
    left: EngineId = EngineId.NAIVE_DENSE,
    right: EngineId = EngineId.RERANK_CORRECTIVE,
) -> CompareResponse:
    """Compare two engines side-by-side in Replay Mode using cached or live local traces."""
    state = _get_state(request)
    clean_qid = query_id.strip() if query_id and query_id.strip() else None
    clean_q = q.strip() if q and q.strip() else None

    if clean_qid is None and clean_q is None:
        raise HTTPException(
            status_code=422,
            detail="Either 'query_id' or 'q' query parameter must be provided.",
        )

    resolved_qid: str | None = clean_qid
    if clean_qid is not None:
        golden = state.queries_by_id.get(clean_qid)
        cached_map = await state.get_cached_traces_async(clean_qid)
        if golden is None and not cached_map:
            raise HTTPException(status_code=404, detail=f"Unknown query_id: {clean_qid}")
        query_text = (
            golden.text
            if golden is not None
            else next(iter(cached_map.values())).query_text
        )

        async def _get_trace(eid: EngineId) -> RetrievalTrace:
            cached = cached_map.get(eid)
            if cached is not None:
                return cached
            engine = await state.get_engine(eid)
            tr = await engine.retrieve(
                query=query_text,
                top_k=5,
                mode=RuntimeMode.REPLAY,
            )
            return tr.model_copy(update={"query_id": clean_qid})

        left_trace, right_trace = await asyncio.gather(_get_trace(left), _get_trace(right))
        if golden is not None:
            left_trace = _apply_golden_faithfulness(left_trace, golden, state.passages_by_id)
            right_trace = _apply_golden_faithfulness(right_trace, golden, state.passages_by_id)
    else:
        assert clean_q is not None
        query_text = clean_q
        matched = state.queries_by_text_lower.get(query_text.lower())
        cached_for_match: dict[EngineId, RetrievalTrace] = {}
        if matched is not None:
            resolved_qid = matched.query_id
            if not (state.is_engine_warmed(left) and state.is_engine_warmed(right)):
                cached_for_match = await state.get_cached_traces_async(matched.query_id)

        async def _get_free_text_trace(eid: EngineId) -> RetrievalTrace:
            if not state.is_engine_warmed(eid) and eid in cached_for_match:
                return cached_for_match[eid]
            engine = await state.get_engine(eid)
            return await engine.retrieve(query=query_text, top_k=5, mode=RuntimeMode.REPLAY)

        left_trace, right_trace = await asyncio.gather(
            _get_free_text_trace(left),
            _get_free_text_trace(right),
        )
        if matched is not None:
            left_trace = _apply_golden_faithfulness(left_trace, matched, state.passages_by_id)
            right_trace = _apply_golden_faithfulness(right_trace, matched, state.passages_by_id)

    left_docs = list(dict.fromkeys(hit.doc_id for hit in left_trace.hits))
    right_docs = list(dict.fromkeys(hit.doc_id for hit in right_trace.hits))
    left_set = set(left_docs)
    right_set = set(right_docs)

    shared_doc_ids = [doc_id for doc_id in left_docs if doc_id in right_set]
    left_only_doc_ids = [doc_id for doc_id in left_docs if doc_id not in right_set]
    right_only_doc_ids = [doc_id for doc_id in right_docs if doc_id not in left_set]

    if right_trace.abstained and not left_trace.abstained:
        recall_delta_summary = (
            f"{right.value} abstained (conf={right_trace.top_confidence:.2f}) while "
            f"{left.value} returned {len(left_docs)} doc(s) without abstaining."
        )
    elif left_trace.abstained and not right_trace.abstained:
        recall_delta_summary = (
            f"{left.value} abstained (conf={left_trace.top_confidence:.2f}) while "
            f"{right.value} returned {len(right_docs)} doc(s)."
        )
    else:
        recall_delta_summary = (
            f"{right.value} surfaced {len(right_only_doc_ids)} unique doc(s) vs "
            f"{left.value}'s {len(left_only_doc_ids)} ({len(shared_doc_ids)} shared); "
            f"fact coverage {left_trace.faithfulness_score:.2f} -> "
            f"{right_trace.faithfulness_score:.2f}."
        )

    return CompareResponse(
        query_id=resolved_qid,
        query_text=query_text,
        left_engine=left,
        right_engine=right,
        left_trace=left_trace,
        right_trace=right_trace,
        left_only_doc_ids=left_only_doc_ids,
        right_only_doc_ids=right_only_doc_ids,
        shared_doc_ids=shared_doc_ids,
        recall_delta_summary=recall_delta_summary,
    )


@router.post("/api/query/run", response_model=QueryRunResponse)
async def run_query(request: Request, req: QueryRunRequest) -> QueryRunResponse:
    """Execute interactive retrieval across selected engines (Replay or Live Gemini mode)."""
    state = _get_state(request)
    settings = state.effective_settings()

    if req.engines is not None:
        if len(req.engines) == 0:
            raise HTTPException(
                status_code=422,
                detail="engines list must contain at least one EngineId when provided",
            )
        target_engines = list(dict.fromkeys(req.engines))
    else:
        target_engines = list(EngineId)

    wants_live = (settings.mode == RuntimeMode.LIVE) or req.use_live_gemini
    effective_mode = RuntimeMode.LIVE if wants_live else RuntimeMode.REPLAY

    if wants_live and not settings.gemini_configured:
        raise HTTPException(
            status_code=503,
            detail="Live Gemini Mode requires GEMINI_API_KEY environment variable",
        )

    state.live_queries_total += 1
    query_text = req.query.strip()
    if len(query_text) < 2:
        state.live_queries_total -= 1
        raise HTTPException(
            status_code=422,
            detail="Query must contain at least 2 non-whitespace characters",
        )
    matched_golden = state.queries_by_text_lower.get(query_text.lower())
    preset_match_query_id = matched_golden.query_id if matched_golden is not None else None

    async def _run_single_engine(eid: EngineId) -> RetrievalTrace:
        engine = await state.get_engine(eid)
        return await engine.retrieve(
            query=query_text,
            top_k=req.top_k,
            mode=effective_mode,
        )

    raw_traces = list(
        await asyncio.gather(*(_run_single_engine(eid) for eid in target_engines))
    )

    if wants_live:
        assert settings.gemini_api_key is not None
        try:
            raw_traces = await synthesize_traces(
                query=query_text,
                traces=raw_traces,
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
        except GeminiClientError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    if matched_golden is not None:
        raw_traces = [
            _apply_golden_faithfulness(tr, matched_golden, state.passages_by_id)
            for tr in raw_traces
        ]

    traces_by_engine: dict[EngineId, RetrievalTrace] = {
        trace.engine_id: trace for trace in raw_traces
    }
    return QueryRunResponse(
        query=query_text,
        mode=effective_mode,
        traces=traces_by_engine,
        preset_match_query_id=preset_match_query_id,
    )


# ---------------------------------------------------------------------------
# Public-data results (evals/artifacts/real/*.json, produced by packages/realbench)
# ---------------------------------------------------------------------------
_REAL_DATASETS = ("scifact", "nfcorpus", "fiqa", "hotpotqa")


def _load_real_summary(artifacts_dir) -> dict:
    """Strip per-query detail so the dashboard payload stays small."""
    import json

    real_dir = artifacts_dir / "real"
    datasets = []
    for name in _REAL_DATASETS:
        path = real_dir / f"{name}.json"
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        datasets.append(
            {
                "dataset": raw["dataset"],
                "num_docs": raw["num_docs"],
                "num_queries": raw["num_queries"],
                "published_reference_ndcg10": raw["published_reference_ndcg10"],
                "systems": [
                    {
                        "system": s["system"],
                        "kind": s["kind"],
                        "metrics": s["metrics"],
                        "mean_query_ms": s["mean_query_ms"],
                        "abstained_queries": s.get("abstained_queries"),
                    }
                    for s in raw["systems"]
                ],
                "environment": {
                    k: raw["environment"][k] for k in ("generated_at", "machine", "models")
                },
            }
        )
    qa = None
    qa_path = real_dir / "hotpotqa_qa.json"
    if qa_path.is_file():
        raw_qa = json.loads(qa_path.read_text(encoding="utf-8"))
        qa = {
            "questions": raw_qa["questions"],
            "top_k_passages": raw_qa["top_k_passages"],
            "reader_model": raw_qa["reader_model"],
            "systems": {
                name: {k: v for k, v in r.items() if k != "rows"}
                for name, r in raw_qa["systems"].items()
            },
        }
    return {"datasets": datasets, "qa": qa}


@router.get("/api/real/summary")
async def get_real_summary(request: Request) -> dict:
    cached = getattr(request.app.state, "rb_real_summary", None)
    if cached is None:
        settings = getattr(request.app.state, "rb_settings", None)
        artifacts_dir = settings.artifacts_dir if settings else None
        if artifacts_dir is None:
            from services.api.config import load_settings

            artifacts_dir = load_settings().artifacts_dir
        cached = _load_real_summary(artifacts_dir)
        request.app.state.rb_real_summary = cached
    return cached
