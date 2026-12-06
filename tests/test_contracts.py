"""Unit tests for RetrievalBench Pydantic v2 contracts and StrEnums."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from packages.contracts import (
    AutopsyEvidence,
    AutopsySummary,
    CategoryMetric,
    Chunk,
    CompareResponse,
    CorpusStats,
    DocFormat,
    DocStatus,
    Document,
    EngineId,
    EngineMetrics,
    EngineTuningConfig,
    FailureAutopsyRecord,
    FailureClass,
    GoldenQuery,
    GraphHop,
    HealthResponse,
    LeaderboardKpis,
    LeaderboardResponse,
    OptimizationHistory,
    OptimizationIteration,
    PassageSpan,
    QueryCategory,
    QueryRunRequest,
    QueryRunResponse,
    RankedHit,
    RetrievalTrace,
    RuntimeMode,
    ScoreBreakdown,
    TextSpanCitation,
)


def _sample_tuning_config() -> EngineTuningConfig:
    return EngineTuningConfig(
        naive_chunk_chars=360,
        naive_overlap_chars=40,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.2,
        contextual_header_weight=2.0,
        rerank_symbol_weight=0.35,
        rerank_version_weight=0.25,
        rerank_heading_weight=0.20,
        rerank_proximity_weight=0.20,
        abstention_threshold=0.48,
        rewrite_trigger_threshold=0.58,
        graph_hop_boost=0.12,
        graph_max_hops=2,
    )


def _sample_trace(engine_id: EngineId = EngineId.NAIVE_DENSE) -> RetrievalTrace:
    hit = RankedHit(
        rank=1,
        chunk_id=f"{engine_id.value}::doc-001::c01",
        doc_id="doc-001",
        doc_title="Checkout API v2 Migration",
        version="v2",
        status=DocStatus.ACTIVE,
        service="checkout-api",
        section_title="Error Handling",
        text="ERR_CACHE_POOL_904 triggers circuit breaker backoff.",
        source_passage_ids=["doc-001#p1"],
        scores=ScoreBreakdown(dense_score=0.82, final_score=0.82),
        citations=[
            TextSpanCitation(
                start_char=0,
                end_char=18,
                matched_text="ERR_CACHE_POOL_904",
                match_reason="exact_symbol",
            )
        ],
    )
    return RetrievalTrace(
        trace_id=f"tr-{engine_id.value}-1",
        query_id="q-001",
        query_text="What triggers ERR_CACHE_POOL_904?",
        engine_id=engine_id,
        hits=[hit],
        top_confidence=0.82,
        answer_summary="ERR_CACHE_POOL_904 triggers circuit breaker backoff.",
        faithfulness_score=1.0,
        supported_claims=1,
        total_claims=1,
        latency_ms=4.2,
    )


def _sample_engine_metrics(engine_id: EngineId) -> EngineMetrics:
    breakdown = {
        cat: CategoryMetric(
            category=cat,
            query_count=50,
            recall_at_5=0.8,
            mrr_at_10=0.75,
            ndcg_at_10=0.78,
            context_precision=0.7,
            faithfulness=0.85,
            abstention_accuracy=0.9 if cat == QueryCategory.UNANSWERABLE_ABSTENTION else 0.0,
        )
        for cat in QueryCategory
    }
    return EngineMetrics(
        engine_id=engine_id,
        display_name=engine_id.value.replace("_", " ").title(),
        recall_at_5=0.8,
        mrr_at_10=0.75,
        ndcg_at_10=0.78,
        context_precision=0.7,
        faithfulness=0.85,
        abstention_precision=0.9,
        abstention_recall=0.88,
        p95_latency_ms=14.5,
        avg_latency_ms=7.2,
        est_cost_per_1k_queries_usd=0.05,
        category_breakdown=breakdown,
    )


def test_enums_exact_values() -> None:
    assert [e.value for e in EngineId] == [
        "naive_dense",
        "hybrid_rrf",
        "contextual_retrieval",
        "rerank_corrective",
        "graph_hybrid",
    ]
    assert [c.value for c in QueryCategory] == [
        "exact_symbol_lookup",
        "table_numeric",
        "multi_hop_reasoning",
        "version_conflict",
        "paraphrase_conceptual",
        "unanswerable_abstention",
    ]
    assert [f.value for f in FailureClass] == [
        "chunk-boundary split",
        "lexical/acronym miss",
        "semantic drift",
        "stale-version conflict",
        "multi-hop gap",
        "rerank drop",
        "unsupported citation",
    ]
    assert [d.value for d in DocFormat] == [
        "rfc",
        "k8s_postmortem",
        "api_migration",
        "error_code_table",
        "security_runbook",
    ]
    assert [s.value for s in DocStatus] == ["active", "deprecated", "draft"]
    assert [m.value for m in RuntimeMode] == ["replay", "live"]


def test_corpus_and_chunk_models_round_trip() -> None:
    passage = PassageSpan(
        passage_id="doc-001#p1",
        doc_id="doc-001",
        section_title="Overview",
        start_char=0,
        end_char=42,
        text="Service checkout-api emits ERR_PAY_4092.",
        symbols=["ERR_PAY_4092"],
        is_table=False,
        has_code_block=False,
    )
    doc = Document(
        doc_id="doc-001",
        title="Checkout Spec v2",
        doc_format=DocFormat.RFC,
        service="checkout-api",
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date="2026-10-01",
        supersedes_doc_id="doc-000",
        tags=["checkout", "payments"],
        content=passage.text,
        passages=[passage],
    )
    chunk = Chunk(
        chunk_id="hybrid_rrf::doc-001::c01",
        doc_id="doc-001",
        engine_id=EngineId.HYBRID_RRF,
        section_title="Overview",
        version="v2",
        status=DocStatus.ACTIVE,
        service="checkout-api",
        start_char=0,
        end_char=42,
        text=passage.text,
        contextual_text=passage.text,
        source_passage_ids=["doc-001#p1"],
        token_count=7,
    )

    assert Document.model_validate_json(doc.model_dump_json()) == doc
    assert Chunk.model_validate_json(chunk.model_dump_json()) == chunk

    with pytest.raises(ValidationError):
        PassageSpan(
            passage_id="bad",
            doc_id="doc-001",
            section_title="Bad",
            start_char=10,
            end_char=10,
            text="invalid",
        )


def test_golden_query_abstention_invariant() -> None:
    answerable = GoldenQuery(
        query_id="q-001",
        category=QueryCategory.EXACT_SYMBOL_LOOKUP,
        text="What does ERR_PAY_4092 indicate?",
        ground_truth_passage_ids=["doc-001#p1"],
        required_facts=["ERR_PAY_4092"],
        expected_abstention=False,
        failure_trap="Sliding window splits error code token",
        difficulty="hard",
        target_version="v2",
        hop_chain=[],
    )
    assert GoldenQuery.model_validate_json(answerable.model_dump_json()) == answerable

    unanswerable = GoldenQuery(
        query_id="q-251",
        category=QueryCategory.UNANSWERABLE_ABSTENTION,
        text="What is the v3 quantum-ledger endpoint quota?",
        ground_truth_passage_ids=[],
        required_facts=[],
        expected_abstention=True,
        failure_trap="References v3 feature absent from corpus",
        difficulty="adversarial",
    )
    assert unanswerable.expected_abstention is True

    with pytest.raises(ValidationError):
        GoldenQuery(
            query_id="q-bad-1",
            category=QueryCategory.UNANSWERABLE_ABSTENTION,
            text="Bad unanswerable with ground truth",
            ground_truth_passage_ids=["doc-001#p1"],
            required_facts=[],
            expected_abstention=True,
            failure_trap="trap",
            difficulty="hard",
        )

    with pytest.raises(ValidationError):
        GoldenQuery(
            query_id="q-bad-2",
            category=QueryCategory.EXACT_SYMBOL_LOOKUP,
            text="Bad answerable without ground truth",
            ground_truth_passage_ids=[],
            required_facts=["ERR_PAY_4092"],
            expected_abstention=False,
            failure_trap="trap",
            difficulty="medium",
        )


def test_autopsy_summary_normalizes_all_7_classes_and_showcase() -> None:
    showcase_rec = FailureAutopsyRecord(
        autopsy_id="aut-q-001-naive_dense",
        query_id="q-001",
        query_text="What mitigates ERR_CACHE_POOL_904?",
        category=QueryCategory.MULTI_HOP_REASONING,
        engine_id=EngineId.NAIVE_DENSE,
        passed=False,
        failure_class=FailureClass.MULTI_HOP_GAP,
        root_cause_summary="Naive dense missed Hop-2 runbook.",
        evidence=[
            AutopsyEvidence(
                doc_id="doc-014",
                passage_id="doc-014#p2",
                chunk_id="naive_dense::doc-014::c01",
                excerpt="emits ERR_CACHE_POOL_904",
                detail="Hop-1 retrieved without Hop-2 mitigation passage",
            )
        ],
        recovered_by=[EngineId.GRAPH_HYBRID],
        all_engines_failed=False,
        naive_trace_summary="1/2 passages matched",
        winning_trace_summary="graph_hybrid traversed 2 hops",
    )

    summary = AutopsySummary(
        total_queries=300,
        total_evaluations=1500,
        failure_counts_by_class={FailureClass.MULTI_HOP_GAP: 12},
        failure_counts_by_engine={
            EngineId.NAIVE_DENSE: {FailureClass.MULTI_HOP_GAP: 12},
            EngineId.GRAPH_HYBRID: {},
        },
        recovered_count=1,
        all_engine_fail_count=0,
        default_showcase_query_id="q-001",
        showcase_records=[showcase_rec],
        records=[showcase_rec],
    )

    assert set(summary.failure_counts_by_class.keys()) == set(FailureClass)
    assert summary.failure_counts_by_class[FailureClass.MULTI_HOP_GAP] == 12
    assert summary.failure_counts_by_class[FailureClass.RERANK_DROP] == 0
    assert set(summary.failure_counts_by_engine[EngineId.GRAPH_HYBRID].keys()) == set(FailureClass)
    assert len(summary.showcase_records) == 1
    assert AutopsySummary.model_validate_json(summary.model_dump_json()) == summary

    with pytest.raises(ValidationError):
        AutopsySummary(
            total_queries=300,
            total_evaluations=1500,
            failure_counts_by_class={FailureClass.MULTI_HOP_GAP: -1},
            failure_counts_by_engine={},
            recovered_count=0,
            all_engine_fail_count=0,
            default_showcase_query_id="q-001",
            showcase_records=[],
            records=[],
        )


def test_optimization_and_api_models_round_trip() -> None:
    cfg = _sample_tuning_config()
    v0 = OptimizationIteration(
        version="v0",
        label="Uncalibrated Baseline",
        hypothesis="Small window baseline",
        config=cfg,
        mean_recall_at_5=0.52,
        mean_ndcg_at_10=0.49,
        mean_faithfulness=0.54,
        abstention_precision=0.55,
        p95_latency_ms=19.2,
        objective_score=-24.5,
        feasible=False,
        constraint_violations=["mean_faithfulness < 0.62", "abstention_precision < 0.80"],
        delta_vs_prev=0.0,
        key_finding="Infeasible baseline with high ungrounded citations",
    )
    history = OptimizationHistory(best_version="v0", iterations=[v0])
    assert OptimizationHistory.model_validate_json(history.model_dump_json()) == history

    engines = [_sample_engine_metrics(eid) for eid in EngineId]
    kpis = LeaderboardKpis(
        top_engine_id=EngineId.GRAPH_HYBRID,
        top_recall_at_5=0.8,
        faithfulness_lift_vs_naive_pp=14.2,
        multi_hop_gain_pp=38.0,
        abstention_precision=0.9,
        p95_retrieval_latency_ms=14.5,
    )
    leaderboard = LeaderboardResponse(
        generated_at="2026-12-05T22:00:00Z",
        corpus_version="1.0.0",
        optimization_version="v4",
        kpis=kpis,
        engines=engines,
    )
    assert LeaderboardResponse.model_validate_json(leaderboard.model_dump_json()) == leaderboard

    compare = CompareResponse(
        query_id="q-001",
        query_text="What triggers ERR_CACHE_POOL_904?",
        left_engine=EngineId.NAIVE_DENSE,
        right_engine=EngineId.GRAPH_HYBRID,
        left_trace=_sample_trace(EngineId.NAIVE_DENSE),
        right_trace=_sample_trace(EngineId.GRAPH_HYBRID),
        left_only_doc_ids=[],
        right_only_doc_ids=["doc-019"],
        shared_doc_ids=["doc-001"],
        recall_delta_summary="graph_hybrid added doc-019 via 2-hop traversal",
    )
    assert CompareResponse.model_validate_json(compare.model_dump_json()) == compare

    stats = CorpusStats(
        total_documents=120,
        total_passages=600,
        total_queries=300,
        documents_by_format={fmt: 24 for fmt in DocFormat},
        documents_by_status={DocStatus.ACTIVE: 96, DocStatus.DEPRECATED: 24, DocStatus.DRAFT: 0},
        queries_by_category={cat: 50 for cat in QueryCategory},
        avg_doc_chars=1850.5,
        graph_nodes=320,
        graph_edges=640,
        seed=20261205,
    )
    assert CorpusStats.model_validate_json(stats.model_dump_json()) == stats

    run_resp = QueryRunResponse(
        query="What triggers ERR_CACHE_POOL_904?",
        mode=RuntimeMode.REPLAY,
        traces={EngineId.NAIVE_DENSE: _sample_trace(EngineId.NAIVE_DENSE)},
        preset_match_query_id="q-001",
    )
    assert QueryRunResponse.model_validate_json(run_resp.model_dump_json()) == run_resp

    health = HealthResponse(
        status="ok",
        mode=RuntimeMode.REPLAY,
        gemini_configured=False,
        engines_loaded=list(EngineId),
        corpus_docs=120,
        golden_queries=300,
    )
    assert HealthResponse.model_validate_json(health.model_dump_json()) == health


def test_query_run_request_validation() -> None:
    req = QueryRunRequest(query="ERR_PAY_4092 mitigation")
    assert req.engines is None
    assert req.top_k == 5
    assert req.use_live_gemini is False

    with pytest.raises(ValidationError):
        QueryRunRequest(query="x")

    with pytest.raises(ValidationError):
        QueryRunRequest(query="x" * 501)

    with pytest.raises(ValidationError):
        QueryRunRequest(query="valid query", top_k=0)

    with pytest.raises(ValidationError):
        QueryRunRequest(query="valid query", top_k=11)


def test_extra_forbid_enforced_across_models() -> None:
    with pytest.raises(ValidationError):
        QueryRunRequest(query="valid query", unexpected_field=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ScoreBreakdown(final_score=0.5, extra_score=1.0)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        GraphHop(
            source_entity="svc:checkout",
            relation="EMITS_ERROR",
            target_entity="err:ERR_1",
            doc_id="doc-001",
            unknown=True,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        LeaderboardKpis(
            top_engine_id=EngineId.GRAPH_HYBRID,
            top_recall_at_5=0.9,
            faithfulness_lift_vs_naive_pp=15.0,
            multi_hop_gain_pp=40.0,
            abstention_precision=0.92,
            p95_retrieval_latency_ms=18.0,
            bogus="nope",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        EngineTuningConfig(
            **_sample_tuning_config().model_dump(),
            extra_param=42,  # type: ignore[call-arg]
        )
