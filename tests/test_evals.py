"""Comprehensive unit, taxonomy, optimizer, and artifact tests for Milestone M4."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from packages.contracts.schemas import (
    AutopsySummary,
    CategoryMetric,
    Chunk,
    CorpusStats,
    DocFormat,
    DocStatus,
    Document,
    EngineId,
    EngineMetrics,
    FailureClass,
    GoldenQuery,
    LeaderboardResponse,
    OptimizationHistory,
    PassageSpan,
    QueryCategory,
    RankedHit,
    RetrievalTrace,
    ScoreBreakdown,
)
from packages.corpus import CORPUS_SEED
from packages.engines import default_tuning_config
from packages.evals import (
    classify_failure,
    compute_leaderboard_kpis,
    evaluate_single_query,
    hit_matches_passage,
)
from packages.evals.artifacts import DEFAULT_ARTIFACTS_DIR, validate_persisted_artifacts


def _make_hit(
    rank: int,
    doc_id: str,
    text: str,
    source_passage_ids: list[str],
    *,
    chunk_id: str | None = None,
    version: str = "v2",
    status: DocStatus = DocStatus.ACTIVE,
    service: str = "checkout-api",
    final_score: float = 0.5,
) -> RankedHit:
    return RankedHit(
        rank=rank,
        chunk_id=chunk_id or f"eng::{doc_id}::c{rank:02d}",
        doc_id=doc_id,
        doc_title=f"{service} spec",
        version=version,
        status=status,
        service=service,
        section_title="Section",
        text=text,
        source_passage_ids=source_passage_ids,
        scores=ScoreBreakdown(final_score=final_score),
        citations=[],
    )


def _make_trace(
    engine_id: EngineId,
    query_text: str,
    hits: list[RankedHit],
    *,
    query_id: str = "q-test",
    abstained: bool = False,
    abstention_reason: str | None = None,
    top_confidence: float = 0.75,
    supported_claims: int = 1,
    total_claims: int = 1,
) -> RetrievalTrace:
    return RetrievalTrace(
        trace_id=f"tr-{engine_id.value}-test",
        query_id=query_id,
        query_text=query_text,
        engine_id=engine_id,
        hits=hits,
        abstained=abstained,
        abstention_reason=abstention_reason,
        top_confidence=top_confidence,
        answer_summary=abstention_reason or (hits[0].text[:120] if hits else "empty"),
        faithfulness_score=1.0 if abstained else 0.8,
        supported_claims=0 if abstained else supported_claims,
        total_claims=0 if abstained else total_claims,
        latency_ms=3.5,
    )


def _make_doc_and_passages() -> tuple[dict[str, Document], dict[str, PassageSpan]]:
    p1 = PassageSpan(
        passage_id="doc-001#p1",
        doc_id="doc-001",
        section_title="Errors",
        start_char=0,
        end_char=95,
        text=(
            "Service checkout-api emits ERR_PAY_4092 during lease timeout and "
            "requires acquire_lease_or_throw."
        ),
        symbols=["ERR_PAY_4092", "acquire_lease_or_throw"],
    )
    doc1 = Document(
        doc_id="doc-001",
        title="Checkout API v2 Spec",
        doc_format=DocFormat.API_MIGRATION,
        service="checkout-api",
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date="2026-10-01",
        supersedes_doc_id="doc-000",
        content=p1.text,
        passages=[p1],
    )
    p0 = PassageSpan(
        passage_id="doc-000#p1",
        doc_id="doc-000",
        section_title="Errors",
        start_char=0,
        end_char=64,
        text="Legacy v1 checkout-api auth uses X-Legacy-Secret-V1 on /v1/pay.",
        symbols=["X-Legacy-Secret-V1"],
    )
    doc0 = Document(
        doc_id="doc-000",
        title="Checkout API v1 Spec",
        doc_format=DocFormat.API_MIGRATION,
        service="checkout-api",
        version="v1",
        status=DocStatus.DEPRECATED,
        effective_date="2025-01-01",
        content=p0.text,
        passages=[p0],
    )
    p2 = PassageSpan(
        passage_id="doc-002#p1",
        doc_id="doc-002",
        section_title="Mitigation",
        start_char=0,
        end_char=74,
        text="Mitigate ERR_PAY_4092 by setting pool.lease_cap=64 via rbctl apply --cap.",
        symbols=["ERR_PAY_4092", "pool.lease_cap"],
    )
    doc2 = Document(
        doc_id="doc-002",
        title="Pool Runbook",
        doc_format=DocFormat.SECURITY_RUNBOOK,
        service="redis-cluster",
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date="2026-10-01",
        content=p2.text,
        passages=[p2],
    )
    docs_map = {"doc-000": doc0, "doc-001": doc1, "doc-002": doc2}
    pass_map = {"doc-000#p1": p0, "doc-001#p1": p1, "doc-002#p1": p2}
    return docs_map, pass_map


def test_metrics_edge_cases_and_split_chunk_protection() -> None:
    _, pass_map = _make_doc_and_passages()
    query = GoldenQuery(
        query_id="q-edge-1",
        category=QueryCategory.EXACT_SYMBOL_LOOKUP,
        text="What error symbol and function does checkout-api emit?",
        ground_truth_passage_ids=["doc-001#p1"],
        required_facts=["ERR_PAY_4092", "acquire_lease_or_throw"],
        expected_abstention=False,
        failure_trap="split chunk",
        difficulty="hard",
        target_version="v2",
    )

    # Split chunk covers doc-001#p1 span ID, yet drops both required_facts -> no credit
    split_hit = _make_hit(
        1,
        "doc-001",
        "Service checkout-api emits ERR_PAY_40 during lease timeout.",
        ["doc-001#p1"],
    )
    assert hit_matches_passage(split_hit, "doc-001#p1", query, pass_map) is False

    # Intact hit at rank 7 -> recall@5 = 0.0, mrr@10 = 1/7, ndcg@10 > 0
    filler = [_make_hit(r, "doc-002", "unrelated", ["doc-002#p1"]) for r in range(1, 7)]
    rank7 = _make_hit(
        7,
        "doc-001",
        "Service checkout-api emits ERR_PAY_4092 and acquire_lease_or_throw.",
        ["doc-001#p1"],
    )
    tr_rank7 = _make_trace(EngineId.HYBRID_RRF, query.text, [*filler, rank7])
    res7 = evaluate_single_query(query, tr_rank7, pass_map)
    assert res7.recall_at_5 == 0.0
    assert res7.mrr_at_10 == pytest.approx(1.0 / 7.0)
    assert 0.0 < res7.ndcg_at_10 < 1.0
    assert res7.passed is False

    # Duplicate GT passage in top-10 must NOT push nDCG@10 above 1.0
    dup1 = _make_hit(1, "doc-001", "ERR_PAY_4092 intact", ["doc-001#p1"])
    dup2 = _make_hit(2, "doc-001", "acquire_lease_or_throw intact", ["doc-001#p1"])
    tr_dup = _make_trace(EngineId.HYBRID_RRF, query.text, [dup1, dup2])
    res_dup = evaluate_single_query(query, tr_dup, pass_map)
    assert res_dup.recall_at_5 == 1.0
    assert res_dup.ndcg_at_10 == pytest.approx(1.0)
    assert res_dup.passed is True

    # False abstention on answerable query -> 0.0 across metrics and passed=False
    tr_abs = _make_trace(
        EngineId.RERANK_CORRECTIVE,
        query.text,
        [],
        abstained=True,
        abstention_reason="false alarm",
    )
    res_abs = evaluate_single_query(query, tr_abs, pass_map)
    assert res_abs.recall_at_5 == 0.0
    assert res_abs.faithfulness == 0.0
    assert res_abs.passed is False

    # Unanswerable query: abstained=True -> passed=True & faithfulness=1.0
    q_unans = GoldenQuery(
        query_id="q-edge-u",
        category=QueryCategory.UNANSWERABLE_ABSTENTION,
        text="What is the v3 quantum timeout?",
        ground_truth_passage_ids=[],
        required_facts=[],
        expected_abstention=True,
        failure_trap="v3 absent",
        difficulty="adversarial",
    )
    res_u_pass = evaluate_single_query(
        q_unans,
        _make_trace(EngineId.RERANK_CORRECTIVE, q_unans.text, [], abstained=True),
        pass_map,
    )
    assert res_u_pass.passed is True
    assert res_u_pass.faithfulness == 1.0

    res_u_fail = evaluate_single_query(
        q_unans,
        _make_trace(EngineId.NAIVE_DENSE, q_unans.text, [dup1], abstained=False),
        pass_map,
    )
    assert res_u_fail.passed is False
    assert res_u_fail.faithfulness == 0.0


def test_compute_leaderboard_kpis_formulas() -> None:
    def make_em(
        eid: EngineId,
        r5: float,
        faith: float,
        ndcg: float,
        mh_r5: float,
        ap: float,
        p95: float,
    ) -> EngineMetrics:
        bd = {
            cat: CategoryMetric(
                category=cat,
                query_count=50,
                recall_at_5=mh_r5 if cat == QueryCategory.MULTI_HOP_REASONING else r5,
                mrr_at_10=r5,
                ndcg_at_10=ndcg,
                context_precision=0.5,
                faithfulness=faith,
                abstention_accuracy=0.9 if cat == QueryCategory.UNANSWERABLE_ABSTENTION else 0.0,
            )
            for cat in QueryCategory
        }
        return EngineMetrics(
            engine_id=eid,
            display_name=eid.value,
            recall_at_5=r5,
            mrr_at_10=r5,
            ndcg_at_10=ndcg,
            context_precision=0.5,
            faithfulness=faith,
            abstention_precision=ap,
            abstention_recall=ap,
            p95_latency_ms=p95,
            avg_latency_ms=p95 / 2.0,
            est_cost_per_1k_queries_usd=0.02,
            category_breakdown=bd,
        )

    engines = [
        make_em(EngineId.NAIVE_DENSE, 0.40, 0.30, 0.39, 0.50, 0.0, 4.0),
        make_em(EngineId.HYBRID_RRF, 0.45, 0.38, 0.43, 0.50, 0.0, 5.0),
        make_em(EngineId.CONTEXTUAL_RETRIEVAL, 0.78, 0.62, 0.77, 0.50, 0.0, 6.0),
        make_em(EngineId.RERANK_CORRECTIVE, 0.78, 0.79, 0.78, 0.50, 0.98, 12.0),
        make_em(EngineId.GRAPH_HYBRID, 0.86, 0.72, 0.82, 0.96, 0.0, 10.0),
    ]
    kpis = compute_leaderboard_kpis(engines)
    assert kpis.top_engine_id == EngineId.GRAPH_HYBRID
    assert kpis.top_recall_at_5 == 0.86
    assert kpis.faithfulness_lift_vs_naive_pp == pytest.approx(49.0)
    assert kpis.multi_hop_gain_pp == pytest.approx(46.0)
    assert kpis.abstention_precision == 0.98
    assert kpis.p95_retrieval_latency_ms == 10.0


def test_autopsy_all_7_failure_classes_and_false_abstention_precedence() -> None:
    docs_map, pass_map = _make_doc_and_passages()

    # 1. UNSUPPORTED_CITATION (unanswerable without abstention)
    q_u = GoldenQuery(
        query_id="q-u",
        category=QueryCategory.UNANSWERABLE_ABSTENTION,
        text="What is the v3 GraphQL quota for checkout-api?",
        ground_truth_passage_ids=[],
        required_facts=[],
        expected_abstention=True,
        failure_trap="v3 absent",
        difficulty="adversarial",
    )
    h_dist = _make_hit(1, "doc-001", "checkout-api v2 spec", ["doc-001#p1"])
    t_u = _make_trace(EngineId.NAIVE_DENSE, q_u.text, [h_dist], abstained=False)
    ev_u = evaluate_single_query(q_u, t_u, pass_map)
    fc, _, evid = classify_failure(
        query=q_u,
        engine_id=EngineId.NAIVE_DENSE,
        trace=t_u,
        eval_result=ev_u,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
    )
    assert fc == FailureClass.UNSUPPORTED_CITATION
    assert len(evid) >= 1

    # 2. False abstention -> RERANK_DROP when Stage-1 had GT passage
    q_sym = GoldenQuery(
        query_id="q-sym",
        category=QueryCategory.EXACT_SYMBOL_LOOKUP,
        text="What does ERR_PAY_4092 require in checkout-api?",
        ground_truth_passage_ids=["doc-001#p1"],
        required_facts=["ERR_PAY_4092"],
        expected_abstention=False,
        failure_trap="trap",
        difficulty="hard",
        target_version="v2",
    )
    t_fa = _make_trace(
        EngineId.RERANK_CORRECTIVE,
        q_sym.text,
        [],
        abstained=True,
        abstention_reason="conf 0.40 < 0.52",
        top_confidence=0.40,
    )
    ev_fa = evaluate_single_query(q_sym, t_fa, pass_map)
    fc_fa_drop, _, _ = classify_failure(
        query=q_sym,
        engine_id=EngineId.RERANK_CORRECTIVE,
        trace=t_fa,
        eval_result=ev_fa,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        stage1_passage_ids=["doc-001#p1"],
    )
    assert fc_fa_drop == FailureClass.RERANK_DROP

    # 2b. False abstention -> LEXICAL_ACRONYM_MISS when Stage-1 lacked symbol
    fc_fa_lex, _, _ = classify_failure(
        query=q_sym,
        engine_id=EngineId.RERANK_CORRECTIVE,
        trace=t_fa,
        eval_result=ev_fa,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        stage1_passage_ids=["doc-002#p1"],
        stage1_texts=["unrelated runbook text"],
    )
    assert fc_fa_lex == FailureClass.LEXICAL_ACRONYM_MISS

    # 2c. False abstention -> SEMANTIC_DRIFT when no exact symbol missing
    q_para = GoldenQuery(
        query_id="q-para",
        category=QueryCategory.PARAPHRASE_CONCEPTUAL,
        text="How do we avoid retry storms during storage brownout?",
        ground_truth_passage_ids=["doc-001#p1"],
        required_facts=["acquire_lease_or_throw"],
        expected_abstention=False,
        failure_trap="paraphrase",
        difficulty="hard",
        target_version="v2",
    )
    ev_para_fa = evaluate_single_query(q_para, t_fa, pass_map)
    fc_fa_sem, _, _ = classify_failure(
        query=q_para,
        engine_id=EngineId.RERANK_CORRECTIVE,
        trace=t_fa,
        eval_result=ev_para_fa,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        stage1_passage_ids=["doc-002#p1"],
        stage1_texts=["unrelated runbook"],
    )
    assert fc_fa_sem == FailureClass.SEMANTIC_DRIFT

    # 3. STALE_VERSION_CONFLICT
    q_ver = GoldenQuery(
        query_id="q-ver",
        category=QueryCategory.VERSION_CONFLICT,
        text="What is the active v2 checkout-api auth header?",
        ground_truth_passage_ids=["doc-001#p1"],
        required_facts=["ERR_PAY_4092"],
        expected_abstention=False,
        failure_trap="v1 ahead of v2",
        difficulty="hard",
        target_version="v2",
    )
    h_v1 = _make_hit(
        1,
        "doc-000",
        "Legacy v1 checkout-api uses X-Legacy-Secret-V1.",
        ["doc-000#p1"],
        version="v1",
        status=DocStatus.DEPRECATED,
        service="checkout-api",
    )
    t_ver = _make_trace(EngineId.NAIVE_DENSE, q_ver.text, [h_v1])
    ev_ver = evaluate_single_query(q_ver, t_ver, pass_map)
    fc_ver, _, _ = classify_failure(
        query=q_ver,
        engine_id=EngineId.NAIVE_DENSE,
        trace=t_ver,
        eval_result=ev_ver,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
    )
    assert fc_ver == FailureClass.STALE_VERSION_CONFLICT

    # 4. MULTI_HOP_GAP
    q_mh = GoldenQuery(
        query_id="q-mh",
        category=QueryCategory.MULTI_HOP_REASONING,
        text="How do we mitigate ERR_PAY_4092 in checkout-api?",
        ground_truth_passage_ids=["doc-001#p1", "doc-002#p1"],
        required_facts=["ERR_PAY_4092", "pool.lease_cap=64"],
        expected_abstention=False,
        failure_trap="2-hop gap",
        difficulty="adversarial",
        target_version="v2",
        hop_chain=["checkout-api", "ERR_PAY_4092", "redis-cluster"],
    )
    h_hop1 = _make_hit(1, "doc-001", "Service checkout-api emits ERR_PAY_4092.", ["doc-001#p1"])
    t_mh = _make_trace(EngineId.HYBRID_RRF, q_mh.text, [h_hop1])
    ev_mh = evaluate_single_query(q_mh, t_mh, pass_map)
    fc_mh, _, _ = classify_failure(
        query=q_mh,
        engine_id=EngineId.HYBRID_RRF,
        trace=t_mh,
        eval_result=ev_mh,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
    )
    assert fc_mh == FailureClass.MULTI_HOP_GAP

    # 5. CHUNK_BOUNDARY_SPLIT
    split_chunk = Chunk(
        chunk_id="naive_dense::doc-001::c01",
        doc_id="doc-001",
        engine_id=EngineId.NAIVE_DENSE,
        section_title="Errors",
        version="v2",
        status=DocStatus.ACTIVE,
        service="checkout-api",
        start_char=0,
        end_char=35,
        text="Service checkout-api emits ERR_PAY_",
        contextual_text="Service checkout-api emits ERR_PAY_",
        source_passage_ids=[],
        token_count=5,
    )
    h_split = _make_hit(
        1,
        "doc-001",
        split_chunk.text,
        [],
        chunk_id=split_chunk.chunk_id,
    )
    t_split = _make_trace(EngineId.NAIVE_DENSE, q_sym.text, [h_split])
    ev_split = evaluate_single_query(q_sym, t_split, pass_map)
    fc_split, _, _ = classify_failure(
        query=q_sym,
        engine_id=EngineId.NAIVE_DENSE,
        trace=t_split,
        eval_result=ev_split,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        chunks_by_id={split_chunk.chunk_id: split_chunk},
    )
    assert fc_split == FailureClass.CHUNK_BOUNDARY_SPLIT

    # 6. RERANK_DROP (non-abstaining: GT in Stage-1 / ranks 6..10, dropped from top-5)
    h_other = _make_hit(1, "doc-002", "other doc", ["doc-002#p1"], service="redis-cluster")
    t_drop = _make_trace(EngineId.CONTEXTUAL_RETRIEVAL, q_sym.text, [h_other])
    ev_drop = evaluate_single_query(q_sym, t_drop, pass_map)
    fc_drop, _, _ = classify_failure(
        query=q_sym,
        engine_id=EngineId.CONTEXTUAL_RETRIEVAL,
        trace=t_drop,
        eval_result=ev_drop,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        stage1_passage_ids=["doc-001#p1"],
    )
    assert fc_drop == FailureClass.RERANK_DROP

    # 7. LEXICAL_ACRONYM_MISS (non-abstaining: exact symbol missing from top-5)
    t_lex = _make_trace(EngineId.NAIVE_DENSE, q_sym.text, [h_other])
    ev_lex = evaluate_single_query(q_sym, t_lex, pass_map)
    fc_lex, _, _ = classify_failure(
        query=q_sym,
        engine_id=EngineId.NAIVE_DENSE,
        trace=t_lex,
        eval_result=ev_lex,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        stage1_passage_ids=["doc-002#p1"],
    )
    assert fc_lex == FailureClass.LEXICAL_ACRONYM_MISS

    # 8. SEMANTIC_DRIFT (conceptual mismatch with 0 GT overlap)
    t_sem = _make_trace(EngineId.HYBRID_RRF, q_para.text, [h_other])
    ev_sem = evaluate_single_query(q_para, t_sem, pass_map)
    fc_sem, _, _ = classify_failure(
        query=q_para,
        engine_id=EngineId.HYBRID_RRF,
        trace=t_sem,
        eval_result=ev_sem,
        documents_by_id=docs_map,
        passages_by_id=pass_map,
        stage1_passage_ids=["doc-002#p1"],
    )
    assert fc_sem == FailureClass.SEMANTIC_DRIFT


def test_persisted_artifacts_schemas_optimizer_and_engine_lift() -> None:
    validate_persisted_artifacts(DEFAULT_ARTIFACTS_DIR)

    leaderboard = LeaderboardResponse.model_validate_json(
        (DEFAULT_ARTIFACTS_DIR / "leaderboard.json").read_text(encoding="utf-8")
    )
    autopsy = AutopsySummary.model_validate_json(
        (DEFAULT_ARTIFACTS_DIR / "autopsy.json").read_text(encoding="utf-8")
    )
    history = OptimizationHistory.model_validate_json(
        (DEFAULT_ARTIFACTS_DIR / "optimization_history.json").read_text(encoding="utf-8")
    )
    corpus_stats = CorpusStats.model_validate_json(
        (DEFAULT_ARTIFACTS_DIR / "corpus_stats.json").read_text(encoding="utf-8")
    )
    traces_raw = json.loads(
        (DEFAULT_ARTIFACTS_DIR / "per_query_traces.json").read_text(encoding="utf-8")
    )
    TypeAdapter(dict[str, dict[EngineId, object]]).validate_python(traces_raw)

    # Corpus stats checks
    assert corpus_stats.total_documents == 120
    assert corpus_stats.total_queries == 300
    assert corpus_stats.seed == CORPUS_SEED
    assert corpus_stats.graph_nodes > 120
    assert corpus_stats.graph_edges > 500
    assert len(traces_raw) == 300

    # Optimizer v0 -> v4 progression checks
    assert [it.version for it in history.iterations] == ["v0", "v1", "v2", "v3", "v4"]
    v0 = history.iterations[0]
    v4 = history.iterations[-1]
    assert v0.feasible is False
    assert v0.objective_score < 0.0
    assert len(v0.constraint_violations) >= 1
    assert v4.feasible is True
    assert v4.objective_score > 0.0
    assert v4.config == default_tuning_config()
    assert history.best_version == "v4"
    assert leaderboard.optimization_version == history.best_version

    # Autopsy invariants & showcase selection
    assert autopsy.total_queries == 300
    assert autopsy.total_evaluations == 1500
    assert set(autopsy.failure_counts_by_class.keys()) == set(FailureClass)
    for eid in EngineId:
        assert set(autopsy.failure_counts_by_engine[eid].keys()) == set(FailureClass)
    assert len(autopsy.showcase_records) == 5
    showcase_by_engine = {r.engine_id: r for r in autopsy.showcase_records}
    assert showcase_by_engine[EngineId.NAIVE_DENSE].passed is False
    assert (
        showcase_by_engine[EngineId.RERANK_CORRECTIVE].passed is True
        or showcase_by_engine[EngineId.GRAPH_HYBRID].passed is True
    )
    for rec in autopsy.records:
        if not rec.passed:
            assert rec.failure_class is not None
            assert len(rec.evidence) >= 1

    # Engine specialization lift checks on real 300-query leaderboard
    by_id = {m.engine_id: m for m in leaderboard.engines}
    naive = by_id[EngineId.NAIVE_DENSE]
    hybrid = by_id[EngineId.HYBRID_RRF]
    contextual = by_id[EngineId.CONTEXTUAL_RETRIEVAL]
    rerank = by_id[EngineId.RERANK_CORRECTIVE]
    graph = by_id[EngineId.GRAPH_HYBRID]

    assert (
        hybrid.category_breakdown[QueryCategory.EXACT_SYMBOL_LOOKUP].recall_at_5
        > naive.category_breakdown[QueryCategory.EXACT_SYMBOL_LOOKUP].recall_at_5
    )
    assert (
        hybrid.category_breakdown[QueryCategory.TABLE_NUMERIC].recall_at_5
        > naive.category_breakdown[QueryCategory.TABLE_NUMERIC].recall_at_5
    )
    assert (
        contextual.category_breakdown[QueryCategory.TABLE_NUMERIC].recall_at_5
        > hybrid.category_breakdown[QueryCategory.TABLE_NUMERIC].recall_at_5
    )
    assert (
        contextual.category_breakdown[QueryCategory.VERSION_CONFLICT].recall_at_5
        > hybrid.category_breakdown[QueryCategory.VERSION_CONFLICT].recall_at_5
    )
    assert (
        rerank.category_breakdown[QueryCategory.UNANSWERABLE_ABSTENTION].abstention_accuracy
        > naive.category_breakdown[QueryCategory.UNANSWERABLE_ABSTENTION].abstention_accuracy
    )
    assert (
        rerank.category_breakdown[QueryCategory.VERSION_CONFLICT].recall_at_5
        > naive.category_breakdown[QueryCategory.VERSION_CONFLICT].recall_at_5
    )
    for other_id, other_m in by_id.items():
        if other_id != EngineId.GRAPH_HYBRID:
            assert (
                graph.category_breakdown[QueryCategory.MULTI_HOP_REASONING].recall_at_5
                > other_m.category_breakdown[QueryCategory.MULTI_HOP_REASONING].recall_at_5
            )


def test_evals_package_import_boundaries() -> None:
    evals_dir = Path(__file__).resolve().parents[1] / "packages" / "evals"
    for py_file in evals_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("services", "apps"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("services", "apps"))
