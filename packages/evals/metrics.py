"""Exact IR, faithfulness, abstention, cost, and KPI calculations for RetrievalBench."""

from __future__ import annotations

import math
from dataclasses import dataclass

from packages.contracts.schemas import (
    CategoryMetric,
    EngineId,
    EngineMetrics,
    GoldenQuery,
    LeaderboardKpis,
    PassageSpan,
    QueryCategory,
    RankedHit,
    RetrievalTrace,
)

# Realistic API-equivalent pricing parameters for est_cost_per_1k_queries_usd:
# $0.075 / 1M input tokens + $0.30 / 1M output tokens + per-query architectural compute
_INPUT_USD_PER_MTOK = 0.075
_OUTPUT_USD_PER_MTOK = 0.300
_AVG_SYNTHESIS_OUTPUT_TOKENS = 110.0

_ENGINE_COMPUTE_OVERHEAD_USD_PER_1K: dict[EngineId, float] = {
    EngineId.NAIVE_DENSE: 0.008,
    EngineId.HYBRID_RRF: 0.014,
    EngineId.CONTEXTUAL_RETRIEVAL: 0.018,
    EngineId.RERANK_CORRECTIVE: 0.032,
    EngineId.GRAPH_HYBRID: 0.026,
}


@dataclass(slots=True)
class QueryEvalResult:
    """Per-(engine, query) deterministic evaluation outcome."""

    query_id: str
    category: QueryCategory
    expected_abstention: bool
    abstained: bool
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    context_precision: float
    faithfulness: float
    abstention_correct: bool
    passed: bool
    matched_gt_in_top5: list[str]
    matched_gt_in_top10: list[str]


def hit_matches_passage(
    hit: RankedHit,
    passage_id: str,
    query: GoldenQuery,
    passages_by_id: dict[str, PassageSpan] | None = None,
) -> bool:
    """Return True iff hit covers passage_id and retains at least one intact associated fact."""
    if passage_id not in hit.source_passage_ids:
        return False

    if not query.required_facts:
        return True

    if passages_by_id is not None and passage_id in passages_by_id:
        passage_text = passages_by_id[passage_id].text
        associated_facts = [fact for fact in query.required_facts if fact in passage_text]
        if associated_facts:
            return any(fact in hit.text for fact in associated_facts)
        return True

    # Fallback when passage_spans are not provided (e.g. standalone unit tests)
    if len(query.ground_truth_passage_ids) == 1:
        return any(fact in hit.text for fact in query.required_facts)
    return True


def evaluate_single_query(
    query: GoldenQuery,
    trace: RetrievalTrace,
    passages_by_id: dict[str, PassageSpan] | None = None,
) -> QueryEvalResult:
    """Compute exact per-query IR, faithfulness, and pass/fail metrics."""
    if query.expected_abstention:
        abstained = bool(trace.abstained)
        return QueryEvalResult(
            query_id=query.query_id,
            category=query.category,
            expected_abstention=True,
            abstained=abstained,
            recall_at_5=0.0,
            mrr_at_10=0.0,
            ndcg_at_10=0.0,
            context_precision=0.0,
            faithfulness=1.0 if abstained else 0.0,
            abstention_correct=abstained,
            passed=abstained,
            matched_gt_in_top5=[],
            matched_gt_in_top10=[],
        )

    if trace.abstained:
        return QueryEvalResult(
            query_id=query.query_id,
            category=query.category,
            expected_abstention=False,
            abstained=True,
            recall_at_5=0.0,
            mrr_at_10=0.0,
            ndcg_at_10=0.0,
            context_precision=0.0,
            faithfulness=0.0,
            abstention_correct=False,
            passed=False,
            matched_gt_in_top5=[],
            matched_gt_in_top10=[],
        )

    gt_pids = list(dict.fromkeys(query.ground_truth_passage_ids))
    top5 = trace.hits[:5]
    top10 = trace.hits[:10]

    matched_top5 = [
        pid
        for pid in gt_pids
        if any(hit_matches_passage(h, pid, query, passages_by_id) for h in top5)
    ]
    recall_at_5 = len(matched_top5) / max(1, len(gt_pids))

    first_rank_by_pid: dict[str, int] = {}
    first_matched_rank: int | None = None
    for idx, hit in enumerate(top10, start=1):
        hit_rank = hit.rank if hit.rank >= 1 else idx
        for pid in gt_pids:
            if pid not in first_rank_by_pid and hit_matches_passage(
                hit=hit,
                passage_id=pid,
                query=query,
                passages_by_id=passages_by_id,
            ):
                first_rank_by_pid[pid] = hit_rank
                if first_matched_rank is None:
                    first_matched_rank = hit_rank

    mrr_at_10 = 1.0 / first_matched_rank if first_matched_rank is not None else 0.0

    dcg = sum(1.0 / math.log2(rank + 1) for rank in first_rank_by_pid.values())
    ideal_count = min(len(gt_pids), 10)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_count + 1))
    ndcg_at_10 = min(1.0, dcg / idcg) if idcg > 0.0 else 0.0

    relevant_top5_hits = sum(
        1
        for hit in top5
        if any(hit_matches_passage(hit, pid, query, passages_by_id) for pid in gt_pids)
    )
    context_precision = relevant_top5_hits / max(1, len(top5))

    concat_top5 = "\n".join(hit.text for hit in top5)
    if query.required_facts:
        found_facts = sum(1 for fact in query.required_facts if fact in concat_top5)
        faithfulness = found_facts / len(query.required_facts)
    else:
        faithfulness = 1.0 if matched_top5 else 0.0

    passed = (recall_at_5 >= 1.0) and (faithfulness >= 0.5)
    matched_top10 = [pid for pid in gt_pids if pid in first_rank_by_pid]

    return QueryEvalResult(
        query_id=query.query_id,
        category=query.category,
        expected_abstention=False,
        abstained=False,
        recall_at_5=recall_at_5,
        mrr_at_10=mrr_at_10,
        ndcg_at_10=ndcg_at_10,
        context_precision=context_precision,
        faithfulness=faithfulness,
        abstention_correct=False,
        passed=passed,
        matched_gt_in_top5=matched_top5,
        matched_gt_in_top10=matched_top10,
    )


def estimate_cost_per_1k_queries_usd(
    engine_id: EngineId,
    traces: list[RetrievalTrace],
) -> float:
    """Deterministic cost model combining retrieved token volume and architectural compute."""
    if not traces:
        return round(_ENGINE_COMPUTE_OVERHEAD_USD_PER_1K.get(engine_id, 0.01), 4)

    total_input_tokens = 0.0
    total_output_tokens = 0.0
    for trace in traces:
        q_tokens = max(4.0, len(trace.query_text.split()) * 1.35)
        ctx_chars = sum(len(h.text) for h in trace.hits[:5])
        ctx_tokens = ctx_chars / 4.0
        rewrite_tokens = q_tokens * 1.4 if trace.rewritten_query else 0.0
        header_tokens = (
            len(trace.hits[:5]) * 24.0
            if engine_id
            in (
                EngineId.CONTEXTUAL_RETRIEVAL,
                EngineId.RERANK_CORRECTIVE,
                EngineId.GRAPH_HYBRID,
            )
            else 0.0
        )
        graph_tokens = len(trace.graph_hops) * 14.0
        total_input_tokens += q_tokens + ctx_tokens + rewrite_tokens + header_tokens + graph_tokens
        total_output_tokens += 16.0 if trace.abstained else _AVG_SYNTHESIS_OUTPUT_TOKENS

    n = len(traces)
    avg_in_per_1k = (total_input_tokens / n) * 1000.0
    avg_out_per_1k = (total_output_tokens / n) * 1000.0

    token_cost = (
        (avg_in_per_1k / 1_000_000.0) * _INPUT_USD_PER_MTOK
        + (avg_out_per_1k / 1_000_000.0) * _OUTPUT_USD_PER_MTOK
    )
    compute_cost = _ENGINE_COMPUTE_OVERHEAD_USD_PER_1K.get(engine_id, 0.015)
    return round(token_cost + compute_cost, 4)


def compute_engine_metrics(
    engine_id: EngineId,
    display_name: str,
    queries: list[GoldenQuery],
    traces: list[RetrievalTrace],
    passages_by_id: dict[str, PassageSpan] | None = None,
) -> tuple[EngineMetrics, dict[str, QueryEvalResult]]:
    """Aggregate EngineMetrics and per-query QueryEvalResult map for one engine."""
    if len(queries) != len(traces):
        raise ValueError(
            f"queries ({len(queries)}) and traces ({len(traces)}) must have equal length"
        )

    results_by_qid: dict[str, QueryEvalResult] = {}
    by_category: dict[QueryCategory, list[QueryEvalResult]] = {cat: [] for cat in QueryCategory}
    answerable_results: list[QueryEvalResult] = []
    unanswerable_results: list[QueryEvalResult] = []

    tp_abstain = 0
    fp_abstain = 0
    latencies_ms: list[float] = []

    for query, trace in zip(queries, traces, strict=True):
        res = evaluate_single_query(query, trace, passages_by_id=passages_by_id)
        results_by_qid[query.query_id] = res
        by_category[query.category].append(res)
        latencies_ms.append(float(trace.latency_ms))

        if query.expected_abstention:
            unanswerable_results.append(res)
            if res.abstained:
                tp_abstain += 1
        else:
            answerable_results.append(res)
            if res.abstained:
                fp_abstain += 1

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    recall_at_5 = _mean([r.recall_at_5 for r in answerable_results])
    mrr_at_10 = _mean([r.mrr_at_10 for r in answerable_results])
    ndcg_at_10 = _mean([r.ndcg_at_10 for r in answerable_results])
    context_precision = _mean([r.context_precision for r in answerable_results])

    all_results = answerable_results + unanswerable_results
    faithfulness = _mean([r.faithfulness for r in all_results])

    abstention_denom = tp_abstain + fp_abstain
    abstention_precision = (
        round(tp_abstain / abstention_denom, 4) if abstention_denom > 0 else 0.0
    )
    abstention_recall = (
        round(tp_abstain / len(unanswerable_results), 4) if unanswerable_results else 0.0
    )

    if latencies_ms:
        import numpy as np

        arr = np.asarray(latencies_ms, dtype=np.float64)
        p95_latency_ms = round(float(np.percentile(arr, 95)), 3)
        avg_latency_ms = round(float(np.mean(arr)), 3)
    else:
        p95_latency_ms = 0.0
        avg_latency_ms = 0.0

    est_cost = estimate_cost_per_1k_queries_usd(engine_id, traces)

    category_breakdown: dict[QueryCategory, CategoryMetric] = {}
    for cat in QueryCategory:
        cat_res = by_category[cat]
        if cat == QueryCategory.UNANSWERABLE_ABSTENTION:
            acc = _mean([1.0 if r.abstention_correct else 0.0 for r in cat_res])
            category_breakdown[cat] = CategoryMetric(
                category=cat,
                query_count=len(cat_res),
                recall_at_5=0.0,
                mrr_at_10=0.0,
                ndcg_at_10=0.0,
                context_precision=0.0,
                faithfulness=acc,
                abstention_accuracy=acc,
            )
        else:
            category_breakdown[cat] = CategoryMetric(
                category=cat,
                query_count=len(cat_res),
                recall_at_5=_mean([r.recall_at_5 for r in cat_res]),
                mrr_at_10=_mean([r.mrr_at_10 for r in cat_res]),
                ndcg_at_10=_mean([r.ndcg_at_10 for r in cat_res]),
                context_precision=_mean([r.context_precision for r in cat_res]),
                faithfulness=_mean([r.faithfulness for r in cat_res]),
                abstention_accuracy=0.0,
            )

    metrics = EngineMetrics(
        engine_id=engine_id,
        display_name=display_name,
        recall_at_5=recall_at_5,
        mrr_at_10=mrr_at_10,
        ndcg_at_10=ndcg_at_10,
        context_precision=context_precision,
        faithfulness=faithfulness,
        abstention_precision=abstention_precision,
        abstention_recall=abstention_recall,
        p95_latency_ms=p95_latency_ms,
        avg_latency_ms=avg_latency_ms,
        est_cost_per_1k_queries_usd=est_cost,
        category_breakdown=category_breakdown,
    )
    return metrics, results_by_qid


def compute_leaderboard_kpis(engines: list[EngineMetrics]) -> LeaderboardKpis:
    """Compute top-bar LeaderboardKpis using locked cross-engine formulas."""
    if not engines:
        raise ValueError("engines list must be non-empty")

    by_id = {m.engine_id: m for m in engines}
    top_engine = max(
        engines,
        key=lambda m: (m.recall_at_5, m.faithfulness, m.ndcg_at_10),
    )
    naive = by_id.get(EngineId.NAIVE_DENSE, top_engine)
    rerank = by_id.get(EngineId.RERANK_CORRECTIVE, top_engine)
    graph = by_id.get(EngineId.GRAPH_HYBRID, top_engine)

    max_faithfulness = max(m.faithfulness for m in engines)
    faithfulness_lift_pp = round((max_faithfulness - naive.faithfulness) * 100.0, 2)

    graph_mh = graph.category_breakdown[QueryCategory.MULTI_HOP_REASONING].recall_at_5
    naive_mh = naive.category_breakdown[QueryCategory.MULTI_HOP_REASONING].recall_at_5
    multi_hop_gain_pp = round((graph_mh - naive_mh) * 100.0, 2)

    return LeaderboardKpis(
        top_engine_id=top_engine.engine_id,
        top_recall_at_5=round(top_engine.recall_at_5, 4),
        faithfulness_lift_vs_naive_pp=faithfulness_lift_pp,
        multi_hop_gain_pp=multi_hop_gain_pp,
        abstention_precision=round(rerank.abstention_precision, 4),
        p95_retrieval_latency_ms=round(top_engine.p95_latency_ms, 3),
    )
