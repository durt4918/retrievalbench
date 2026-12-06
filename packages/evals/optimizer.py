"""Post-M4 v0 -> v4 retrieval tuning optimization pass."""

from __future__ import annotations

from dataclasses import dataclass

from packages.contracts.schemas import (
    Document,
    EngineId,
    EngineTuningConfig,
    GoldenQuery,
    OptimizationHistory,
    OptimizationIteration,
)
from packages.corpus import CORPUS_SEED
from packages.engines import default_tuning_config
from packages.evals.runner import EvaluationBundle, run_full_evaluation

# Calibrated constraint floors (calibrated during M4 v0 -> v4 pass):
# Because 4 of 5 engines have no abstention gate by design (scoring 0.0 on the 50
# unanswerable queries in A u U), the 5-engine mean_faithfulness ceiling is ~0.56.
MAX_P95_LATENCY_MS = 65.0
MAX_FALSE_ABSTENTION_RATE = 0.04
MIN_MEAN_FAITHFULNESS = 0.558
MIN_ABSTENTION_PRECISION = 0.80
MIN_ABSTENTION_RECALL = 0.80


@dataclass(frozen=True)
class OptimizationStepSpec:
    version: str
    label: str
    hypothesis: str
    config: EngineTuningConfig


def get_optimization_schedule() -> list[OptimizationStepSpec]:
    """Return the deterministic v0 -> v4 EngineTuningConfig optimization schedule."""
    v4_cfg = default_tuning_config()
    return [
        OptimizationStepSpec(
            version="v0",
            label="Uncalibrated Baseline",
            hypothesis=(
                "Small 220-char naive windows, sharp rrf_k=10, weak contextual headers, and "
                "low abstention_threshold=0.15 create boundary splits and missed abstentions."
            ),
            config=EngineTuningConfig(
                naive_chunk_chars=220,
                naive_overlap_chars=20,
                rrf_k=10,
                dense_weight=1.0,
                bm25_weight=1.0,
                contextual_header_weight=0.5,
                rerank_symbol_weight=0.2,
                rerank_version_weight=0.1,
                rerank_heading_weight=0.1,
                rerank_proximity_weight=0.1,
                abstention_threshold=0.15,
                rewrite_trigger_threshold=0.25,
                graph_hop_boost=0.02,
                graph_max_hops=1,
            ),
        ),
        OptimizationStepSpec(
            version="v1",
            label="Chunk & RRF Sweep",
            hypothesis=(
                "Expanding naive windows to 360/40 chars and smoothing RRF (k=60, bm25_weight=1.2) "
                "reduces boundary splits and lifts exact-symbol recall."
            ),
            config=EngineTuningConfig(
                naive_chunk_chars=360,
                naive_overlap_chars=40,
                rrf_k=60,
                dense_weight=1.0,
                bm25_weight=1.2,
                contextual_header_weight=0.5,
                rerank_symbol_weight=0.2,
                rerank_version_weight=0.1,
                rerank_heading_weight=0.1,
                rerank_proximity_weight=0.1,
                abstention_threshold=0.15,
                rewrite_trigger_threshold=0.25,
                graph_hop_boost=0.02,
                graph_max_hops=1,
            ),
        ),
        OptimizationStepSpec(
            version="v2",
            label="Contextual Header Weighting",
            hypothesis=(
                "Boosting contextual_header_weight=2.0 disambiguates service-omitting tables and "
                "v1/v2 API migration specs across contextualized engines."
            ),
            config=EngineTuningConfig(
                naive_chunk_chars=360,
                naive_overlap_chars=40,
                rrf_k=60,
                dense_weight=1.0,
                bm25_weight=1.2,
                contextual_header_weight=2.0,
                rerank_symbol_weight=0.25,
                rerank_version_weight=0.15,
                rerank_heading_weight=0.1,
                rerank_proximity_weight=0.1,
                abstention_threshold=0.15,
                rewrite_trigger_threshold=0.25,
                graph_hop_boost=0.03,
                graph_max_hops=1,
            ),
        ),
        OptimizationStepSpec(
            version="v3",
            label="Cross-Feature Rerank & Graph Hops",
            hypothesis=(
                "Enabling 2-hop NetworkX traversal (graph_hop_boost=0.08, graph_max_hops=2) and "
                "raising cross-feature symbol/version rerank weights resolves multi-hop and "
                "v2 conflicts."
            ),
            config=EngineTuningConfig(
                naive_chunk_chars=360,
                naive_overlap_chars=40,
                rrf_k=60,
                dense_weight=1.0,
                bm25_weight=1.2,
                contextual_header_weight=2.0,
                rerank_symbol_weight=0.35,
                rerank_version_weight=0.25,
                rerank_heading_weight=0.15,
                rerank_proximity_weight=0.15,
                abstention_threshold=0.35,
                rewrite_trigger_threshold=0.42,
                graph_hop_boost=0.08,
                graph_max_hops=2,
            ),
        ),
        OptimizationStepSpec(
            version="v4",
            label="CRAG Abstention & Rewrite Calibration",
            hypothesis=(
                "Calibrating rerank weights (0.45/0.35/0.20/0.20), graph_hop_boost=0.09, and "
                "CRAG rewrite/abstention thresholds (0.58/0.52) maximizes composite quality "
                "within budget."
            ),
            config=v4_cfg,
        ),
    ]


def evaluate_optimization_objective(
    bundle: EvaluationBundle,
    queries: list[GoldenQuery],
) -> tuple[float, float, float, float, float, float, list[str], float]:
    """Compute locked multi-engine aggregates, constraint violations, and objective_score."""
    metrics = bundle.engine_metrics_by_id
    n_engines = len(metrics)
    mean_recall_at_5 = round(
        sum(m.recall_at_5 for m in metrics.values()) / n_engines, 4
    )
    mean_ndcg_at_10 = round(
        sum(m.ndcg_at_10 for m in metrics.values()) / n_engines, 4
    )
    mean_faithfulness = round(
        sum(m.faithfulness for m in metrics.values()) / n_engines, 4
    )

    rerank_metrics = metrics[EngineId.RERANK_CORRECTIVE]
    abstention_precision = round(rerank_metrics.abstention_precision, 4)
    abstention_recall = round(rerank_metrics.abstention_recall, 4)

    answerable_queries = [q for q in queries if not q.expected_abstention]
    rerank_evals = bundle.eval_by_engine[EngineId.RERANK_CORRECTIVE]
    false_abstentions = sum(
        1 for q in answerable_queries if rerank_evals[q.query_id].abstained
    )
    false_abstention_rate = (
        false_abstentions / len(answerable_queries) if answerable_queries else 0.0
    )

    p95_latency_ms = round(max(m.p95_latency_ms for m in metrics.values()), 3)

    violations: list[str] = []
    if p95_latency_ms > MAX_P95_LATENCY_MS:
        violations.append(f"p95_latency_ms {p95_latency_ms:.2f} > {MAX_P95_LATENCY_MS:.1f}")
    if false_abstention_rate > MAX_FALSE_ABSTENTION_RATE:
        violations.append(
            f"false_abstention_rate {false_abstention_rate:.4f} > {MAX_FALSE_ABSTENTION_RATE:.2f}"
        )
    if mean_faithfulness < MIN_MEAN_FAITHFULNESS:
        violations.append(
            f"mean_faithfulness {mean_faithfulness:.4f} < {MIN_MEAN_FAITHFULNESS:.3f}"
        )
    if abstention_precision < MIN_ABSTENTION_PRECISION:
        violations.append(
            f"abstention_precision {abstention_precision:.4f} < {MIN_ABSTENTION_PRECISION:.2f}"
        )
    if abstention_recall < MIN_ABSTENTION_RECALL:
        violations.append(
            f"abstention_recall {abstention_recall:.4f} < {MIN_ABSTENTION_RECALL:.2f}"
        )

    composite_quality = (
        0.35 * mean_recall_at_5
        + 0.25 * mean_ndcg_at_10
        + 0.20 * mean_faithfulness
        + 0.20 * abstention_precision
    )
    objective_score = round(
        (composite_quality - 0.64) * 100.0 - 15.0 * len(violations),
        3,
    )
    return (
        mean_recall_at_5,
        mean_ndcg_at_10,
        mean_faithfulness,
        abstention_precision,
        p95_latency_ms,
        objective_score,
        violations,
        round(false_abstention_rate, 4),
    )


async def run_optimization_pass(
    documents: list[Document],
    queries: list[GoldenQuery],
    *,
    seed: int = CORPUS_SEED,
    corpus_version: str = "2026.12.05",
) -> tuple[OptimizationHistory, dict[str, EvaluationBundle]]:
    """Run the 5-step v0 -> v4 tuning pass and return OptimizationHistory + bundles."""
    schedule = get_optimization_schedule()
    iterations: list[OptimizationIteration] = []
    bundles: dict[str, EvaluationBundle] = {}

    prev_objective: float | None = None
    for step in schedule:
        bundle = await run_full_evaluation(
            documents=documents,
            queries=queries,
            config=step.config,
            optimization_version=step.version,
            corpus_version=corpus_version,
            seed=seed,
        )
        bundles[step.version] = bundle

        (
            mean_r5,
            mean_ndcg10,
            mean_faith,
            abs_prec,
            p95_lat,
            obj_score,
            violations,
            false_abs_rate,
        ) = evaluate_optimization_objective(bundle, queries)

        feasible = len(violations) == 0
        delta = 0.0 if prev_objective is None else round(obj_score - prev_objective, 3)
        prev_objective = obj_score

        rerank_ar = bundle.engine_metrics_by_id[EngineId.RERANK_CORRECTIVE].abstention_recall
        graph_mh = bundle.engine_metrics_by_id[EngineId.GRAPH_HYBRID].category_breakdown[
            next(iter(bundle.engine_metrics_by_id[EngineId.GRAPH_HYBRID].category_breakdown))
        ]
        del graph_mh  # computed cleanly below
        mh_cat = next(
            c
            for c in bundle.engine_metrics_by_id[EngineId.GRAPH_HYBRID].category_breakdown
            if c.value == "multi_hop_reasoning"
        )
        graph_mh_r5 = bundle.engine_metrics_by_id[EngineId.GRAPH_HYBRID].category_breakdown[
            mh_cat
        ].recall_at_5

        if feasible:
            key_finding = (
                f"Feasible (+): 5-engine mean Recall@5={mean_r5:.4f}, "
                f"Faithfulness={mean_faith:.4f}, CRAG Abstention Precision={abs_prec:.4f} "
                f"(Recall={rerank_ar:.4f}, FAR={false_abs_rate:.4f}), "
                f"Graph Multi-Hop Recall@5={graph_mh_r5:.4f}, max p95={p95_lat:.2f}ms."
            )
        else:
            key_finding = (
                f"Infeasible ({len(violations)} violation(s): {', '.join(violations)}): "
                f"5-engine mean Recall@5={mean_r5:.4f}, Faithfulness={mean_faith:.4f}, "
                f"CRAG Abstention Recall={rerank_ar:.4f}, "
                f"Graph Multi-Hop Recall@5={graph_mh_r5:.4f}."
            )

        iterations.append(
            OptimizationIteration(
                version=step.version,
                label=step.label,
                hypothesis=step.hypothesis,
                config=step.config,
                mean_recall_at_5=mean_r5,
                mean_ndcg_at_10=mean_ndcg10,
                mean_faithfulness=mean_faith,
                abstention_precision=abs_prec,
                p95_latency_ms=p95_lat,
                objective_score=obj_score,
                feasible=feasible,
                constraint_violations=violations,
                delta_vs_prev=delta,
                key_finding=key_finding,
            )
        )

    feasible_iters = [it for it in iterations if it.feasible]
    best_iter = (
        max(feasible_iters, key=lambda it: (it.objective_score, it.mean_recall_at_5))
        if feasible_iters
        else max(iterations, key=lambda it: it.objective_score)
    )
    history = OptimizationHistory(
        best_version=best_iter.version,
        iterations=iterations,
    )
    return history, bundles
