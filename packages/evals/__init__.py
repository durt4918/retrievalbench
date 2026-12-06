"""Automated 5x300 evaluation, 7-class autopsy, and v0 -> v4 optimization package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from packages.evals.metrics import (
    QueryEvalResult,
    compute_engine_metrics,
    compute_leaderboard_kpis,
    estimate_cost_per_1k_queries_usd,
    evaluate_single_query,
    hit_matches_passage,
)

if TYPE_CHECKING:
    from packages.evals.autopsy import classify_failure, run_autopsy
    from packages.evals.optimizer import (
        evaluate_optimization_objective,
        get_optimization_schedule,
        run_optimization_pass,
    )
    from packages.evals.runner import (
        EvaluationBundle,
        build_corpus_stats,
        run_full_evaluation,
    )

__all__ = [
    "EvaluationBundle",
    "QueryEvalResult",
    "build_corpus_stats",
    "classify_failure",
    "compute_engine_metrics",
    "compute_leaderboard_kpis",
    "estimate_cost_per_1k_queries_usd",
    "evaluate_optimization_objective",
    "evaluate_single_query",
    "get_optimization_schedule",
    "hit_matches_passage",
    "run_autopsy",
    "run_full_evaluation",
    "run_optimization_pass",
]


def __getattr__(name: str) -> Any:
    if name in {"classify_failure", "run_autopsy"}:
        from packages.evals import autopsy

        return getattr(autopsy, name)
    if name in {
        "evaluate_optimization_objective",
        "get_optimization_schedule",
        "run_optimization_pass",
    }:
        from packages.evals import optimizer

        return getattr(optimizer, name)
    if name in {"EvaluationBundle", "build_corpus_stats", "run_full_evaluation"}:
        from packages.evals import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
