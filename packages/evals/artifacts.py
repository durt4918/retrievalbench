"""CLI and artifact persistence for RetrievalBench evaluation outputs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import TypeAdapter

from packages.contracts.schemas import (
    AutopsySummary,
    CorpusStats,
    EngineId,
    LeaderboardResponse,
    OptimizationHistory,
    RetrievalTrace,
)
from packages.corpus import CORPUS_SEED, load_dataset
from packages.evals.optimizer import run_optimization_pass
from packages.evals.runner import EvaluationBundle

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "evals" / "artifacts"
_PER_QUERY_TRACES_ADAPTER = TypeAdapter(dict[str, dict[EngineId, RetrievalTrace]])


def validate_persisted_artifacts(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
    """Read back and strictly validate all 5 JSON artifacts against Pydantic schemas."""
    LeaderboardResponse.model_validate_json(
        (artifacts_dir / "leaderboard.json").read_text(encoding="utf-8")
    )
    AutopsySummary.model_validate_json(
        (artifacts_dir / "autopsy.json").read_text(encoding="utf-8")
    )
    OptimizationHistory.model_validate_json(
        (artifacts_dir / "optimization_history.json").read_text(encoding="utf-8")
    )
    CorpusStats.model_validate_json(
        (artifacts_dir / "corpus_stats.json").read_text(encoding="utf-8")
    )
    _PER_QUERY_TRACES_ADAPTER.validate_json(
        (artifacts_dir / "per_query_traces.json").read_text(encoding="utf-8")
    )


async def generate_and_persist_artifacts(
    output_dir: Path | None = None,
    *,
    seed: int = CORPUS_SEED,
) -> tuple[OptimizationHistory, EvaluationBundle]:
    """Run v0 -> v4 optimization pass, persist all 5 JSON artifacts, and validate schemas."""
    target_dir = output_dir or DEFAULT_ARTIFACTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    documents, queries = load_dataset(seed=seed)
    history, bundles = await run_optimization_pass(documents, queries, seed=seed)
    best_bundle = bundles[history.best_version]

    (target_dir / "leaderboard.json").write_text(
        best_bundle.leaderboard.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (target_dir / "autopsy.json").write_text(
        best_bundle.autopsy.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (target_dir / "optimization_history.json").write_text(
        history.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (target_dir / "corpus_stats.json").write_text(
        best_bundle.corpus_stats.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    serialized_traces = {
        qid: {
            eid.value: trace.model_dump(mode="json")
            for eid, trace in eng_map.items()
        }
        for qid, eng_map in best_bundle.per_query_traces.items()
    }
    (target_dir / "per_query_traces.json").write_text(
        json.dumps(serialized_traces, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    validate_persisted_artifacts(target_dir)
    return history, best_bundle


def main() -> None:
    history, best_bundle = asyncio.run(generate_and_persist_artifacts())
    print(f"Optimization best_version={history.best_version}")
    for it in history.iterations:
        print(
            f"  {it.version} ({it.label}): R@5={it.mean_recall_at_5:.4f} "
            f"nDCG@10={it.mean_ndcg_at_10:.4f} Faith={it.mean_faithfulness:.4f} "
            f"AP={it.abstention_precision:.4f} p95={it.p95_latency_ms:.2f}ms "
            f"feasible={it.feasible} obj={it.objective_score:.3f}"
        )
    print(f"Leaderboard KPIs: {best_bundle.leaderboard.kpis.model_dump()}")
    print(
        f"Autopsy: showcase={best_bundle.autopsy.default_showcase_query_id}, "
        f"recovered={best_bundle.autopsy.recovered_count}, "
        f"all_failed={best_bundle.autopsy.all_engine_fail_count}, "
        f"classes={ {k.value: v for k, v in best_bundle.autopsy.failure_counts_by_class.items()} }"
    )


if __name__ == "__main__":
    main()
