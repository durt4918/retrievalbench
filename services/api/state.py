"""In-memory application state loader for the RetrievalBench FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter

from packages.contracts.schemas import (
    AutopsySummary,
    CorpusStats,
    Document,
    EngineId,
    EngineTuningConfig,
    GoldenQuery,
    LeaderboardResponse,
    OptimizationHistory,
    PassageSpan,
    QueryCategory,
    RetrievalTrace,
    StrictBaseModel,
)
from packages.corpus import load_dataset
from packages.engines import BaseRetrievalEngine, build_all_engines, default_tuning_config
from services.api.config import Settings, load_settings

_PER_QUERY_TRACES_ADAPTER = TypeAdapter(dict[str, dict[EngineId, RetrievalTrace]])

_PREFERRED_PRESET_QUERY_IDS: tuple[str, ...] = (
    "q-001",  # exact_symbol_lookup: ERR_PAY_4092
    "q-051",  # table_numeric: checkout-api SLA table
    "q-080",  # table_numeric: order-router burst table
    "q-104",  # multi_hop_reasoning: ledger-service exit code 137 -> graph_hybrid
    "q-109",  # multi_hop_reasoning: billing-engine tax burst -> graph_hybrid
    "q-152",  # version_conflict: default showcase query
    "q-154",  # version_conflict: retry/backoff v2 vs v1
    "q-203",  # paraphrase_conceptual: zero-downtime credential swaps
    "q-251",  # unanswerable_abstention: v3 GraphQL federation
    "q-275",  # unanswerable_abstention: fabricated ERR_QNT_9907
)


class PresetQuery(StrictBaseModel):
    """Curated hard preset query exposed by GET /api/presets for the Query Lab."""

    query_id: str
    category: QueryCategory
    text: str
    difficulty: Literal["medium", "hard", "adversarial"]
    failure_trap: str
    required_facts: list[str] = Field(default_factory=list)
    expected_abstention: bool = False


def _to_preset(query: GoldenQuery) -> PresetQuery:
    return PresetQuery(
        query_id=query.query_id,
        category=query.category,
        text=query.text,
        difficulty=query.difficulty,
        failure_trap=query.failure_trap,
        required_facts=list(query.required_facts),
        expected_abstention=query.expected_abstention,
    )


def build_curated_presets(
    queries: list[GoldenQuery],
    autopsy: AutopsySummary,
    target_count: int = 10,
) -> list[PresetQuery]:
    """Select 10 curated hard preset queries spanning all 6 categories."""
    queries_by_id = {q.query_id: q for q in queries}
    selected_ids: list[str] = []
    seen_ids: set[str] = set()

    def add_qid(qid: str) -> None:
        if qid in queries_by_id and qid not in seen_ids:
            seen_ids.add(qid)
            selected_ids.append(qid)

    # Always include the default showcase query first.
    add_qid(autopsy.default_showcase_query_id)

    for qid in _PREFERRED_PRESET_QUERY_IDS:
        if len(selected_ids) >= target_count:
            break
        add_qid(qid)

    # Ensure every QueryCategory is represented even if artifacts used custom IDs.
    selected_categories = {queries_by_id[qid].category for qid in selected_ids}
    naive_recovered_qids = {
        rec.query_id
        for rec in autopsy.records
        if rec.engine_id == EngineId.NAIVE_DENSE and rec.recovered_by
    }

    for category in QueryCategory:
        if category in selected_categories:
            continue
        candidates = [
            q for q in queries if q.category == category and q.query_id not in seen_ids
        ]
        candidates.sort(
            key=lambda q: (
                0 if q.query_id in naive_recovered_qids else 1,
                0 if q.difficulty == "adversarial" else (1 if q.difficulty == "hard" else 2),
                q.query_id,
            )
        )
        if candidates:
            add_qid(candidates[0].query_id)
            selected_categories.add(category)

    # Fill up to target_count if needed.
    if len(selected_ids) < target_count:
        remaining = [q for q in queries if q.query_id not in seen_ids]
        remaining.sort(
            key=lambda q: (
                0 if q.query_id in naive_recovered_qids else 1,
                0 if q.difficulty == "adversarial" else (1 if q.difficulty == "hard" else 2),
                q.query_id,
            )
        )
        for q in remaining:
            if len(selected_ids) >= target_count:
                break
            add_qid(q.query_id)

    return [_to_preset(queries_by_id[qid]) for qid in selected_ids[:target_count]]


def resolve_tuning_config(optimization_history: OptimizationHistory) -> EngineTuningConfig:
    """Resolve best_version's EngineTuningConfig or fall back to default v4 config."""
    for iteration in optimization_history.iterations:
        if iteration.version == optimization_history.best_version:
            return iteration.config
    return default_tuning_config()


@dataclass
class AppState:
    """In-memory runtime state initialized once during FastAPI lifespan startup."""

    settings: Settings
    is_explicit_settings: bool
    documents: list[Document]
    queries: list[GoldenQuery]
    docs_by_id: dict[str, Document]
    passages_by_id: dict[str, PassageSpan]
    queries_by_id: dict[str, GoldenQuery]
    queries_by_text_lower: dict[str, GoldenQuery]
    engines: dict[EngineId, BaseRetrievalEngine]
    leaderboard: LeaderboardResponse
    autopsy: AutopsySummary
    optimization_history: OptimizationHistory
    corpus_stats: CorpusStats
    per_query_traces: dict[str, dict[EngineId, RetrievalTrace]]
    presets: list[PresetQuery]
    live_queries_total: int = field(default=0)

    def effective_settings(self) -> Settings:
        """Return explicit settings if injected, else read live environment settings."""
        if self.is_explicit_settings:
            return self.settings
        return load_settings()


def _read_artifact_text(artifacts_dir: Path, filename: str) -> str:
    path = artifacts_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required evaluation artifact not found: {path}")
    return path.read_text(encoding="utf-8")


def load_app_state(
    settings: Settings,
    *,
    is_explicit_settings: bool = False,
) -> AppState:
    """Load corpus, validated JSON artifacts, presets, and 5 indexed engines."""
    artifacts_dir = settings.artifacts_dir

    leaderboard = LeaderboardResponse.model_validate_json(
        _read_artifact_text(artifacts_dir, "leaderboard.json")
    )
    autopsy = AutopsySummary.model_validate_json(
        _read_artifact_text(artifacts_dir, "autopsy.json")
    )
    optimization_history = OptimizationHistory.model_validate_json(
        _read_artifact_text(artifacts_dir, "optimization_history.json")
    )
    corpus_stats = CorpusStats.model_validate_json(
        _read_artifact_text(artifacts_dir, "corpus_stats.json")
    )
    per_query_traces = _PER_QUERY_TRACES_ADAPTER.validate_json(
        _read_artifact_text(artifacts_dir, "per_query_traces.json")
    )

    documents, queries = load_dataset(seed=corpus_stats.seed)
    tuning_config = resolve_tuning_config(optimization_history)
    engines = build_all_engines(documents, tuning_config)

    docs_by_id = {doc.doc_id: doc for doc in documents}
    passages_by_id = {p.passage_id: p for doc in documents for p in doc.passages}
    queries_by_id = {q.query_id: q for q in queries}
    queries_by_text_lower = {q.text.strip().lower(): q for q in queries}
    presets = build_curated_presets(queries, autopsy)

    return AppState(
        settings=settings,
        is_explicit_settings=is_explicit_settings,
        documents=documents,
        queries=queries,
        docs_by_id=docs_by_id,
        passages_by_id=passages_by_id,
        queries_by_id=queries_by_id,
        queries_by_text_lower=queries_by_text_lower,
        engines=engines,
        leaderboard=leaderboard,
        autopsy=autopsy,
        optimization_history=optimization_history,
        corpus_stats=corpus_stats,
        per_query_traces=per_query_traces,
        presets=presets,
        live_queries_total=0,
    )
