"""In-memory application state loader and lazy engine registry for RetrievalBench."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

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
from services.api.config import Settings, load_settings

if TYPE_CHECKING:
    from packages.engines import BaseRetrievalEngine

_SINGLE_QUERY_TRACES_ADAPTER = TypeAdapter(dict[EngineId, RetrievalTrace])

ENGINE_WARMUP_ORDER: tuple[EngineId, ...] = (
    EngineId.NAIVE_DENSE,
    EngineId.RERANK_CORRECTIVE,
    EngineId.HYBRID_RRF,
    EngineId.CONTEXTUAL_RETRIEVAL,
    EngineId.GRAPH_HYBRID,
)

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
    from packages.engines.factory import default_tuning_config

    return default_tuning_config()


class LazyEngineMap(Mapping[EngineId, "BaseRetrievalEngine"]):
    """Thread-safe mapping over all 5 EngineIds that builds engines lazily on access."""

    def __init__(self, state: AppState) -> None:
        self._state = state

    def __getitem__(self, key: EngineId) -> BaseRetrievalEngine:
        try:
            engine_id = key if isinstance(key, EngineId) else EngineId(key)
        except ValueError as exc:
            raise KeyError(key) from exc
        return self._state.get_or_build_engine_sync(engine_id)

    def __iter__(self) -> Iterator[EngineId]:
        return iter(EngineId)

    def __len__(self) -> int:
        return len(EngineId)


class LazyTraceMap(Mapping[str, dict[EngineId, RetrievalTrace]]):
    """Thread-safe mapping over per_query_traces.json validating queries on demand."""

    def __init__(self, state: AppState) -> None:
        self._state = state

    def __getitem__(self, query_id: str) -> dict[EngineId, RetrievalTrace]:
        traces = self._state.get_cached_traces_sync(query_id)
        if not traces:
            raise KeyError(query_id)
        return traces

    def get(  # type: ignore[override]
        self,
        key: str,
        default: Any = None,
    ) -> Any:
        traces = self._state.get_cached_traces_sync(key)
        return traces if traces else default

    def __iter__(self) -> Iterator[str]:
        return iter(self._state.cached_trace_query_ids_sync())

    def __len__(self) -> int:
        return len(self._state.cached_trace_query_ids_sync())


@dataclass
class AppState:
    """In-memory runtime state with instant artifact startup and deferred engine warmup."""

    settings: Settings
    is_explicit_settings: bool
    documents: list[Document]
    queries: list[GoldenQuery]
    docs_by_id: dict[str, Document]
    passages_by_id: dict[str, PassageSpan]
    queries_by_id: dict[str, GoldenQuery]
    queries_by_text_lower: dict[str, GoldenQuery]
    tuning_config: EngineTuningConfig
    leaderboard: LeaderboardResponse
    autopsy: AutopsySummary
    optimization_history: OptimizationHistory
    corpus_stats: CorpusStats
    presets: list[PresetQuery]
    per_query_traces_path: Path
    live_queries_total: int = field(default=0)
    _engines: dict[EngineId, BaseRetrievalEngine] = field(default_factory=dict, repr=False)
    _engine_build_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _validated_traces: dict[str, dict[EngineId, RetrievalTrace]] = field(
        default_factory=dict, repr=False
    )
    _raw_traces: dict[str, Any] = field(default_factory=dict, repr=False)
    _raw_traces_loaded: bool = field(default=False, repr=False)
    _traces_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    engines: LazyEngineMap = field(init=False, repr=False)
    per_query_traces: LazyTraceMap = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.engines = LazyEngineMap(self)
        self.per_query_traces = LazyTraceMap(self)

    def effective_settings(self) -> Settings:
        """Return explicit settings if injected, else read live environment settings."""
        if self.is_explicit_settings:
            return self.settings
        return load_settings()

    def warmed_engine_ids(self) -> list[EngineId]:
        """Return EngineIds whose live in-memory indexes have already been built."""
        return [eid for eid in EngineId if eid in self._engines]

    def is_engine_warmed(self, engine_id: EngineId) -> bool:
        """Return True iff engine_id's live index is already built in memory."""
        return engine_id in self._engines

    def get_or_build_engine_sync(self, engine_id: EngineId) -> BaseRetrievalEngine:
        """Thread-safely return or build a single retrieval engine index."""
        existing = self._engines.get(engine_id)
        if existing is not None:
            return existing

        with self._engine_build_lock:
            existing = self._engines.get(engine_id)
            if existing is not None:
                return existing

            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            from packages.engines import build_engine

            built = build_engine(engine_id, self.documents, self.tuning_config)
            self._engines[engine_id] = built
            gc.collect()
            return built

    async def get_engine(self, engine_id: EngineId) -> BaseRetrievalEngine:
        """Return a warmed engine immediately or build it lazily in a worker thread."""
        existing = self._engines.get(engine_id)
        if existing is not None:
            return existing
        return await asyncio.to_thread(self.get_or_build_engine_sync, engine_id)

    def _ensure_raw_traces_loaded_locked(self) -> None:
        if self._raw_traces_loaded:
            return
        raw_obj = json.loads(self.per_query_traces_path.read_bytes())
        if not isinstance(raw_obj, dict):
            raise ValueError("per_query_traces.json must contain a top-level JSON object")
        self._raw_traces = raw_obj
        self._raw_traces_loaded = True

    def cached_trace_query_ids_sync(self) -> list[str]:
        """Return all query_ids available in precomputed per_query_traces.json."""
        with self._traces_lock:
            self._ensure_raw_traces_loaded_locked()
            combined = set(self._validated_traces.keys()) | set(self._raw_traces.keys())
            return sorted(combined)

    def get_cached_traces_sync(self, query_id: str) -> dict[EngineId, RetrievalTrace]:
        """Thread-safely return precomputed Replay traces for query_id if available."""
        validated = self._validated_traces.get(query_id)
        if validated is not None:
            return validated
        if self._raw_traces_loaded and query_id not in self._raw_traces:
            return {}

        with self._traces_lock:
            validated = self._validated_traces.get(query_id)
            if validated is not None:
                return validated
            self._ensure_raw_traces_loaded_locked()
            raw_entry = self._raw_traces.pop(query_id, None)
            if raw_entry is None:
                return {}
            parsed = _SINGLE_QUERY_TRACES_ADAPTER.validate_python(raw_entry)
            self._validated_traces[query_id] = parsed
            return parsed

    async def get_cached_traces_async(self, query_id: str) -> dict[EngineId, RetrievalTrace]:
        """Return precomputed Replay traces without blocking the event loop on cold read."""
        validated = self._validated_traces.get(query_id)
        if validated is not None:
            return validated
        if self._raw_traces_loaded and query_id not in self._raw_traces:
            return {}
        return await asyncio.to_thread(self.get_cached_traces_sync, query_id)

    def preload_preset_traces_sync(self) -> None:
        """Preload raw per_query_traces.json and validate curated preset traces (e.g. q-152)."""
        target_ids = [self.autopsy.default_showcase_query_id] + [
            preset.query_id for preset in self.presets
        ]
        for qid in dict.fromkeys(target_ids):
            self.get_cached_traces_sync(qid)

    async def warmup_background(self, stop_event: threading.Event | None = None) -> None:
        """Warm preset trace cache and all 5 retrieval engines sequentially in the background."""
        # Yield briefly so lifespan completes, port binds, and initial health/UI requests win.
        await asyncio.sleep(0.05)
        if stop_event is not None and stop_event.is_set():
            return

        await asyncio.to_thread(self.preload_preset_traces_sync)

        for engine_id in ENGINE_WARMUP_ORDER:
            if stop_event is not None and stop_event.is_set():
                return
            if engine_id not in self._engines:
                await asyncio.to_thread(self.get_or_build_engine_sync, engine_id)
            await asyncio.sleep(0.02)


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
    """Load lightweight evaluation artifacts and corpus metadata for instant port binding."""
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
    per_query_traces_path = artifacts_dir / "per_query_traces.json"
    if not per_query_traces_path.is_file():
        raise FileNotFoundError(
            f"Required evaluation artifact not found: {per_query_traces_path}"
        )

    documents, queries = load_dataset(seed=corpus_stats.seed)
    tuning_config = resolve_tuning_config(optimization_history)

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
        tuning_config=tuning_config,
        leaderboard=leaderboard,
        autopsy=autopsy,
        optimization_history=optimization_history,
        corpus_stats=corpus_stats,
        presets=presets,
        per_query_traces_path=per_query_traces_path,
        live_queries_total=0,
    )
