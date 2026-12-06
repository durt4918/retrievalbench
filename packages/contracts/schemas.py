"""Shared Pydantic v2 schemas and enums for RetrievalBench."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictBaseModel(BaseModel):
    """Base model enforcing strict extra-field rejection across all contracts."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# 3.1 Enums
# ---------------------------------------------------------------------------


class EngineId(StrEnum):
    NAIVE_DENSE = "naive_dense"
    HYBRID_RRF = "hybrid_rrf"
    CONTEXTUAL_RETRIEVAL = "contextual_retrieval"
    RERANK_CORRECTIVE = "rerank_corrective"
    GRAPH_HYBRID = "graph_hybrid"


class QueryCategory(StrEnum):
    EXACT_SYMBOL_LOOKUP = "exact_symbol_lookup"
    TABLE_NUMERIC = "table_numeric"
    MULTI_HOP_REASONING = "multi_hop_reasoning"
    VERSION_CONFLICT = "version_conflict"
    PARAPHRASE_CONCEPTUAL = "paraphrase_conceptual"
    UNANSWERABLE_ABSTENTION = "unanswerable_abstention"


class FailureClass(StrEnum):
    CHUNK_BOUNDARY_SPLIT = "chunk-boundary split"
    LEXICAL_ACRONYM_MISS = "lexical/acronym miss"
    SEMANTIC_DRIFT = "semantic drift"
    STALE_VERSION_CONFLICT = "stale-version conflict"
    MULTI_HOP_GAP = "multi-hop gap"
    RERANK_DROP = "rerank drop"
    UNSUPPORTED_CITATION = "unsupported citation"


class DocFormat(StrEnum):
    RFC = "rfc"
    K8S_POSTMORTEM = "k8s_postmortem"
    API_MIGRATION = "api_migration"
    ERROR_CODE_TABLE = "error_code_table"
    SECURITY_RUNBOOK = "security_runbook"


class DocStatus(StrEnum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    DRAFT = "draft"


class RuntimeMode(StrEnum):
    REPLAY = "replay"
    LIVE = "live"


# ---------------------------------------------------------------------------
# 3.2 Corpus & Chunk Models
# ---------------------------------------------------------------------------


class PassageSpan(StrictBaseModel):
    passage_id: str
    doc_id: str
    section_title: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    text: str
    symbols: list[str] = Field(default_factory=list)
    is_table: bool = False
    has_code_block: bool = False

    @model_validator(mode="after")
    def _validate_span(self) -> PassageSpan:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be strictly greater than start_char")
        return self


class Document(StrictBaseModel):
    doc_id: str
    title: str
    doc_format: DocFormat
    service: str
    version: str
    status: DocStatus
    effective_date: str
    supersedes_doc_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    content: str
    passages: list[PassageSpan]


class Chunk(StrictBaseModel):
    chunk_id: str
    doc_id: str
    engine_id: EngineId
    section_title: str
    version: str
    status: DocStatus
    service: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    text: str
    contextual_text: str
    source_passage_ids: list[str]
    token_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_span(self) -> Chunk:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be strictly greater than start_char")
        return self


# ---------------------------------------------------------------------------
# 3.3 Golden Query & Retrieval Trace Models
# ---------------------------------------------------------------------------


class GoldenQuery(StrictBaseModel):
    query_id: str
    category: QueryCategory
    text: str
    ground_truth_passage_ids: list[str]
    required_facts: list[str]
    expected_abstention: bool
    failure_trap: str
    difficulty: Literal["medium", "hard", "adversarial"]
    target_version: str | None = None
    hop_chain: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_abstention_ground_truth(self) -> GoldenQuery:
        if self.expected_abstention and self.ground_truth_passage_ids:
            raise ValueError(
                "ground_truth_passage_ids must be empty when expected_abstention is True"
            )
        if not self.expected_abstention and not self.ground_truth_passage_ids:
            raise ValueError(
                "ground_truth_passage_ids must be non-empty when expected_abstention is False"
            )
        return self


class TextSpanCitation(StrictBaseModel):
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    matched_text: str
    match_reason: str

    @model_validator(mode="after")
    def _validate_span(self) -> TextSpanCitation:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be strictly greater than start_char")
        return self


class ScoreBreakdown(StrictBaseModel):
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    graph_boost: float = 0.0
    version_boost: float = 0.0
    final_score: float


class RankedHit(StrictBaseModel):
    rank: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    doc_title: str
    version: str
    status: DocStatus
    service: str
    section_title: str
    text: str
    source_passage_ids: list[str]
    scores: ScoreBreakdown
    citations: list[TextSpanCitation]


class GraphHop(StrictBaseModel):
    source_entity: str
    relation: str
    target_entity: str
    doc_id: str
    passage_id: str | None = None


class RetrievalTrace(StrictBaseModel):
    trace_id: str
    query_id: str | None = None
    query_text: str
    rewritten_query: str | None = None
    engine_id: EngineId
    hits: list[RankedHit]
    graph_hops: list[GraphHop] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    top_confidence: float = Field(ge=0.0, le=1.0)
    answer_summary: str
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    supported_claims: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    mode: RuntimeMode = RuntimeMode.REPLAY


# ---------------------------------------------------------------------------
# 3.4 Evaluation, Autopsy & Optimization Models
# ---------------------------------------------------------------------------


class CategoryMetric(StrictBaseModel):
    category: QueryCategory
    query_count: int = Field(ge=0)
    recall_at_5: float = Field(ge=0.0, le=1.0)
    mrr_at_10: float = Field(ge=0.0, le=1.0)
    ndcg_at_10: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)


class EngineMetrics(StrictBaseModel):
    engine_id: EngineId
    display_name: str
    recall_at_5: float = Field(ge=0.0, le=1.0)
    mrr_at_10: float = Field(ge=0.0, le=1.0)
    ndcg_at_10: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    abstention_precision: float = Field(ge=0.0, le=1.0)
    abstention_recall: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    est_cost_per_1k_queries_usd: float = Field(ge=0.0)
    category_breakdown: dict[QueryCategory, CategoryMetric]


class AutopsyEvidence(StrictBaseModel):
    doc_id: str | None = None
    passage_id: str | None = None
    chunk_id: str | None = None
    excerpt: str
    detail: str


class FailureAutopsyRecord(StrictBaseModel):
    autopsy_id: str
    query_id: str
    query_text: str
    category: QueryCategory
    engine_id: EngineId
    passed: bool
    failure_class: FailureClass | None = None
    root_cause_summary: str
    evidence: list[AutopsyEvidence]
    recovered_by: list[EngineId]
    all_engines_failed: bool
    naive_trace_summary: str | None = None
    winning_trace_summary: str | None = None


class AutopsySummary(StrictBaseModel):
    total_queries: int = Field(ge=0)
    total_evaluations: int = Field(ge=0)
    failure_counts_by_class: dict[FailureClass, int]
    failure_counts_by_engine: dict[EngineId, dict[FailureClass, int]]
    recovered_count: int = Field(ge=0)
    all_engine_fail_count: int = Field(ge=0)
    default_showcase_query_id: str
    showcase_records: list[FailureAutopsyRecord]
    records: list[FailureAutopsyRecord]

    @model_validator(mode="after")
    def _normalize_failure_counts(self) -> AutopsySummary:
        normalized_by_class: dict[FailureClass, int] = {}
        for fc in FailureClass:
            val = self.failure_counts_by_class.get(fc, 0)
            if val < 0:
                raise ValueError(f"failure_counts_by_class[{fc}] must be non-negative")
            normalized_by_class[fc] = val
        self.failure_counts_by_class = normalized_by_class

        normalized_by_engine: dict[EngineId, dict[FailureClass, int]] = {}
        for engine_id, counts in self.failure_counts_by_engine.items():
            engine_counts: dict[FailureClass, int] = {}
            for fc in FailureClass:
                val = counts.get(fc, 0)
                if val < 0:
                    raise ValueError(
                        f"failure_counts_by_engine[{engine_id}][{fc}] must be non-negative"
                    )
                engine_counts[fc] = val
            normalized_by_engine[engine_id] = engine_counts
        self.failure_counts_by_engine = normalized_by_engine
        return self


class EngineTuningConfig(StrictBaseModel):
    naive_chunk_chars: int = Field(gt=0)
    naive_overlap_chars: int = Field(ge=0)
    rrf_k: int = Field(gt=0)
    dense_weight: float = Field(ge=0.0)
    bm25_weight: float = Field(ge=0.0)
    contextual_header_weight: float = Field(ge=0.0)
    rerank_symbol_weight: float = Field(ge=0.0)
    rerank_version_weight: float = Field(ge=0.0)
    rerank_heading_weight: float = Field(ge=0.0)
    rerank_proximity_weight: float = Field(ge=0.0)
    abstention_threshold: float = Field(ge=0.0, le=1.0)
    rewrite_trigger_threshold: float = Field(ge=0.0, le=1.0)
    graph_hop_boost: float = Field(ge=0.0)
    graph_max_hops: int = Field(ge=1)


class OptimizationIteration(StrictBaseModel):
    version: str
    label: str
    hypothesis: str
    config: EngineTuningConfig
    mean_recall_at_5: float = Field(ge=0.0, le=1.0)
    mean_ndcg_at_10: float = Field(ge=0.0, le=1.0)
    mean_faithfulness: float = Field(ge=0.0, le=1.0)
    abstention_precision: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    objective_score: float
    feasible: bool
    constraint_violations: list[str]
    delta_vs_prev: float
    key_finding: str


class OptimizationHistory(StrictBaseModel):
    best_version: str
    iterations: list[OptimizationIteration]


class CorpusStats(StrictBaseModel):
    total_documents: int = Field(ge=0)
    total_passages: int = Field(ge=0)
    total_queries: int = Field(ge=0)
    documents_by_format: dict[DocFormat, int]
    documents_by_status: dict[DocStatus, int]
    queries_by_category: dict[QueryCategory, int]
    avg_doc_chars: float = Field(ge=0.0)
    graph_nodes: int = Field(ge=0)
    graph_edges: int = Field(ge=0)
    seed: int


# ---------------------------------------------------------------------------
# 3.5 API Request & Response Models
# ---------------------------------------------------------------------------


class LeaderboardKpis(StrictBaseModel):
    top_engine_id: EngineId
    top_recall_at_5: float = Field(ge=0.0, le=1.0)
    faithfulness_lift_vs_naive_pp: float
    multi_hop_gain_pp: float
    abstention_precision: float = Field(ge=0.0, le=1.0)
    p95_retrieval_latency_ms: float = Field(ge=0.0)


class LeaderboardResponse(StrictBaseModel):
    generated_at: str
    corpus_version: str
    optimization_version: str
    kpis: LeaderboardKpis
    engines: list[EngineMetrics]


class CompareResponse(StrictBaseModel):
    query_id: str | None = None
    query_text: str
    left_engine: EngineId
    right_engine: EngineId
    left_trace: RetrievalTrace
    right_trace: RetrievalTrace
    left_only_doc_ids: list[str]
    right_only_doc_ids: list[str]
    shared_doc_ids: list[str]
    recall_delta_summary: str


class QueryRunRequest(StrictBaseModel):
    query: str = Field(min_length=2, max_length=500)
    engines: list[EngineId] | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    use_live_gemini: bool = False


class QueryRunResponse(StrictBaseModel):
    query: str
    mode: RuntimeMode
    traces: dict[EngineId, RetrievalTrace]
    preset_match_query_id: str | None = None


class HealthResponse(StrictBaseModel):
    status: Literal["ok"]
    mode: RuntimeMode
    gemini_configured: bool
    engines_loaded: list[EngineId]
    corpus_docs: int = Field(ge=0)
    golden_queries: int = Field(ge=0)


__all__ = [
    "StrictBaseModel",
    "EngineId",
    "QueryCategory",
    "FailureClass",
    "DocFormat",
    "DocStatus",
    "RuntimeMode",
    "PassageSpan",
    "Document",
    "Chunk",
    "GoldenQuery",
    "TextSpanCitation",
    "ScoreBreakdown",
    "RankedHit",
    "GraphHop",
    "RetrievalTrace",
    "CategoryMetric",
    "EngineMetrics",
    "AutopsyEvidence",
    "FailureAutopsyRecord",
    "AutopsySummary",
    "EngineTuningConfig",
    "OptimizationIteration",
    "OptimizationHistory",
    "CorpusStats",
    "LeaderboardKpis",
    "LeaderboardResponse",
    "CompareResponse",
    "QueryRunRequest",
    "QueryRunResponse",
    "HealthResponse",
]
