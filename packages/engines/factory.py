"""Engine factory and default calibrated v4 tuning configuration."""

from __future__ import annotations

from packages.contracts.schemas import Document, EngineId, EngineTuningConfig
from packages.engines.base import BaseRetrievalEngine
from packages.engines.contextual_retrieval import ContextualRetrievalEngine
from packages.engines.graph_hybrid import GraphHybridEngine
from packages.engines.hybrid_rrf import HybridRRFEngine
from packages.engines.naive_dense import NaiveDenseEngine
from packages.engines.rerank_corrective import RerankCorrectiveEngine

ENGINE_CLASSES: dict[EngineId, type[BaseRetrievalEngine]] = {
    EngineId.NAIVE_DENSE: NaiveDenseEngine,
    EngineId.HYBRID_RRF: HybridRRFEngine,
    EngineId.CONTEXTUAL_RETRIEVAL: ContextualRetrievalEngine,
    EngineId.RERANK_CORRECTIVE: RerankCorrectiveEngine,
    EngineId.GRAPH_HYBRID: GraphHybridEngine,
}


def default_tuning_config() -> EngineTuningConfig:
    """Return the calibrated v4 EngineTuningConfig baseline."""
    return EngineTuningConfig(
        naive_chunk_chars=360,
        naive_overlap_chars=40,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.2,
        contextual_header_weight=2.0,
        rerank_symbol_weight=0.45,
        rerank_version_weight=0.35,
        rerank_heading_weight=0.20,
        rerank_proximity_weight=0.20,
        abstention_threshold=0.52,
        rewrite_trigger_threshold=0.58,
        graph_hop_boost=0.09,
        graph_max_hops=2,
    )


def build_engine(
    engine_id: EngineId,
    documents: list[Document],
    config: EngineTuningConfig | None = None,
) -> BaseRetrievalEngine:
    """Instantiate and index a single retrieval engine."""
    cfg = config or default_tuning_config()
    cls = ENGINE_CLASSES[engine_id]
    engine = cls()
    engine.build_index(documents, cfg)
    return engine


def build_all_engines(
    documents: list[Document],
    config: EngineTuningConfig | None = None,
) -> dict[EngineId, BaseRetrievalEngine]:
    """Instantiate and index all 5 isolated retrieval engines."""
    cfg = config or default_tuning_config()
    engines: dict[EngineId, BaseRetrievalEngine] = {}
    for engine_id in EngineId:
        engines[engine_id] = build_engine(engine_id, documents, cfg)
    return engines
