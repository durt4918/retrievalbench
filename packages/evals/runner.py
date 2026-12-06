"""Automated 5-engine x 300-query evaluation runner for RetrievalBench."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from packages.contracts.schemas import (
    AutopsySummary,
    Chunk,
    CorpusStats,
    DocFormat,
    DocStatus,
    Document,
    EngineId,
    EngineMetrics,
    EngineTuningConfig,
    GoldenQuery,
    LeaderboardResponse,
    QueryCategory,
    RetrievalTrace,
    RuntimeMode,
)
from packages.corpus import CORPUS_SEED
from packages.engines import (
    BaseRetrievalEngine,
    GraphHybridEngine,
    build_all_engines,
    default_tuning_config,
)
from packages.evals.autopsy import run_autopsy
from packages.evals.metrics import (
    QueryEvalResult,
    compute_engine_metrics,
    compute_leaderboard_kpis,
)


@dataclass
class EvaluationBundle:
    """Complete output of a 5-engine x 300-query evaluation run."""

    leaderboard: LeaderboardResponse
    autopsy: AutopsySummary
    corpus_stats: CorpusStats
    per_query_traces: dict[str, dict[EngineId, RetrievalTrace]]
    eval_by_engine: dict[EngineId, dict[str, QueryEvalResult]]
    engine_metrics_by_id: dict[EngineId, EngineMetrics]


def build_corpus_stats(
    documents: list[Document],
    queries: list[GoldenQuery],
    graph_engine: BaseRetrievalEngine | None = None,
    seed: int = CORPUS_SEED,
) -> CorpusStats:
    """Compute CorpusStats including NetworkX graph node and edge counts."""
    fmt_counts = Counter(doc.doc_format for doc in documents)
    status_counts = Counter(doc.status for doc in documents)
    cat_counts = Counter(q.category for q in queries)

    total_passages = sum(len(doc.passages) for doc in documents)
    avg_doc_chars = (
        round(sum(len(doc.content) for doc in documents) / len(documents), 2)
        if documents
        else 0.0
    )

    graph_nodes = 0
    graph_edges = 0
    if isinstance(graph_engine, GraphHybridEngine):
        graph_nodes = int(graph_engine.graph.number_of_nodes())
        graph_edges = int(graph_engine.graph.number_of_edges())

    return CorpusStats(
        total_documents=len(documents),
        total_passages=total_passages,
        total_queries=len(queries),
        documents_by_format={fmt: fmt_counts.get(fmt, 0) for fmt in DocFormat},
        documents_by_status={st: status_counts.get(st, 0) for st in DocStatus},
        queries_by_category={cat: cat_counts.get(cat, 0) for cat in QueryCategory},
        avg_doc_chars=avg_doc_chars,
        graph_nodes=graph_nodes,
        graph_edges=graph_edges,
        seed=seed,
    )


async def run_full_evaluation(
    documents: list[Document],
    queries: list[GoldenQuery],
    config: EngineTuningConfig | None = None,
    *,
    optimization_version: str = "v4",
    corpus_version: str = "2026.12.05",
    seed: int = CORPUS_SEED,
    top_k: int = 10,
    trace_store_top_k: int = 5,
    generated_at: str | None = None,
) -> EvaluationBundle:
    """Evaluate all 5 isolated engines across all golden queries and run autopsy."""
    cfg = config or default_tuning_config()
    engines = build_all_engines(documents, cfg)
    passages_by_id = {p.passage_id: p for d in documents for p in d.passages}

    engine_metrics_list: list[EngineMetrics] = []
    engine_metrics_by_id: dict[EngineId, EngineMetrics] = {}
    eval_by_engine: dict[EngineId, dict[str, QueryEvalResult]] = {}
    traces_by_engine: dict[EngineId, dict[str, RetrievalTrace]] = {}
    stage1_passages_by_engine: dict[EngineId, dict[str, list[str]]] = {}
    stage1_texts_by_engine: dict[EngineId, dict[str, list[str]]] = {}
    chunks_by_engine: dict[EngineId, dict[str, Chunk]] = {}
    per_query_traces: dict[str, dict[EngineId, RetrievalTrace]] = {
        q.query_id: {} for q in queries
    }

    for eid in EngineId:
        engine = engines[eid]
        chunks_map = {c.chunk_id: c for c in engine.chunks}
        chunks_by_engine[eid] = chunks_map

        ordered_traces: list[RetrievalTrace] = []
        traces_map: dict[str, RetrievalTrace] = {}
        stage1_p_map: dict[str, list[str]] = {}
        stage1_t_map: dict[str, list[str]] = {}

        for query in queries:
            trace = await engine.retrieve(
                query=query.text,
                top_k=top_k,
                mode=RuntimeMode.REPLAY,
            )
            trace = trace.model_copy(update={"query_id": query.query_id})
            ordered_traces.append(trace)
            traces_map[query.query_id] = trace

            stage1_p_map[query.query_id] = list(engine.last_stage1_passage_ids)
            stage1_t_map[query.query_id] = [
                chunks_map[cid].text
                for cid in engine.last_stage1_chunk_ids
                if cid in chunks_map
            ]

            stored_trace = (
                trace.model_copy(update={"hits": trace.hits[:trace_store_top_k]})
                if len(trace.hits) > trace_store_top_k
                else trace
            )
            per_query_traces[query.query_id][eid] = stored_trace

        metrics, q_evals = compute_engine_metrics(
            engine_id=eid,
            display_name=engine.display_name,
            queries=queries,
            traces=ordered_traces,
            passages_by_id=passages_by_id,
        )
        engine_metrics_list.append(metrics)
        engine_metrics_by_id[eid] = metrics
        eval_by_engine[eid] = q_evals
        traces_by_engine[eid] = traces_map
        stage1_passages_by_engine[eid] = stage1_p_map
        stage1_texts_by_engine[eid] = stage1_t_map

    kpis = compute_leaderboard_kpis(engine_metrics_list)
    timestamp = generated_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    leaderboard = LeaderboardResponse(
        generated_at=timestamp,
        corpus_version=corpus_version,
        optimization_version=optimization_version,
        kpis=kpis,
        engines=engine_metrics_list,
    )

    autopsy = run_autopsy(
        documents=documents,
        queries=queries,
        traces_by_engine=traces_by_engine,
        eval_by_engine=eval_by_engine,
        stage1_passages_by_engine=stage1_passages_by_engine,
        stage1_texts_by_engine=stage1_texts_by_engine,
        chunks_by_engine=chunks_by_engine,
    )

    corpus_stats = build_corpus_stats(
        documents=documents,
        queries=queries,
        graph_engine=engines[EngineId.GRAPH_HYBRID],
        seed=seed,
    )

    return EvaluationBundle(
        leaderboard=leaderboard,
        autopsy=autopsy,
        corpus_stats=corpus_stats,
        per_query_traces=per_query_traces,
        eval_by_engine=eval_by_engine,
        engine_metrics_by_id=engine_metrics_by_id,
    )
