export type EngineId =
  | 'naive_dense'
  | 'hybrid_rrf'
  | 'contextual_retrieval'
  | 'rerank_corrective'
  | 'graph_hybrid';

export type QueryCategory =
  | 'exact_symbol_lookup'
  | 'table_numeric'
  | 'multi_hop_reasoning'
  | 'version_conflict'
  | 'paraphrase_conceptual'
  | 'unanswerable_abstention';

export type FailureClass =
  | 'chunk-boundary split'
  | 'lexical/acronym miss'
  | 'semantic drift'
  | 'stale-version conflict'
  | 'multi-hop gap'
  | 'rerank drop'
  | 'unsupported citation';

export type DocFormat =
  | 'rfc'
  | 'k8s_postmortem'
  | 'api_migration'
  | 'error_code_table'
  | 'security_runbook';

export type DocStatus = 'active' | 'deprecated' | 'draft';

export type RuntimeMode = 'replay' | 'live';

export interface GoldenQuery {
  query_id: string;
  category: QueryCategory;
  text: string;
  ground_truth_passage_ids: string[];
  required_facts: string[];
  expected_abstention: boolean;
  failure_trap: string;
  difficulty: 'medium' | 'hard' | 'adversarial';
  target_version: string | null;
  hop_chain: string[];
}

export interface TextSpanCitation {
  start_char: number;
  end_char: number;
  matched_text: string;
  match_reason: string;
}

export interface ScoreBreakdown {
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  rerank_score: number;
  graph_boost: number;
  version_boost: number;
  final_score: number;
}

export interface RankedHit {
  rank: number;
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  version: string;
  status: DocStatus;
  service: string;
  section_title: string;
  text: string;
  source_passage_ids: string[];
  scores: ScoreBreakdown;
  citations: TextSpanCitation[];
}

export interface GraphHop {
  source_entity: string;
  relation: string;
  target_entity: string;
  doc_id: string;
  passage_id: string | null;
}

export interface RetrievalTrace {
  trace_id: string;
  query_id: string | null;
  query_text: string;
  rewritten_query: string | null;
  engine_id: EngineId;
  hits: RankedHit[];
  graph_hops: GraphHop[];
  abstained: boolean;
  abstention_reason: string | null;
  top_confidence: number;
  answer_summary: string;
  faithfulness_score: number;
  supported_claims: number;
  total_claims: number;
  latency_ms: number;
  mode: RuntimeMode;
}

export interface CategoryMetric {
  category: QueryCategory;
  query_count: number;
  recall_at_5: number;
  mrr_at_10: number;
  ndcg_at_10: number;
  context_precision: number;
  faithfulness: number;
  abstention_accuracy: number;
}

export interface EngineMetrics {
  engine_id: EngineId;
  display_name: string;
  recall_at_5: number;
  mrr_at_10: number;
  ndcg_at_10: number;
  context_precision: number;
  faithfulness: number;
  abstention_precision: number;
  abstention_recall: number;
  p95_latency_ms: number;
  avg_latency_ms: number;
  est_cost_per_1k_queries_usd: number;
  category_breakdown: Record<QueryCategory, CategoryMetric>;
}

export interface AutopsyEvidence {
  doc_id: string | null;
  passage_id: string | null;
  chunk_id: string | null;
  excerpt: string;
  detail: string;
}

export interface FailureAutopsyRecord {
  autopsy_id: string;
  query_id: string;
  query_text: string;
  category: QueryCategory;
  engine_id: EngineId;
  passed: boolean;
  failure_class: FailureClass | null;
  root_cause_summary: string;
  evidence: AutopsyEvidence[];
  recovered_by: EngineId[];
  all_engines_failed: boolean;
  naive_trace_summary: string | null;
  winning_trace_summary: string | null;
}

export interface AutopsySummary {
  total_queries: number;
  total_evaluations: number;
  failure_counts_by_class: Record<FailureClass, number>;
  failure_counts_by_engine: Record<EngineId, Record<FailureClass, number>>;
  recovered_count: number;
  all_engine_fail_count: number;
  default_showcase_query_id: string;
  showcase_records: FailureAutopsyRecord[];
  records: FailureAutopsyRecord[];
}

export interface EngineTuningConfig {
  naive_chunk_chars: number;
  naive_overlap_chars: number;
  rrf_k: number;
  dense_weight: number;
  bm25_weight: number;
  contextual_header_weight: number;
  rerank_symbol_weight: number;
  rerank_version_weight: number;
  rerank_heading_weight: number;
  rerank_proximity_weight: number;
  abstention_threshold: number;
  rewrite_trigger_threshold: number;
  graph_hop_boost: number;
  graph_max_hops: number;
}

export interface OptimizationIteration {
  version: string;
  label: string;
  hypothesis: string;
  config: EngineTuningConfig;
  mean_recall_at_5: number;
  mean_ndcg_at_10: number;
  mean_faithfulness: number;
  abstention_precision: number;
  p95_latency_ms: number;
  objective_score: number;
  feasible: boolean;
  constraint_violations: string[];
  delta_vs_prev: number;
  key_finding: string;
}

export interface OptimizationHistory {
  best_version: string;
  iterations: OptimizationIteration[];
}

export interface CorpusStats {
  total_documents: number;
  total_passages: number;
  total_queries: number;
  documents_by_format: Record<DocFormat, number>;
  documents_by_status: Record<DocStatus, number>;
  queries_by_category: Record<QueryCategory, number>;
  avg_doc_chars: number;
  graph_nodes: number;
  graph_edges: number;
  seed: number;
}

export interface LeaderboardKpis {
  top_engine_id: EngineId;
  top_recall_at_5: number;
  faithfulness_lift_vs_naive_pp: number;
  multi_hop_gain_pp: number;
  abstention_precision: number;
  p95_retrieval_latency_ms: number;
}

export interface LeaderboardResponse {
  generated_at: string;
  corpus_version: string;
  optimization_version: string;
  kpis: LeaderboardKpis;
  engines: EngineMetrics[];
}

export interface CompareResponse {
  query_id: string | null;
  query_text: string;
  left_engine: EngineId;
  right_engine: EngineId;
  left_trace: RetrievalTrace;
  right_trace: RetrievalTrace;
  left_only_doc_ids: string[];
  right_only_doc_ids: string[];
  shared_doc_ids: string[];
  recall_delta_summary: string;
}

export interface QueryRunRequest {
  query: string;
  engines?: EngineId[] | null;
  top_k?: number;
  use_live_gemini?: boolean;
}

export interface QueryRunResponse {
  query: string;
  mode: RuntimeMode;
  traces: Record<EngineId, RetrievalTrace>;
  preset_match_query_id: string | null;
}

export interface HealthResponse {
  status: 'ok';
  mode: RuntimeMode;
  gemini_configured: boolean;
  engines_loaded: EngineId[];
  corpus_docs: number;
  golden_queries: number;
}

export const ENGINE_ORDER: EngineId[] = [
  'naive_dense',
  'hybrid_rrf',
  'contextual_retrieval',
  'rerank_corrective',
  'graph_hybrid',
];

export const ENGINE_LABELS: Record<EngineId, string> = {
  naive_dense: 'Naive Dense',
  hybrid_rrf: 'Hybrid RRF',
  contextual_retrieval: 'Contextual Retrieval',
  rerank_corrective: 'Rerank + CRAG',
  graph_hybrid: 'Graph Hybrid',
};

export const CATEGORY_ORDER: QueryCategory[] = [
  'exact_symbol_lookup',
  'table_numeric',
  'multi_hop_reasoning',
  'version_conflict',
  'paraphrase_conceptual',
  'unanswerable_abstention',
];

export const CATEGORY_SHORT_LABELS: Record<QueryCategory, string> = {
  exact_symbol_lookup: 'exact_symbol',
  table_numeric: 'table_numeric',
  multi_hop_reasoning: 'multi_hop',
  version_conflict: 'version_conflict',
  paraphrase_conceptual: 'paraphrase',
  unanswerable_abstention: 'unanswerable',
};

export const FAILURE_CLASSES: FailureClass[] = [
  'chunk-boundary split',
  'lexical/acronym miss',
  'semantic drift',
  'stale-version conflict',
  'multi-hop gap',
  'rerank drop',
  'unsupported citation',
];
