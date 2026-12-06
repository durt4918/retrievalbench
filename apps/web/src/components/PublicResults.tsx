import { BookOpen, FlaskConical } from 'lucide-react';
import { useMemo, useState } from 'react';

export interface RealSystem {
  system: string;
  kind: 'baseline' | 'repo_engine';
  metrics: Record<string, number>;
  mean_query_ms: number;
  abstained_queries: number | null;
}

export interface RealDataset {
  dataset: string;
  num_docs: number;
  num_queries: number;
  published_reference_ndcg10: Record<string, number | null>;
  systems: RealSystem[];
  environment: { generated_at: string; machine: string; models: Record<string, string> };
}

export interface RealSummary {
  datasets: RealDataset[];
}

const DATASET_LABEL: Record<string, string> = {
  scifact: 'SciFact',
  nfcorpus: 'NFCorpus',
  fiqa: 'FiQA-2018',
  hotpotqa: 'HotpotQA (pooled)',
};

const DATASET_BLURB: Record<string, string> = {
  scifact: 'Scientific claims → abstracts that support or refute them.',
  nfcorpus: 'Plain-language health questions → medical literature.',
  fiqa: 'Personal-finance questions → forum answers.',
  hotpotqa: '1,000 two-hop Wikipedia questions; each needs 2 specific paragraphs out of 9,744.',
};

const SYSTEM_LABEL: Record<string, string> = {
  bm25: 'BM25',
  dense_bge_small: 'Dense · bge-small',
  hybrid_rrf_bm25_dense: 'Hybrid RRF',
  hybrid_then_crossencoder: 'Hybrid → cross-encoder',
  'repo:naive_dense': 'naive_dense',
  'repo:hybrid_rrf': 'hybrid_rrf',
  'repo:contextual_retrieval': 'contextual_retrieval',
  'repo:rerank_corrective': 'rerank_corrective',
  'repo:graph_hybrid': 'graph_hybrid',
};

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}`;
}

interface PublicResultsProps {
  summary: RealSummary | null;
  loading: boolean;
}

export function PublicResults({ summary, loading }: PublicResultsProps) {
  const datasets = summary?.datasets ?? [];
  const [active, setActive] = useState<string | null>(null);
  const current = datasets.find((d) => d.dataset === active) ?? datasets[0];

  const rows = useMemo(() => {
    if (!current) return [];
    return [...current.systems].sort((a, b) => b.metrics['ndcg@10'] - a.metrics['ndcg@10']);
  }, [current]);

  const bestBaseline = rows.find((r) => r.kind === 'baseline');
  const bestRepo = rows.find((r) => r.kind === 'repo_engine');
  const refs = current?.published_reference_ndcg10 ?? {};
  const scaleMax = 1;

  return (
    <section id="public-data" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5 max-w-3xl">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.08em] text-[#10B981]">
            <BookOpen className="w-3.5 h-3.5" strokeWidth={1.8} />
            Public data · human relevance labels
          </div>
          <h2 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#F4F4F5]">
            How the engines hold up on data nobody here wrote
          </h2>
          <p className="text-sm leading-relaxed text-[#A1A1AA]">
            Standard BEIR datasets and HotpotQA, scored with <span className="font-mono-code text-[#D4D4D8]">pytrec_eval</span>.
            The harness reproduces the published bge-small scores to within 0.001 nDCG@10, so the
            numbers are comparable to the literature. Settings were fixed before any results were
            seen, with no tuning on test queries.
          </p>
        </div>
      </div>

      {loading && !current && (
        <div className="h-72 rounded-xl bg-[#111114] border border-white/[0.06] animate-pulse" />
      )}

      {!loading && !current && (
        <div className="rounded-xl bg-[#111114] border border-white/[0.06] px-5 py-6 text-sm text-[#71717A]">
          No public-data artifacts found. Run <span className="font-mono-code">python -m packages.realbench.run</span>.
        </div>
      )}

      {current && (
        <div className="rounded-xl bg-[#111114] border border-white/[0.07] overflow-hidden">
          {/* Dataset tabs */}
          <div role="tablist" aria-label="Dataset" className="flex flex-wrap gap-1 border-b border-white/[0.06] px-3 pt-3">
            {datasets.map((d) => {
              const selected = d.dataset === current.dataset;
              return (
                <button
                  key={d.dataset}
                  role="tab"
                  type="button"
                  aria-selected={selected}
                  onClick={() => setActive(d.dataset)}
                  className={`px-3 py-2 text-xs font-medium rounded-t-md border-b-2 transition-colors cursor-pointer ${
                    selected
                      ? 'text-[#F4F4F5] border-[#10B981] bg-white/[0.03]'
                      : 'text-[#71717A] border-transparent hover:text-[#D4D4D8]'
                  }`}
                >
                  {DATASET_LABEL[d.dataset] ?? d.dataset}
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-[1fr_300px]">
            {/* Bars */}
            <div className="p-5 space-y-4 min-w-0">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <p className="text-xs text-[#A1A1AA]">{DATASET_BLURB[current.dataset]}</p>
                <p className="text-[11px] text-[#71717A] tabular-nums">
                  {current.num_docs.toLocaleString()} docs · {current.num_queries.toLocaleString()} queries · nDCG@10
                </p>
              </div>

              <ul className="space-y-2.5">
                {rows.map((r) => {
                  const v = r.metrics['ndcg@10'];
                  const isRepo = r.kind === 'repo_engine';
                  return (
                    <li key={r.system} className="grid grid-cols-[150px_1fr_52px] sm:grid-cols-[190px_1fr_56px] items-center gap-3">
                      <div className="min-w-0">
                        <div className={`text-xs truncate ${isRepo ? 'font-mono-code text-[#D4D4D8]' : 'text-[#E4E4E7]'}`}>
                          {SYSTEM_LABEL[r.system] ?? r.system}
                        </div>
                        <div className="text-[10px] text-[#71717A]">
                          {isRepo ? 'this repo' : 'reference baseline'}
                          {r.abstained_queries ? ` · abstained ${r.abstained_queries}` : ''}
                        </div>
                      </div>
                      <div className="relative h-5 rounded bg-white/[0.04]" aria-hidden="true">
                        <div
                          className={`absolute inset-y-0 left-0 rounded ${isRepo ? 'bg-[#F59E0B]/70' : 'bg-[#10B981]/75'}`}
                          style={{ width: `${(v / scaleMax) * 100}%` }}
                        />
                        {refs.bge_small_model_card != null && (
                          <div
                            className="absolute -inset-y-0.5 w-px bg-[#A5B4FC]"
                            style={{ left: `${(refs.bge_small_model_card / scaleMax) * 100}%` }}
                            title="Published bge-small score"
                          />
                        )}
                      </div>
                      <div className="text-right text-xs font-medium tabular-nums text-[#F4F4F5]">{pct(v)}</div>
                    </li>
                  );
                })}
              </ul>

              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 pt-1 text-[11px] text-[#71717A]">
                <span className="inline-flex items-center gap-1.5"><span className="h-2 w-3 rounded-sm bg-[#10B981]/75" />Reference baseline</span>
                <span className="inline-flex items-center gap-1.5"><span className="h-2 w-3 rounded-sm bg-[#F59E0B]/70" />This repo&apos;s engines (default v4 config)</span>
                {refs.bge_small_model_card != null && (
                  <span className="inline-flex items-center gap-1.5"><span className="h-3 w-px bg-[#A5B4FC]" />Published bge-small ({pct(refs.bge_small_model_card)})</span>
                )}
                {refs.bm25_beir_paper != null && <span>Published BM25 (BEIR): {pct(refs.bm25_beir_paper)}</span>}
              </div>
            </div>

            {/* Findings */}
            <aside className="border-t lg:border-t-0 lg:border-l border-white/[0.06] p-5 space-y-4 bg-white/[0.015]">
              <div className="inline-flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.08em] text-[#A1A1AA]">
                <FlaskConical className="w-3.5 h-3.5" strokeWidth={1.8} />
                What this shows
              </div>
              {bestBaseline && bestRepo && (
                <Finding
                  value={`${pct(bestBaseline.metrics['ndcg@10'] - bestRepo.metrics['ndcg@10'])} pts`}
                  label={`gap between the best baseline (${SYSTEM_LABEL[bestBaseline.system]}) and the best engine from this repo (${SYSTEM_LABEL[bestRepo.system]}).`}
                />
              )}
              {current.dataset === 'hotpotqa' && (
                <BothGold rows={rows} />
              )}
              <RerankDelta rows={rows} />
              <p className="text-[11px] leading-relaxed text-[#71717A]">
                The engines below this section were designed and tuned on a self-generated corpus. These
                numbers are what that tuning is worth on real data. See <span className="font-mono-code">DESIGN.md</span> for why.
              </p>
            </aside>
          </div>
        </div>
      )}
    </section>
  );
}

function Finding({ value, label }: { value: string; label: string }) {
  return (
    <div className="space-y-1">
      <div className="text-2xl font-semibold tabular-nums tracking-tight text-[#F4F4F5]">{value}</div>
      <p className="text-xs leading-relaxed text-[#A1A1AA]">{label}</p>
    </div>
  );
}

function BothGold({ rows }: { rows: RealSystem[] }) {
  const graph = rows.find((r) => r.system === 'repo:graph_hybrid');
  const dense = rows.find((r) => r.system === 'dense_bge_small');
  if (!graph || !dense) return null;
  return (
    <Finding
      value={`${pct(graph.metrics.both_gold_in_top10)}%`}
      label={`of questions where graph_hybrid, the multi-hop engine, gets both gold paragraphs into its top 10. Plain dense retrieval: ${pct(dense.metrics.both_gold_in_top10)}%. Its multi-hop score on the synthetic set below is much higher.`}
    />
  );
}

function RerankDelta({ rows }: { rows: RealSystem[] }) {
  const hybrid = rows.find((r) => r.system === 'hybrid_rrf_bm25_dense');
  const reranked = rows.find((r) => r.system === 'hybrid_then_crossencoder');
  if (!hybrid || !reranked) return null;
  const delta = reranked.metrics['ndcg@10'] - hybrid.metrics['ndcg@10'];
  const sign = delta >= 0 ? '+' : '−';
  return (
    <Finding
      value={`${sign}${pct(Math.abs(delta))} pts`}
      label={
        delta < 0
          ? 'from adding an MS MARCO cross-encoder on top of hybrid retrieval. A model trained on web search queries hurts on this domain.'
          : 'from adding an MS MARCO cross-encoder on top of hybrid retrieval.'
      }
    />
  );
}
