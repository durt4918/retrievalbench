import { Activity, Cpu, Database, ShieldCheck, Sparkles, Zap } from 'lucide-react';
import type { CorpusStats, HealthResponse, LeaderboardResponse } from '../types/contracts';
import { ENGINE_LABELS } from '../types/contracts';

interface KpiBarProps {
  health: HealthResponse | null;
  leaderboard: LeaderboardResponse | null;
  corpusStats: CorpusStats | null;
  loading: boolean;
}

export function KpiBar({ health, leaderboard, corpusStats }: KpiBarProps) {
  const isLive = health?.mode === 'live';

  const totalDocs = corpusStats?.total_documents ?? health?.corpus_docs;
  const totalQueries = corpusStats?.total_queries ?? health?.golden_queries;

  return (
    <header className="border-b border-white/[0.08] bg-[#09090B]/95 backdrop-blur-md sticky top-0 z-30">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-4 space-y-4">
        {/* Top Navigation & Runtime Badges */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="h-8 w-8 rounded-lg bg-[#18181B] border border-white/[0.1] flex items-center justify-center shrink-0">
              <Cpu className="w-4 h-4 text-[#6366F1]" strokeWidth={1.75} />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2.5 flex-wrap">
                <h1 className="text-base sm:text-lg font-semibold tracking-tight text-[#F4F4F5]">
                  RetrievalBench
                </h1>
                {leaderboard?.optimization_version && (
                  <span className="font-mono-code text-[11px] px-2 py-0.5 rounded-md bg-[#18181B] border border-white/[0.08] text-[#A1A1AA] whitespace-nowrap">
                    {`v0\u00A0→\u00A0${leaderboard.optimization_version}`}
                  </span>
                )}
              </div>
              <p className="text-xs text-[#71717A] truncate">
                RAG retrieval benchmark on public data, plus a synthetic failure-mode lab
              </p>
            </div>
          </div>

          <div className="flex items-center flex-wrap gap-2">
            {/* Section jump links */}
            <nav className="hidden xl:flex items-center gap-1 mr-2 text-xs text-[#A1A1AA]">
              <a
                href="#public-data"
                className="px-2.5 py-1 rounded-md hover:bg-[#18181B] hover:text-[#F4F4F5] transition-colors"
              >
                Public data
              </a>
              <a
                href="#stress-test"
                className="px-2.5 py-1 rounded-md hover:bg-[#18181B] hover:text-[#F4F4F5] transition-colors"
              >
                Stress test
              </a>
              <a
                href="#query-lab"
                className="px-2.5 py-1 rounded-md hover:bg-[#18181B] hover:text-[#F4F4F5] transition-colors"
              >
                Query Lab
              </a>
              <a
                href="#autopsy"
                className="px-2.5 py-1 rounded-md hover:bg-[#18181B] hover:text-[#F4F4F5] transition-colors"
              >
                Autopsy
              </a>
              <a
                href="#optimization"
                className="px-2.5 py-1 rounded-md hover:bg-[#18181B] hover:text-[#F4F4F5] transition-colors"
              >
                Optimization
              </a>
            </nav>

            {/* Corpus Pill */}
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#111114] border border-white/[0.08] text-xs text-[#A1A1AA] tabular-nums">
              <Database className="w-3.5 h-3.5 text-[#38BDF8]" strokeWidth={1.6} />
              {totalDocs !== undefined && totalQueries !== undefined ? (
                <span>
                  Synthetic: {totalDocs} docs · {totalQueries} queries
                </span>
              ) : (
                <span className="text-[#71717A]">Loading corpus…</span>
              )}
            </div>

            {/* Mode Badge */}
            {health ? (
              <div
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-medium tabular-nums ${
                  isLive
                    ? 'bg-[#6366F1]/15 border-[#6366F1]/40 text-[#A5B4FC]'
                    : 'bg-[#10B981]/10 border-[#10B981]/30 text-[#10B981]'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    isLive ? 'bg-[#6366F1]' : 'bg-[#10B981]'
                  }`}
                />
                {isLive ? 'Live Gemini Mode' : 'Replay Mode · $0'}
              </div>
            ) : (
              <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#111114] border border-white/[0.08] text-xs text-[#71717A]">
                Checking mode…
              </div>
            )}
          </div>
        </div>

      </div>
    </header>
  );
}

interface KpiCardProps {
  label: string;
  value: string | null;
  sub: string;
  icon: React.ReactNode;
  accent: 'emerald' | 'rose' | 'indigo' | 'sky' | 'neutral';
  loading: boolean;
}

function KpiCard({ label, value, sub, icon, accent, loading }: KpiCardProps) {
  const valueColor =
    accent === 'emerald'
      ? 'text-[#10B981]'
      : accent === 'rose'
        ? 'text-[#F43F5E]'
        : accent === 'indigo'
          ? 'text-[#A5B4FC]'
          : accent === 'sky'
            ? 'text-[#38BDF8]'
            : 'text-[#F4F4F5]';

  return (
    <div className="obsidian-card px-3.5 py-3 flex flex-col justify-between gap-1.5 hover:border-[#27272A] transition-colors">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA]">
          {label}
        </span>
        {icon}
      </div>
      {value !== null ? (
        <div className={`text-xl font-semibold tracking-tight tabular-nums ${valueColor}`}>
          {value}
        </div>
      ) : loading ? (
        <div className="h-7 w-24 rounded bg-[#18181B] animate-pulse" />
      ) : (
        <div className="text-sm text-[#71717A]">Unavailable</div>
      )}
      <div className="text-[11px] text-[#71717A] truncate">{sub}</div>
    </div>
  );
}

interface SyntheticKpisProps {
  leaderboard: LeaderboardResponse | null;
  loading: boolean;
}

/** Headline numbers from the self-generated stress test (shown inside that section only). */
export function SyntheticKpis({ leaderboard, loading }: SyntheticKpisProps) {
  const kpis = leaderboard?.kpis;
  return (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          <KpiCard
            label="Top Recall@5"
            value={kpis ? `${(kpis.top_recall_at_5 * 100).toFixed(1)}%` : null}
            sub={kpis ? ENGINE_LABELS[kpis.top_engine_id] : 'Awaiting leaderboard'}
            icon={<Activity className="w-3.5 h-3.5 text-[#38BDF8]" strokeWidth={1.6} />}
            accent="sky"
            loading={loading}
          />
          <KpiCard
            label="Fact-Coverage Lift vs. Naive"
            value={
              kpis
                ? `${kpis.faithfulness_lift_vs_naive_pp >= 0 ? '+' : ''}${kpis.faithfulness_lift_vs_naive_pp.toFixed(1)} pp`
                : null
            }
            sub="Max engine vs. naive_dense"
            icon={<Sparkles className="w-3.5 h-3.5 text-[#10B981]" strokeWidth={1.6} />}
            accent={kpis && kpis.faithfulness_lift_vs_naive_pp >= 0 ? 'emerald' : 'rose'}
            loading={loading}
          />
          <KpiCard
            label="Multi-Hop Gain"
            value={
              kpis
                ? `${kpis.multi_hop_gain_pp >= 0 ? '+' : ''}${kpis.multi_hop_gain_pp.toFixed(1)} pp`
                : null
            }
            sub="graph_hybrid vs. naive_dense"
            icon={<Activity className="w-3.5 h-3.5 text-[#6366F1]" strokeWidth={1.6} />}
            accent={kpis && kpis.multi_hop_gain_pp >= 0 ? 'indigo' : 'rose'}
            loading={loading}
          />
          <KpiCard
            label="Abstention Precision"
            value={kpis ? `${(kpis.abstention_precision * 100).toFixed(1)}%` : null}
            sub="rerank_corrective CRAG gate"
            icon={<ShieldCheck className="w-3.5 h-3.5 text-[#10B981]" strokeWidth={1.6} />}
            accent="emerald"
            loading={loading}
          />
          <KpiCard
            label="p95 Retrieval Latency"
            value={kpis ? `${kpis.p95_retrieval_latency_ms.toFixed(1)} ms` : null}
            sub={kpis ? `Top engine (${kpis.top_engine_id})` : 'Offline CPU index'}
            icon={<Zap className="w-3.5 h-3.5 text-[#38BDF8]" strokeWidth={1.6} />}
            accent="neutral"
            loading={loading}
          />
        </div>
  );
}
