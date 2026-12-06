import { AlertTriangle, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import {
  fetchAutopsy,
  fetchCorpusStats,
  fetchHealth,
  fetchLeaderboard,
  fetchOptimizationHistory,
  fetchPresets,
  fetchRealSummary,
} from './api/client';
import { ArenaLeaderboard } from './components/ArenaLeaderboard';
import { AutopsyExplorer, type AutopsyFilterMode } from './components/AutopsyExplorer';
import { CategoryHeatmap } from './components/CategoryHeatmap';
import { KpiBar, SyntheticKpis } from './components/KpiBar';
import { OptimizationCurve } from './components/OptimizationCurve';
import { PublicResults, type RealSummary } from './components/PublicResults';
import { QueryLab, type QueryLabInspectRequest } from './components/QueryLab';
import type {
  AutopsySummary,
  CorpusStats,
  EngineId,
  FailureClass,
  GoldenQuery,
  HealthResponse,
  LeaderboardResponse,
  OptimizationHistory,
} from './types/contracts';

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [leaderboard, setLeaderboard] = useState<LeaderboardResponse | null>(null);
  const [corpusStats, setCorpusStats] = useState<CorpusStats | null>(null);
  const [optimizationHistory, setOptimizationHistory] = useState<OptimizationHistory | null>(null);
  const [autopsy, setAutopsy] = useState<AutopsySummary | null>(null);
  const [presets, setPresets] = useState<GoldenQuery[]>([]);
  const [realSummary, setRealSummary] = useState<RealSummary | null>(null);

  const [initialLoading, setInitialLoading] = useState<boolean>(true);
  const [autopsyLoading, setAutopsyLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [filterMode, setFilterMode] = useState<AutopsyFilterMode>('all');
  const [selectedClass, setSelectedClass] = useState<FailureClass | ''>('');
  const [inspectRequest, setInspectRequest] = useState<QueryLabInspectRequest | null>(null);

  const loadCoreData = useCallback(async (signal?: AbortSignal) => {
    setInitialLoading(true);
    setLoadError(null);
    try {
      const [h, lb, cs, opt, pr, real] = await Promise.all([
        fetchHealth(signal),
        fetchLeaderboard(signal),
        fetchCorpusStats(signal),
        fetchOptimizationHistory(signal),
        fetchPresets(signal),
        fetchRealSummary(signal),
      ]);
      setRealSummary(real);
      setHealth(h);
      setLeaderboard(lb);
      setCorpusStats(cs);
      setOptimizationHistory(opt);
      setPresets(pr);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setLoadError(
        err instanceof Error
          ? `Failed to load RetrievalBench API telemetry: ${err.message}`
          : 'Failed to load RetrievalBench API telemetry.',
      );
    } finally {
      setInitialLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadCoreData(controller.signal);
    return () => controller.abort();
  }, [loadCoreData]);

  useEffect(() => {
    const controller = new AbortController();
    setAutopsyLoading(true);
    fetchAutopsy(
      {
        filter: filterMode,
        failure_class: selectedClass || undefined,
        limit: 120,
      },
      controller.signal,
    )
      .then((res) => {
        setAutopsy(res);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setLoadError((prev) =>
          prev ??
          (err instanceof Error ? `Autopsy load failed: ${err.message}` : 'Autopsy load failed'),
        );
      })
      .finally(() => {
        setAutopsyLoading(false);
      });
    return () => controller.abort();
  }, [filterMode, selectedClass]);

  function handleInspectInQueryLab(queryId: string, leftEngine: EngineId, rightEngine: EngineId) {
    setInspectRequest({
      queryId,
      leftEngine,
      rightEngine,
      nonce: Date.now(),
    });
    const el = document.getElementById('query-lab');
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  return (
    <div className="min-h-screen bg-[#09090B] text-[#F4F4F5] flex flex-col">
      <KpiBar
        health={health}
        leaderboard={leaderboard}
        corpusStats={corpusStats}
        loading={initialLoading}
      />

      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">
        {loadError && (
          <div className="rounded-lg bg-[#F43F5E]/10 border border-[#F43F5E]/35 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs text-[#FDA4AF]">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 text-[#F43F5E]" />
              <span>{loadError}</span>
            </div>
            <button
              type="button"
              onClick={() => void loadCoreData()}
              className="px-2.5 py-1 rounded bg-[#18181B] border border-white/[0.1] text-[#F4F4F5] hover:bg-[#27272A] inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" />
              Retry
            </button>
          </div>
        )}

        {/* Section 1: Results on public data (the headline) */}
        <PublicResults summary={realSummary} loading={initialLoading} />

        {/* Synthetic stress-test divider */}
        <div id="stress-test" className="pt-6 border-t border-white/[0.08] space-y-1.5 max-w-3xl">
          <div className="text-[11px] font-medium uppercase tracking-[0.08em] text-[#F59E0B]">
            Synthetic stress test · self-generated corpus
          </div>
          <h2 className="text-lg font-semibold tracking-tight text-[#F4F4F5]">
            Failure-mode lab on 120 generated docs
          </h2>
          <p className="text-sm leading-relaxed text-[#A1A1AA]">
            Everything below runs on a corpus and query set produced by this repo&apos;s own
            generator, and the engine config was tuned on those same queries. Use it to probe
            specific failure modes (split tables, stale versions, multi-hop links), not as a
            measure of real-world quality. &ldquo;Fact coverage&rdquo; counts required fact strings
            found in the retrieved text. No answer is generated.
          </p>
        </div>

        <SyntheticKpis leaderboard={leaderboard} loading={initialLoading} />

        {/* Section 2: 5-Engine Arena Leaderboard + 5x6 Category Heatmap */}
        <section id="arena" className="grid grid-cols-1 gap-5">
          <div className="min-w-0">
            <ArenaLeaderboard
              engines={leaderboard?.engines ?? []}
              topEngineId={leaderboard?.kpis.top_engine_id}
              loading={initialLoading}
            />
          </div>
          <div className="min-w-0">
            <CategoryHeatmap
              engines={leaderboard?.engines ?? []}
              loading={initialLoading}
            />
          </div>
        </section>

        {/* Section 3: Live Side-by-Side Query Lab */}
        <QueryLab
          presets={presets}
          health={health}
          inspectRequest={inspectRequest}
        />

        {/* Section 4: Automated Failure-Mode Autopsy Explorer */}
        <AutopsyExplorer
          autopsy={autopsy}
          loading={autopsyLoading}
          filterMode={filterMode}
          selectedClass={selectedClass}
          onFilterModeChange={setFilterMode}
          onSelectedClassChange={setSelectedClass}
          onInspectInQueryLab={handleInspectInQueryLab}
        />

        {/* Section 5: v0 -> v4 Optimization Curve & Iteration Cards */}
        <OptimizationCurve history={optimizationHistory} loading={initialLoading} />
      </main>

      <footer className="border-t border-white/[0.08] py-4 mt-4">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#71717A] tabular-nums">
          <div className="flex flex-wrap items-center gap-3">
            <span>RetrievalBench</span>
            {corpusStats && (
              <>
                <span>·</span>
                <span>
                  {corpusStats.total_passages} passages · {corpusStats.graph_nodes} graph nodes ·{' '}
                  {corpusStats.graph_edges} edges · seed {corpusStats.seed}
                </span>
              </>
            )}
          </div>
          {leaderboard && (
            <span className="font-mono-code">
              corpus {leaderboard.corpus_version} · opt {leaderboard.optimization_version}
            </span>
          )}
        </div>
      </footer>
    </div>
  );
}

export default App;
