import {
  AlertTriangle,
  ArrowRightLeft,
  CheckCircle2,
  GitBranch,
  Play,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { ApiError, fetchCompare, runQuery } from '../api/client';
import type {
  CompareResponse,
  EngineId,
  GoldenQuery,
  HealthResponse,
  QueryRunResponse,
  RankedHit,
  RetrievalTrace,
  TextSpanCitation,
} from '../types/contracts';
import {
  CATEGORY_SHORT_LABELS,
  ENGINE_LABELS,
  ENGINE_ORDER,
} from '../types/contracts';

export interface QueryLabInspectRequest {
  queryId: string;
  leftEngine: EngineId;
  rightEngine: EngineId;
  nonce: number;
}

interface QueryLabProps {
  presets: GoldenQuery[];
  health: HealthResponse | null;
  inspectRequest: QueryLabInspectRequest | null;
}

interface DiffSummary {
  leftOnlyDocIds: string[];
  rightOnlyDocIds: string[];
  sharedDocIds: string[];
  summaryText: string;
}

function computeClientDiff(left: RetrievalTrace, right: RetrievalTrace): DiffSummary {
  const leftDocs: string[] = [];
  const leftSeen = new Set<string>();
  for (const h of left.hits) {
    if (!leftSeen.has(h.doc_id)) {
      leftSeen.add(h.doc_id);
      leftDocs.push(h.doc_id);
    }
  }

  const rightDocs: string[] = [];
  const rightSeen = new Set<string>();
  for (const h of right.hits) {
    if (!rightSeen.has(h.doc_id)) {
      rightSeen.add(h.doc_id);
      rightDocs.push(h.doc_id);
    }
  }

  const leftOnlyDocIds = leftDocs.filter((d) => !rightSeen.has(d));
  const rightOnlyDocIds = rightDocs.filter((d) => !leftSeen.has(d));
  const sharedDocIds = leftDocs.filter((d) => rightSeen.has(d));

  const leftLabel = ENGINE_LABELS[left.engine_id];
  const rightLabel = ENGINE_LABELS[right.engine_id];
  const isGolden = Boolean(left.query_id || right.query_id);
  const faithLabel = isGolden ? 'golden fact coverage' : 'extractive fact coverage';
  let summaryText = `${rightLabel} retrieved ${rightDocs.length} unique doc(s) vs ${leftLabel} ${leftDocs.length} unique doc(s) (${rightOnlyDocIds.length} recovered); ${faithLabel} ${(left.faithfulness_score * 100).toFixed(0)}%\u00A0→\u00A0${(right.faithfulness_score * 100).toFixed(0)}%.`;
  if (right.abstained && !left.abstained) {
    summaryText = `${rightLabel} safely abstained (confidence ${(right.top_confidence * 100).toFixed(0)}%) while ${leftLabel} emitted ${left.hits.length} ungrounded hit(s).`;
  } else if (left.abstained && !right.abstained) {
    summaryText = `${leftLabel} abstained (confidence ${(left.top_confidence * 100).toFixed(0)}%) while ${rightLabel} returned ${rightDocs.length} doc(s).`;
  }

  return {
    leftOnlyDocIds,
    rightOnlyDocIds,
    sharedDocIds,
    summaryText,
  };
}

function renderHighlightedText(text: string, citations: TextSpanCitation[]) {
  if (!citations || citations.length === 0) {
    return <span>{text}</span>;
  }

  const normalized = citations
    .map((c) => ({
      start: Math.max(0, Math.min(text.length, c.start_char)),
      end: Math.max(0, Math.min(text.length, c.end_char)),
      reason: c.match_reason,
    }))
    .filter((c) => c.end > c.start)
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const merged: Array<{ start: number; end: number; reason: string }> = [];
  for (const span of normalized) {
    const prev = merged[merged.length - 1];
    if (prev && span.start < prev.end) {
      if (span.end > prev.end) {
        prev.end = span.end;
      }
      if (!prev.reason.includes(span.reason)) {
        prev.reason = `${prev.reason}, ${span.reason}`;
      }
    } else {
      merged.push({ ...span });
    }
  }

  if (merged.length === 0) {
    return <span>{text}</span>;
  }

  const nodes: React.ReactNode[] = [];
  let cursor = 0;
  merged.forEach((span, idx) => {
    if (span.start > cursor) {
      nodes.push(<span key={`t-${idx}`}>{text.slice(cursor, span.start)}</span>);
    }
    nodes.push(
      <mark
        key={`m-${idx}`}
        title={`Citation match: ${span.reason}`}
        className="bg-[#38BDF8]/20 text-[#E0F2FE] border-b border-[#38BDF8]/60 rounded-[2px] px-0.5"
      >
        {text.slice(span.start, span.end)}
      </mark>,
    );
    cursor = span.end;
  });

  if (cursor < text.length) {
    nodes.push(<span key="t-tail">{text.slice(cursor)}</span>);
  }

  return <>{nodes}</>;
}

export function QueryLab({ presets, health, inspectRequest }: QueryLabProps) {
  const [queryText, setQueryText] = useState<string>('');
  const [selectedPresetId, setSelectedPresetId] = useState<string>('');
  const [leftEngine, setLeftEngine] = useState<EngineId>('naive_dense');
  const [rightEngine, setRightEngine] = useState<EngineId>('rerank_corrective');
  const [useLiveGemini, setUseLiveGemini] = useState<boolean>(false);

  const [runResult, setRunResult] = useState<QueryRunResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [activePresetInfo, setActivePresetInfo] = useState<GoldenQuery | null>(null);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Load first preset once presets arrive if nothing is loaded yet
  useEffect(() => {
    if (presets.length > 0 && !selectedPresetId && !queryText && !inspectRequest) {
      const initial = presets[0];
      setSelectedPresetId(initial.query_id);
      setQueryText(initial.text);
      setActivePresetInfo(initial);
      void loadCachedCompare(initial.query_id, leftEngine, rightEngine);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [presets]);

  // Handle external "Inspect in Query Lab" requests from AutopsyExplorer
  useEffect(() => {
    if (!inspectRequest) return;
    setLeftEngine(inspectRequest.leftEngine);
    setRightEngine(inspectRequest.rightEngine);
    setSelectedPresetId(inspectRequest.queryId);
    const matchingPreset = presets.find((p) => p.query_id === inspectRequest.queryId) ?? null;
    setActivePresetInfo(matchingPreset);
    setRunResult(null);
    void loadCachedCompare(
      inspectRequest.queryId,
      inspectRequest.leftEngine,
      inspectRequest.rightEngine,
    );
  }, [inspectRequest, presets]);

  async function loadCachedCompare(
    queryId: string,
    left: EngineId,
    right: EngineId,
  ) {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchCompare({ query_id: queryId, left, right });
      setCompareResult(res);
      setQueryText(res.query_text);
      setRunResult(null);
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.detail : err instanceof Error ? err.message : 'Compare failed';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }

  async function handlePresetChange(presetId: string) {
    setSelectedPresetId(presetId);
    if (!presetId) {
      setActivePresetInfo(null);
      return;
    }
    const preset = presets.find((p) => p.query_id === presetId) ?? null;
    setActivePresetInfo(preset);
    if (preset) {
      setQueryText(preset.text);
      await loadCachedCompare(preset.query_id, leftEngine, rightEngine);
    }
  }

  async function handleRunLiveQuery(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = queryText.trim();
    if (trimmed.length < 2) {
      setError('Enter at least 2 characters to run retrieval across all 5 engines.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      // Single POST /api/query/run executing all 5 engines once
      const res = await runQuery({
        query: trimmed,
        engines: null,
        top_k: 5,
        use_live_gemini: useLiveGemini && Boolean(health?.gemini_configured),
      });
      setRunResult(res);
      setCompareResult(null);
      if (res.preset_match_query_id) {
        setSelectedPresetId(res.preset_match_query_id);
        const matched = presets.find((p) => p.query_id === res.preset_match_query_id) ?? null;
        setActivePresetInfo(matched);
      } else {
        setSelectedPresetId('');
        setActivePresetInfo(null);
      }
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.detail : err instanceof Error ? err.message : 'Query run failed';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }

  function handleEngineSelection(side: 'left' | 'right', nextEngine: EngineId) {
    const nextLeft = side === 'left' ? nextEngine : leftEngine;
    const nextRight = side === 'right' ? nextEngine : rightEngine;
    setLeftEngine(nextLeft);
    setRightEngine(nextRight);

    // If we have a 5-engine runResult in memory, switch instantaneously client-side.
    // Otherwise, if viewing a cached compareResult with a query_id, refresh via GET /api/compare.
    if (!runResult && compareResult?.query_id) {
      void loadCachedCompare(compareResult.query_id, nextLeft, nextRight);
    }
  }

  const { leftTrace, rightTrace, diff, activeModeLabel } = useMemo(() => {
    if (runResult) {
      const lt = runResult.traces[leftEngine];
      const rt = runResult.traces[rightEngine];
      if (lt && rt) {
        return {
          leftTrace: lt,
          rightTrace: rt,
          diff: computeClientDiff(lt, rt),
          activeModeLabel:
            runResult.mode === 'live' ? 'Live POST /api/query/run · Gemini' : 'Live POST /api/query/run · Replay',
        };
      }
    }
    if (compareResult) {
      return {
        leftTrace: compareResult.left_trace,
        rightTrace: compareResult.right_trace,
        diff: {
          leftOnlyDocIds: compareResult.left_only_doc_ids,
          rightOnlyDocIds: compareResult.right_only_doc_ids,
          sharedDocIds: compareResult.shared_doc_ids,
          summaryText: compareResult.recall_delta_summary,
        },
        activeModeLabel: 'Cached GET /api/compare',
      };
    }
    return {
      leftTrace: null,
      rightTrace: null,
      diff: null,
      activeModeLabel: null,
    };
  }, [runResult, compareResult, leftEngine, rightEngine]);

  return (
    <section id="query-lab" className="obsidian-card p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#F4F4F5] tracking-tight">
            Live Side-by-Side Query Lab
          </h2>
          <p className="text-xs text-[#71717A]">
            Execute custom queries across all 5 engines in one call or inspect hard golden presets with exact span citations &amp; graph hops.
          </p>
        </div>
        {activeModeLabel && (
          <span className="font-mono-code text-[11px] px-2.5 py-1 rounded-md bg-[#18181B] border border-white/[0.08] text-[#A1A1AA]">
            {activeModeLabel}
          </span>
        )}
      </div>

      {/* Query Controls */}
      <form onSubmit={handleRunLiveQuery} className="space-y-3">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
          {/* Preset selector */}
          <div className="lg:col-span-4">
            <label
              htmlFor="preset-select"
              className="block text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA] mb-1.5"
            >
              Hard Golden Preset
            </label>
            <select
              id="preset-select"
              value={selectedPresetId}
              onChange={(e) => void handlePresetChange(e.target.value)}
              className="w-full h-9 px-3 rounded-lg bg-[#18181B] border border-white/[0.08] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
            >
              <option value="">Custom query…</option>
              {presets.map((p) => (
                <option key={p.query_id} value={p.query_id}>
                  [{p.query_id}] {CATEGORY_SHORT_LABELS[p.category]} — {p.text.slice(0, 58)}
                  {p.text.length > 58 ? '…' : ''}
                </option>
              ))}
            </select>
          </div>

          {/* Left Engine */}
          <div className="sm:col-span-6 lg:col-span-3">
            <label
              htmlFor="left-engine-select"
              className="block text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA] mb-1.5"
            >
              Left Engine (Baseline)
            </label>
            <select
              id="left-engine-select"
              value={leftEngine}
              onChange={(e) => handleEngineSelection('left', e.target.value as EngineId)}
              className="w-full h-9 px-3 rounded-lg bg-[#18181B] border border-white/[0.08] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
            >
              {ENGINE_ORDER.map((id) => (
                <option key={id} value={id}>
                  {ENGINE_LABELS[id]} ({id})
                </option>
              ))}
            </select>
          </div>

          {/* Right Engine */}
          <div className="sm:col-span-6 lg:col-span-3">
            <label
              htmlFor="right-engine-select"
              className="block text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA] mb-1.5"
            >
              Right Engine (Challenger)
            </label>
            <select
              id="right-engine-select"
              value={rightEngine}
              onChange={(e) => handleEngineSelection('right', e.target.value as EngineId)}
              className="w-full h-9 px-3 rounded-lg bg-[#18181B] border border-white/[0.08] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
            >
              {ENGINE_ORDER.map((id) => (
                <option key={id} value={id}>
                  {ENGINE_LABELS[id]} ({id})
                </option>
              ))}
            </select>
          </div>

          {/* Live Gemini option */}
          <div className="lg:col-span-2 flex flex-col justify-end">
            <label
              className={`h-9 px-3 rounded-lg border flex items-center justify-between gap-2 text-xs select-none ${
                health?.gemini_configured
                  ? 'bg-[#18181B] border-white/[0.08] text-[#F4F4F5] cursor-pointer hover:border-[#27272A]'
                  : 'bg-[#111114] border-white/[0.05] text-[#71717A] cursor-not-allowed'
              }`}
              title={
                health?.gemini_configured
                  ? 'Synthesize answers with Gemini API'
                  : 'GEMINI_API_KEY not configured; Replay Mode active'
              }
            >
              <span className="inline-flex items-center gap-1.5 truncate">
                <Sparkles className="w-3.5 h-3.5 text-[#6366F1] shrink-0" />
                <span className="truncate">Gemini Live</span>
              </span>
              <input
                type="checkbox"
                checked={useLiveGemini && Boolean(health?.gemini_configured)}
                disabled={!health?.gemini_configured}
                onChange={(e) => setUseLiveGemini(e.target.checked)}
                className="accent-[#6366F1]"
              />
            </label>
          </div>
        </div>

        {/* Free-text query input + Run button */}
        <div className="flex flex-col sm:flex-row gap-2.5">
          <input
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="Ask a technical question (e.g., error code ERR_*, v2 migration policy, multi-hop incident)..."
            className="flex-1 h-10 px-3.5 rounded-lg bg-[#18181B] border border-white/[0.08] text-sm text-[#F4F4F5] placeholder:text-[#71717A] focus:outline-none focus:border-[#6366F1]"
          />
          <button
            type="submit"
            disabled={loading}
            className="h-10 px-4 rounded-lg bg-[#6366F1] hover:bg-[#5558E6] disabled:opacity-60 text-white text-xs font-medium inline-flex items-center justify-center gap-2 transition-colors cursor-pointer shrink-0"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            {loading ? 'Running 5 Engines…' : 'Run Query'}
          </button>
        </div>
      </form>

      {/* Preset failure trap callout */}
      {activePresetInfo && (
        <div className="obsidian-subcard px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-mono-code text-[11px] px-1.5 py-0.5 rounded bg-[#6366F1]/15 text-[#A5B4FC] border border-[#6366F1]/30">
              {activePresetInfo.query_id}
            </span>
            <span className="font-mono-code text-[11px] text-[#38BDF8]">
              {CATEGORY_SHORT_LABELS[activePresetInfo.category]}
            </span>
            <span className="text-[#A1A1AA]">
              Trap: <span className="text-[#F4F4F5]">{activePresetInfo.failure_trap}</span>
            </span>
            {activePresetInfo.required_facts && activePresetInfo.required_facts.length > 0 && (
              <span className="text-[#A1A1AA]">
                Required facts:{' '}
                <span className="font-mono-code text-[11px] text-[#6EE7B7]">
                  {activePresetInfo.required_facts.join(' · ')}
                </span>
              </span>
            )}
          </div>
          {activePresetInfo.expected_abstention && (
            <span className="px-2 py-0.5 rounded bg-[#F59E0B]/15 border border-[#F59E0B]/30 text-[#FCD34D] text-[11px] font-medium">
              Expected Abstention
            </span>
          )}
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-[#F43F5E]/10 border border-[#F43F5E]/30 px-3.5 py-2.5 text-xs text-[#FDA4AF] flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-[#F43F5E]" />
          <span>{error}</span>
        </div>
      )}

      {/* Doc Diff Summary Bar */}
      {diff && (
        <div className="obsidian-subcard px-3.5 py-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 text-[#F4F4F5] font-medium">
              <ArrowRightLeft className="w-3.5 h-3.5 text-[#38BDF8]" />
              <span>{diff.summaryText}</span>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[11px]">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[#A1A1AA]">Left Missed / Right Recovered:</span>
              {diff.rightOnlyDocIds.length > 0 ? (
                diff.rightOnlyDocIds.map((docId) => (
                  <span
                    key={`ro-${docId}`}
                    className="font-mono-code px-1.5 py-0.5 rounded bg-[#10B981]/15 border border-[#10B981]/30 text-[#10B981]"
                  >
                    +{docId}
                  </span>
                ))
              ) : (
                <span className="text-[#71717A]">None</span>
              )}
            </div>
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[#A1A1AA]">Shared:</span>
              {diff.sharedDocIds.length > 0 ? (
                diff.sharedDocIds.map((docId) => (
                  <span
                    key={`sh-${docId}`}
                    className="font-mono-code px-1.5 py-0.5 rounded bg-[#6366F1]/15 border border-[#6366F1]/30 text-[#A5B4FC]"
                  >
                    {docId}
                  </span>
                ))
              ) : (
                <span className="text-[#71717A]">None</span>
              )}
            </div>
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-[#A1A1AA]">Left Only:</span>
              {diff.leftOnlyDocIds.length > 0 ? (
                diff.leftOnlyDocIds.map((docId) => (
                  <span
                    key={`lo-${docId}`}
                    className="font-mono-code px-1.5 py-0.5 rounded bg-[#F59E0B]/15 border border-[#F59E0B]/30 text-[#FCD34D]"
                  >
                    {docId}
                  </span>
                ))
              ) : (
                <span className="text-[#71717A]">None</span>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Side-by-Side Trace Panes */}
      {leftTrace && rightTrace ? (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <TracePane
            title="Left Engine"
            trace={leftTrace}
            otherDocIds={new Set(rightTrace.hits.map((h) => h.doc_id))}
            side="left"
          />
          <TracePane
            title="Right Engine"
            trace={rightTrace}
            otherDocIds={new Set(leftTrace.hits.map((h) => h.doc_id))}
            side="right"
          />
        </div>
      ) : (
        <div className="py-10 text-center text-xs text-[#71717A]">
          {loading ? 'Retrieving traces…' : 'Select a preset or enter a query and click Run Query.'}
        </div>
      )}
    </section>
  );
}

interface TracePaneProps {
  title: string;
  trace: RetrievalTrace;
  otherDocIds: Set<string>;
  side: 'left' | 'right';
}

function TracePane({ title, trace, otherDocIds, side }: TracePaneProps) {
  const isGoldenQuery = Boolean(trace.query_id);
  const faithBadgeTone =
    trace.faithfulness_score >= 0.7
      ? 'bg-[#10B981]/15 border-[#10B981]/30 text-[#10B981]'
      : trace.faithfulness_score >= 0.4
        ? 'bg-[#F59E0B]/15 border-[#F59E0B]/30 text-[#FCD34D]'
        : 'bg-[#F43F5E]/15 border-[#F43F5E]/30 text-[#FDA4AF]';

  const faithDetail =
    trace.abstained && trace.total_claims === 0
      ? 'abstained'
      : isGoldenQuery
        ? `${trace.supported_claims}/${trace.total_claims} facts`
        : `${trace.supported_claims}/${trace.total_claims}`;

  return (
    <div className="obsidian-subcard p-3.5 sm:p-4 flex flex-col gap-3 min-w-0">
      {/* Trace Header */}
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-white/[0.08] pb-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] uppercase tracking-wider font-medium text-[#71717A]">
              {title}
            </span>
            <span className="text-sm font-semibold text-[#F4F4F5]">
              {ENGINE_LABELS[trace.engine_id]}
            </span>
            <span className="font-mono-code text-[11px] text-[#71717A]">
              {trace.engine_id}
            </span>
          </div>
          {trace.rewritten_query && (
            <div className="mt-1.5 text-[11px] text-[#A1A1AA]">
              Rewritten:{' '}
              <span className="font-mono-code text-[#38BDF8]">{trace.rewritten_query}</span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 flex-wrap tabular-nums text-[11px]">
          <span className="px-2 py-0.5 rounded bg-[#111114] border border-white/[0.08] text-[#A1A1AA]">
            Conf {(trace.top_confidence * 100).toFixed(0)}%
          </span>
          <span
            title={
              isGoldenQuery
                ? 'Share of required facts found in the retrieved text (same metric as the stress-test tables)'
                : 'Extractive claim grounding against retrieved chunks (custom free-text query)'
            }
            className={`px-2 py-0.5 rounded border ${faithBadgeTone}`}
          >
            {isGoldenQuery ? 'Fact coverage' : 'Extractive coverage'}{' '}
            {(trace.faithfulness_score * 100).toFixed(0)}% ({faithDetail})
          </span>
          <span className="px-2 py-0.5 rounded bg-[#111114] border border-white/[0.08] text-[#38BDF8]">
            {trace.latency_ms.toFixed(1)} ms
          </span>
        </div>
      </div>

      {/* Abstention Banner */}
      {trace.abstained && (
        <div className="rounded-lg bg-[#10B981]/10 border border-[#10B981]/30 px-3 py-2 text-xs text-[#6EE7B7] flex items-start gap-2">
          <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-[#10B981]" />
          <div>
            <div className="font-medium text-[#10B981]">CRAG Gate: Abstained</div>
            {trace.abstention_reason && (
              <div className="text-[11px] text-[#A7F3D0]/90 mt-0.5">
                {trace.abstention_reason}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Grounded Answer Summary */}
      <div className="rounded-lg bg-[#09090B] border border-white/[0.07] p-3">
        <div className="text-[10px] uppercase tracking-wider text-[#71717A] mb-1">
          Grounded Answer Summary
        </div>
        <p className="text-xs text-[#E4E4E7] leading-relaxed">{trace.answer_summary}</p>
      </div>

      {/* Graph Hops (for graph_hybrid) */}
      {trace.graph_hops.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#A5B4FC]">
            <GitBranch className="w-3.5 h-3.5" />
            <span>2-Hop Knowledge Graph Traversal ({trace.graph_hops.length} hops)</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {trace.graph_hops.map((hop, idx) => (
              <span
                key={`${hop.doc_id}-${idx}`}
                className="font-mono-code text-[10px] px-2 py-1 rounded-md bg-[#6366F1]/10 border border-[#6366F1]/30 text-[#C7D2FE]"
              >
                {hop.source_entity} —[{hop.relation}]→ {hop.target_entity} ({hop.doc_id})
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Ranked Hits */}
      <div className="space-y-2.5 max-h-[540px] overflow-y-auto obsidian-scroll pr-1">
        {trace.hits.length === 0 ? (
          <div className="py-6 text-center text-xs text-[#71717A]">
            No chunks returned (abstained / empty candidate set).
          </div>
        ) : (
          trace.hits.map((hit) => (
            <HitCard
              key={hit.chunk_id}
              hit={hit}
              isUniqueToThisSide={!otherDocIds.has(hit.doc_id)}
              side={side}
            />
          ))
        )}
      </div>
    </div>
  );
}

interface HitCardProps {
  hit: RankedHit;
  isUniqueToThisSide: boolean;
  side: 'left' | 'right';
}

function HitCard({ hit, isUniqueToThisSide, side }: HitCardProps) {
  const isDeprecated = hit.status === 'deprecated';
  const uniqueBadge = isUniqueToThisSide
    ? side === 'right'
      ? { label: 'Recovered Doc', cls: 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/30' }
      : { label: 'Left Only', cls: 'bg-[#F59E0B]/15 text-[#FCD34D] border-[#F59E0B]/30' }
    : null;

  return (
    <div className="rounded-lg bg-[#111114] border border-white/[0.08] p-3 space-y-2">
      <div className="flex flex-nowrap items-start justify-between gap-3">
        <div className="flex-1 min-w-0 space-y-0.5">
          <div className="flex items-center gap-1.5 flex-wrap min-w-0">
            <span className="font-mono-code text-[11px] font-semibold text-[#F4F4F5] px-1.5 py-0.5 rounded bg-[#18181B] border border-white/[0.08] shrink-0">
              #{hit.rank}
            </span>
            <span className="text-xs font-medium text-[#F4F4F5] truncate max-w-full">
              {hit.doc_title}
            </span>
            <span
              className={`font-mono-code text-[10px] px-1.5 py-0.5 rounded border shrink-0 ${
                isDeprecated
                  ? 'bg-[#F43F5E]/15 border-[#F43F5E]/30 text-[#FDA4AF]'
                  : 'bg-[#10B981]/15 border-[#10B981]/30 text-[#6EE7B7]'
              }`}
            >
              {hit.version} · {hit.status}
            </span>
            {uniqueBadge && (
              <span
                className={`text-[10px] px-1.5 py-0.5 rounded border shrink-0 ${uniqueBadge.cls}`}
              >
                {uniqueBadge.label}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2 flex-wrap text-[11px] text-[#71717A] font-mono-code">
            <span>{hit.chunk_id}</span>
            <span>·</span>
            <span>{hit.service}</span>
            <span>·</span>
            <span className="text-[#A1A1AA]">{hit.section_title}</span>
          </div>
        </div>

        <div className="font-mono-code text-[11px] font-semibold text-[#38BDF8] tabular-nums shrink-0 whitespace-nowrap pt-0.5">
          score {hit.scores.final_score.toFixed(3)}
        </div>
      </div>

      {/* ScoreBreakdown */}
      <div className="flex flex-wrap items-center gap-1.5 text-[10px] tabular-nums font-mono-code text-[#A1A1AA]">
        <span className="px-1.5 py-0.5 rounded bg-[#18181B]">
          dense {hit.scores.dense_score.toFixed(3)}
        </span>
        <span className="px-1.5 py-0.5 rounded bg-[#18181B]">
          bm25 {hit.scores.bm25_score.toFixed(2)}
        </span>
        <span className="px-1.5 py-0.5 rounded bg-[#18181B]">
          rrf {hit.scores.rrf_score.toFixed(4)}
        </span>
        {hit.scores.rerank_score !== 0 && (
          <span className="px-1.5 py-0.5 rounded bg-[#6366F1]/15 text-[#C7D2FE]">
            rerank {hit.scores.rerank_score.toFixed(3)}
          </span>
        )}
        {hit.scores.graph_boost !== 0 && (
          <span className="px-1.5 py-0.5 rounded bg-[#38BDF8]/15 text-[#7DD3FC]">
            graph +{hit.scores.graph_boost.toFixed(3)}
          </span>
        )}
        {hit.scores.version_boost !== 0 && (
          <span className="px-1.5 py-0.5 rounded bg-[#18181B] text-[#E4E4E7]">
            ver {hit.scores.version_boost >= 0 ? '+' : ''}
            {hit.scores.version_boost.toFixed(2)}
          </span>
        )}
      </div>

      {/* Chunk text with highlighted TextSpanCitations */}
      <pre className="font-mono-code text-[11px] leading-relaxed text-[#D4D4D8] whitespace-pre-wrap break-words bg-[#09090B] rounded-md p-2.5 border border-white/[0.06]">
        {renderHighlightedText(hit.text, hit.citations)}
      </pre>

      {/* Passage IDs */}
      {hit.source_passage_ids.length > 0 && (
        <div className="flex items-center gap-1.5 flex-wrap text-[10px]">
          <CheckCircle2 className="w-3 h-3 text-[#71717A]" />
          <span className="text-[#71717A]">Passages:</span>
          {hit.source_passage_ids.map((pid) => (
            <span
              key={pid}
              className="font-mono-code px-1.5 py-0.5 rounded bg-[#18181B] text-[#A1A1AA]"
            >
              {pid}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
