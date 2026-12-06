import {
  AlertOctagon,
  ArrowUpRight,
  CheckCircle2,
  Filter,
  SearchX,
  Sparkles,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import type {
  AutopsySummary,
  EngineId,
  FailureAutopsyRecord,
  FailureClass,
} from '../types/contracts';
import {
  CATEGORY_SHORT_LABELS,
  ENGINE_LABELS,
  ENGINE_ORDER,
  FAILURE_CLASSES,
} from '../types/contracts';

export type AutopsyFilterMode = 'all' | 'recovered' | 'all_failed';

interface AutopsyExplorerProps {
  autopsy: AutopsySummary | null;
  loading: boolean;
  filterMode: AutopsyFilterMode;
  selectedClass: FailureClass | '';
  onFilterModeChange: (next: AutopsyFilterMode) => void;
  onSelectedClassChange: (next: FailureClass | '') => void;
  onInspectInQueryLab: (queryId: string, left: EngineId, right: EngineId) => void;
}

interface QueryGroup {
  queryId: string;
  queryText: string;
  category: FailureAutopsyRecord['category'];
  records: FailureAutopsyRecord[];
  naiveRecord?: FailureAutopsyRecord;
  recoveredBy: EngineId[];
  allEnginesFailed: boolean;
  isShowcase: boolean;
}

export function AutopsyExplorer({
  autopsy,
  loading,
  filterMode,
  selectedClass,
  onFilterModeChange,
  onSelectedClassChange,
  onInspectInQueryLab,
}: AutopsyExplorerProps) {
  const [selectedQueryId, setSelectedQueryId] = useState<string | null>(null);

  // Strictly initialize default selection to autopsy.default_showcase_query_id
  useEffect(() => {
    if (autopsy?.default_showcase_query_id && !selectedQueryId) {
      setSelectedQueryId(autopsy.default_showcase_query_id);
    }
  }, [autopsy?.default_showcase_query_id, selectedQueryId]);

  const queryGroups = useMemo(() => {
    if (!autopsy) return [];
    const byQuery = new Map<string, FailureAutopsyRecord[]>();

    // Always include showcase_records for default_showcase_query_id when filter is 'all' and no class filter
    if (filterMode === 'all' && !selectedClass && autopsy.showcase_records.length > 0) {
      byQuery.set(autopsy.default_showcase_query_id, [...autopsy.showcase_records]);
    }

    for (const rec of autopsy.records) {
      const existing = byQuery.get(rec.query_id);
      if (existing) {
        if (!existing.some((r) => r.engine_id === rec.engine_id)) {
          existing.push(rec);
        }
      } else {
        byQuery.set(rec.query_id, [rec]);
      }
    }

    const groups: QueryGroup[] = [];
    for (const [queryId, recs] of byQuery.entries()) {
      const sortedRecs = [...recs].sort(
        (a, b) => ENGINE_ORDER.indexOf(a.engine_id) - ENGINE_ORDER.indexOf(b.engine_id),
      );
      const naiveRecord = sortedRecs.find((r) => r.engine_id === 'naive_dense') ?? sortedRecs[0];
      const recoveredSet = new Set<EngineId>();
      for (const r of sortedRecs) {
        for (const eng of r.recovered_by) {
          recoveredSet.add(eng);
        }
        if (r.passed) {
          recoveredSet.add(r.engine_id);
        }
      }
      groups.push({
        queryId,
        queryText: sortedRecs[0].query_text,
        category: sortedRecs[0].category,
        records: sortedRecs,
        naiveRecord,
        recoveredBy: ENGINE_ORDER.filter((e) => recoveredSet.has(e)),
        allEnginesFailed: sortedRecs.some((r) => r.all_engines_failed),
        isShowcase: queryId === autopsy.default_showcase_query_id,
      });
    }

    // Keep default showcase query pinned first when present
    groups.sort((a, b) => {
      if (a.isShowcase && !b.isShowcase) return -1;
      if (!a.isShowcase && b.isShowcase) return 1;
      return a.queryId.localeCompare(b.queryId);
    });

    return groups;
  }, [autopsy, filterMode, selectedClass]);

  const activeGroup = useMemo(() => {
    if (!autopsy) return null;

    if (
      selectedQueryId === autopsy.default_showcase_query_id &&
      autopsy.showcase_records.length > 0
    ) {
      const recs = [...autopsy.showcase_records].sort(
        (a, b) => ENGINE_ORDER.indexOf(a.engine_id) - ENGINE_ORDER.indexOf(b.engine_id),
      );
      const recoveredSet = new Set<EngineId>();
      for (const r of recs) {
        r.recovered_by.forEach((e) => recoveredSet.add(e));
        if (r.passed) recoveredSet.add(r.engine_id);
      }
      return {
        queryId: autopsy.default_showcase_query_id,
        queryText: recs[0].query_text,
        category: recs[0].category,
        records: recs,
        naiveRecord: recs.find((r) => r.engine_id === 'naive_dense') ?? recs[0],
        recoveredBy: ENGINE_ORDER.filter((e) => recoveredSet.has(e)),
        allEnginesFailed: recs.some((r) => r.all_engines_failed),
        isShowcase: true,
      } satisfies QueryGroup;
    }

    const found = queryGroups.find((g) => g.queryId === selectedQueryId);
    if (found) return found;
    return queryGroups[0] ?? null;
  }, [autopsy, selectedQueryId, queryGroups]);

  const totalFailures = useMemo(() => {
    if (!autopsy) return 0;
    return Object.values(autopsy.failure_counts_by_class).reduce((acc, v) => acc + v, 0);
  }, [autopsy]);

  return (
    <section id="autopsy" className="obsidian-card p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#F4F4F5] tracking-tight">
            Automated 7-Class Failure-Mode Autopsy Explorer
          </h2>
          <p className="text-xs text-[#71717A]">
            Deterministic root-cause classification across all {autopsy?.total_evaluations ?? '—'}{' '}
            engine evaluations ({autopsy?.recovered_count ?? '—'} recovered queries,{' '}
            {autopsy?.all_engine_fail_count ?? '—'} all-engine failures).
          </p>
        </div>

        {autopsy && (
          <button
            type="button"
            onClick={() => {
              onFilterModeChange('all');
              onSelectedClassChange('');
              setSelectedQueryId(autopsy.default_showcase_query_id);
            }}
            className="px-2.5 py-1 rounded-md bg-[#10B981]/10 border border-[#10B981]/30 text-[11px] font-medium text-[#10B981] hover:bg-[#10B981]/20 transition-colors inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Sparkles className="w-3 h-3" />
            Showcase Query ({autopsy.default_showcase_query_id})
          </button>
        )}
      </div>

      {/* 7-Class Failure Breakdown Bar */}
      {autopsy && (
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">
          {FAILURE_CLASSES.map((fc) => {
            const count = autopsy.failure_counts_by_class[fc] ?? 0;
            const share = totalFailures > 0 ? (count / totalFailures) * 100 : 0;
            const active = selectedClass === fc;
            return (
              <button
                key={fc}
                type="button"
                onClick={() => onSelectedClassChange(active ? '' : fc)}
                className={`text-left p-2.5 rounded-lg border transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#F43F5E]/15 border-[#F43F5E]/50'
                    : 'bg-[#18181B]/60 border-white/[0.08] hover:border-[#27272A]'
                }`}
              >
                <div className="text-[11px] font-medium text-[#E4E4E7] truncate" title={fc}>
                  {fc}
                </div>
                <div className="mt-1 flex items-baseline justify-between tabular-nums">
                  <span className="text-base font-semibold text-[#F4F4F5]">{count}</span>
                  <span className="text-[10px] text-[#71717A]">{share.toFixed(0)}%</span>
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* Filter Chips */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          <Filter className="w-3.5 h-3.5 text-[#71717A] mr-1" />
          {(
            [
              { id: 'all', label: 'All Autopsies' },
              { id: 'recovered', label: 'Recovered' },
              { id: 'all_failed', label: 'All-Engine Fails' },
            ] as const
          ).map((chip) => {
            const active = filterMode === chip.id;
            return (
              <button
                key={chip.id}
                type="button"
                onClick={() => onFilterModeChange(chip.id)}
                className={`px-3 py-1 rounded-full text-xs font-medium border transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#6366F1]/20 border-[#6366F1]/50 text-[#F4F4F5]'
                    : 'bg-[#18181B] border-white/[0.08] text-[#A1A1AA] hover:text-[#F4F4F5]'
                }`}
              >
                {chip.label}
              </button>
            );
          })}
          {selectedClass && (
            <button
              type="button"
              onClick={() => onSelectedClassChange('')}
              className="px-2.5 py-1 rounded-full text-xs bg-[#F43F5E]/15 border border-[#F43F5E]/30 text-[#FDA4AF] hover:bg-[#F43F5E]/25 cursor-pointer"
            >
              Class: {selectedClass} ×
            </button>
          )}
        </div>
        <span className="text-[11px] text-[#71717A] tabular-nums">
          {queryGroups.length} query case(s) shown
        </span>
      </div>

      {/* Main Split View: Query List + Detailed Autopsy Evidence */}
      {loading && !autopsy ? (
        <div className="h-64 rounded bg-[#18181B] animate-pulse" />
      ) : !autopsy ? (
        <div className="py-8 text-center text-xs text-[#71717A]">
          Autopsy summary unavailable.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Clickable Trace List */}
          <div className="lg:col-span-5 space-y-2 max-h-[520px] overflow-y-auto obsidian-scroll pr-1">
            {queryGroups.length === 0 ? (
              <div className="obsidian-subcard p-6 text-center text-xs text-[#71717A] flex flex-col items-center gap-2">
                <SearchX className="w-5 h-5 text-[#71717A]" />
                <span>No autopsy records match the active filter.</span>
              </div>
            ) : (
              queryGroups.map((group) => {
                const isSelected = activeGroup?.queryId === group.queryId;
                const naiveClass = group.naiveRecord?.failure_class;
                return (
                  <button
                    key={group.queryId}
                    type="button"
                    onClick={() => setSelectedQueryId(group.queryId)}
                    className={`w-full text-left p-3 rounded-lg border transition-colors cursor-pointer space-y-1.5 ${
                      isSelected
                        ? 'bg-[#18181B] border-[#6366F1]/60'
                        : 'bg-[#111114] border-white/[0.08] hover:border-[#27272A]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-mono-code text-[11px] font-semibold text-[#F4F4F5]">
                          {group.queryId}
                        </span>
                        <span className="font-mono-code text-[10px] text-[#38BDF8]">
                          {CATEGORY_SHORT_LABELS[group.category]}
                        </span>
                        {group.isShowcase && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#10B981]/15 border border-[#10B981]/30 text-[#10B981]">
                            Showcase
                          </span>
                        )}
                      </div>
                      {group.allEnginesFailed ? (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#F43F5E]/15 border border-[#F43F5E]/30 text-[#FDA4AF]">
                          All-Engine Fail
                        </span>
                      ) : group.recoveredBy.length > 0 ? (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#10B981]/15 border border-[#10B981]/30 text-[#10B981]">
                          Recovered ({group.recoveredBy.length})
                        </span>
                      ) : null}
                    </div>

                    <p className="text-xs text-[#D4D4D8] line-clamp-2">{group.queryText}</p>

                    {naiveClass && (
                      <div className="text-[10px] font-mono-code text-[#FCD34D]">
                        {group.naiveRecord?.engine_id}: {naiveClass}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>

          {/* Right: Detailed Autopsy Panel */}
          <div className="lg:col-span-7">
            {activeGroup ? (
              <AutopsyDetailPanel
                group={activeGroup}
                onInspectInQueryLab={onInspectInQueryLab}
              />
            ) : (
              <div className="obsidian-subcard p-8 text-center text-xs text-[#71717A]">
                Select a query case to inspect root-cause evidence.
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

interface AutopsyDetailPanelProps {
  group: QueryGroup;
  onInspectInQueryLab: (queryId: string, left: EngineId, right: EngineId) => void;
}

function AutopsyDetailPanel({ group, onInspectInQueryLab }: AutopsyDetailPanelProps) {
  const winningEngine: EngineId =
    group.recoveredBy.find((e) => e !== 'naive_dense') ?? 'rerank_corrective';
  const failedRecords = group.records.filter((r) => !r.passed);
  const passedRecords = group.records.filter((r) => r.passed);
  const primaryFailure = group.naiveRecord && !group.naiveRecord.passed
    ? group.naiveRecord
    : failedRecords[0];

  return (
    <div className="obsidian-subcard p-4 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-3">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-mono-code text-xs font-semibold text-[#F4F4F5] px-2 py-0.5 rounded bg-[#111114] border border-white/[0.08]">
              {group.queryId}
            </span>
            <span className="font-mono-code text-xs text-[#38BDF8]">
              {CATEGORY_SHORT_LABELS[group.category]}
            </span>
            {group.allEnginesFailed ? (
              <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-[#F43F5E]/15 border border-[#F43F5E]/30 text-[#FDA4AF]">
                <AlertOctagon className="w-3 h-3" />
                All 5 Engines Failed
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-[#10B981]/15 border border-[#10B981]/30 text-[#10B981]">
                <CheckCircle2 className="w-3 h-3" />
                Recovered by {group.recoveredBy.map((e) => ENGINE_LABELS[e]).join(', ')}
              </span>
            )}
          </div>
          <p className="text-sm font-medium text-[#F4F4F5] leading-snug">{group.queryText}</p>
        </div>

        <button
          type="button"
          onClick={() => onInspectInQueryLab(group.queryId, 'naive_dense', winningEngine)}
          className="px-3 py-1.5 rounded-lg bg-[#6366F1]/15 hover:bg-[#6366F1]/25 border border-[#6366F1]/40 text-xs font-medium text-[#C7D2FE] inline-flex items-center gap-1.5 transition-colors cursor-pointer shrink-0"
        >
          <span>Inspect in Query Lab</span>
          <ArrowUpRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Per-Engine Pass/Fail Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
        {group.records.map((rec) => (
          <div
            key={rec.autopsy_id}
            className={`p-2 rounded-md border text-[11px] ${
              rec.passed
                ? 'bg-[#10B981]/10 border-[#10B981]/30'
                : 'bg-[#F43F5E]/10 border-[#F43F5E]/30'
            }`}
          >
            <div className="font-medium text-[#F4F4F5] truncate">
              {ENGINE_LABELS[rec.engine_id]}
            </div>
            <div
              className={`mt-0.5 font-mono-code text-[10px] truncate ${
                rec.passed ? 'text-[#10B981]' : 'text-[#FDA4AF]'
              }`}
            >
              {rec.passed ? 'PASS' : rec.failure_class ?? 'FAIL'}
            </div>
          </div>
        ))}
      </div>

      {/* Naive vs Winning Trace Comparison */}
      {primaryFailure && (
        <div className="space-y-3">
          <div className="rounded-lg bg-[#111114] border border-white/[0.08] p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="text-xs font-semibold text-[#F4F4F5]">
                Root Cause ({ENGINE_LABELS[primaryFailure.engine_id]})
              </span>
              {primaryFailure.failure_class && (
                <span className="font-mono-code text-[11px] px-2 py-0.5 rounded bg-[#F43F5E]/15 border border-[#F43F5E]/30 text-[#FDA4AF]">
                  {primaryFailure.failure_class}
                </span>
              )}
            </div>
            <p className="text-xs text-[#D4D4D8] leading-relaxed">
              {primaryFailure.root_cause_summary}
            </p>
            {(primaryFailure.naive_trace_summary || primaryFailure.winning_trace_summary) && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1 text-[11px]">
                {primaryFailure.naive_trace_summary && (
                  <div className="p-2 rounded bg-[#09090B] border border-[#F43F5E]/25 text-[#FCA5A5]">
                    <div className="text-[10px] uppercase tracking-wider text-[#F43F5E] mb-0.5">
                      Failed Trace
                    </div>
                    {primaryFailure.naive_trace_summary}
                  </div>
                )}
                {primaryFailure.winning_trace_summary && (
                  <div className="p-2 rounded bg-[#09090B] border border-[#10B981]/25 text-[#A7F3D0]">
                    <div className="text-[10px] uppercase tracking-wider text-[#10B981] mb-0.5">
                      Winning Recovery
                    </div>
                    {primaryFailure.winning_trace_summary}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Evidence Excerpts */}
          {primaryFailure.evidence.length > 0 && (
            <div className="space-y-2">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA]">
                Autopsy Evidence Spans
              </div>
              {primaryFailure.evidence.map((ev, idx) => (
                <div
                  key={idx}
                  className="rounded-lg bg-[#09090B] border border-white/[0.08] p-2.5 space-y-1.5"
                >
                  <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono-code text-[#38BDF8]">
                    {ev.doc_id && <span>doc:{ev.doc_id}</span>}
                    {ev.passage_id && <span>passage:{ev.passage_id}</span>}
                    {ev.chunk_id && <span>chunk:{ev.chunk_id}</span>}
                  </div>
                  <div className="text-xs text-[#E4E4E7]">{ev.detail}</div>
                  {ev.excerpt && (
                    <pre className="font-mono-code text-[11px] text-[#A1A1AA] whitespace-pre-wrap break-words bg-[#111114] p-2 rounded border border-white/[0.05]">
                      {ev.excerpt}
                    </pre>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Passed Engine Note if all passed or partial */}
      {!primaryFailure && passedRecords.length > 0 && (
        <div className="rounded-lg bg-[#10B981]/10 border border-[#10B981]/30 p-3 text-xs text-[#A7F3D0]">
          {passedRecords[0].root_cause_summary}
        </div>
      )}
    </div>
  );
}
