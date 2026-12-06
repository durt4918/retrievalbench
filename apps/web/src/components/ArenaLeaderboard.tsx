import { ArrowDown, ArrowUp, ArrowUpDown, Trophy } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { EngineId, EngineMetrics } from '../types/contracts';

type SortKey =
  | 'recall_at_5'
  | 'mrr_at_10'
  | 'ndcg_at_10'
  | 'context_precision'
  | 'faithfulness'
  | 'p95_latency_ms'
  | 'est_cost_per_1k_queries_usd';

interface ArenaLeaderboardProps {
  engines: EngineMetrics[];
  topEngineId?: EngineId;
  loading: boolean;
}

interface ColumnDef {
  key: SortKey;
  label: string;
  lowerIsBetter?: boolean;
  format: (m: EngineMetrics) => string;
}

const COLUMNS: ColumnDef[] = [
  { key: 'recall_at_5', label: 'Recall@5', format: (m) => `${(m.recall_at_5 * 100).toFixed(1)}%` },
  { key: 'mrr_at_10', label: 'MRR@10', format: (m) => `${(m.mrr_at_10 * 100).toFixed(1)}%` },
  { key: 'ndcg_at_10', label: 'nDCG@10', format: (m) => `${(m.ndcg_at_10 * 100).toFixed(1)}%` },
  {
    key: 'context_precision',
    label: 'Context Prec.',
    format: (m) => `${(m.context_precision * 100).toFixed(1)}%`,
  },
  {
    key: 'faithfulness',
    label: 'Fact coverage',
    format: (m) => `${(m.faithfulness * 100).toFixed(1)}%`,
  },
  {
    key: 'p95_latency_ms',
    label: 'p95 Latency',
    lowerIsBetter: true,
    format: (m) => `${m.p95_latency_ms.toFixed(1)} ms`,
  },
  {
    key: 'est_cost_per_1k_queries_usd',
    label: 'Est. Cost / 1k',
    lowerIsBetter: true,
    format: (m) => `$${m.est_cost_per_1k_queries_usd.toFixed(2)}`,
  },
];

export function ArenaLeaderboard({ engines, topEngineId, loading }: ArenaLeaderboardProps) {
  const [sortKey, setSortKey] = useState<SortKey>('recall_at_5');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');

  const bestByCol = useMemo(() => {
    const result: Partial<Record<SortKey, number>> = {};
    if (engines.length === 0) return result;
    for (const col of COLUMNS) {
      const vals = engines.map((e) => e[col.key]);
      result[col.key] = col.lowerIsBetter ? Math.min(...vals) : Math.max(...vals);
    }
    return result;
  }, [engines]);

  const sorted = useMemo(() => {
    const copy = [...engines];
    copy.sort((a, b) => {
      const diff = a[sortKey] - b[sortKey];
      if (Math.abs(diff) < 1e-9) {
        return b.faithfulness - a.faithfulness;
      }
      return sortDir === 'asc' ? diff : -diff;
    });
    return copy;
  }, [engines, sortKey, sortDir]);

  function handleSort(key: SortKey, lowerIsBetter?: boolean) {
    if (sortKey === key) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortKey(key);
      setSortDir(lowerIsBetter ? 'asc' : 'desc');
    }
  }

  return (
    <div className="obsidian-card p-4 sm:p-5 flex flex-col gap-3 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[#F4F4F5] tracking-tight">
            5-Engine Arena Leaderboard
          </h2>
          <p className="text-xs text-[#71717A]">
            Full 300-query evaluation across IR relevance, fact coverage, latency, and cost.
          </p>
        </div>
        <span className="text-[11px] text-[#71717A] tabular-nums">
          Click any metric header to sort
        </span>
      </div>

      {loading && engines.length === 0 ? (
        <div className="space-y-2 py-4">
          {Array.from({ length: 5 }).map((_, idx) => (
            <div key={idx} className="h-10 rounded bg-[#18181B] animate-pulse" />
          ))}
        </div>
      ) : engines.length === 0 ? (
        <div className="py-8 text-center text-xs text-[#71717A]">
          No leaderboard metrics available.
        </div>
      ) : (
        <div className="overflow-x-auto lg:overflow-x-visible">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#A1A1AA]">
                <th className="py-2.5 pr-3 font-medium">Engine</th>
                {COLUMNS.map((col) => {
                  const active = sortKey === col.key;
                  return (
                    <th key={col.key} className="py-2.5 px-2 font-medium text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => handleSort(col.key, col.lowerIsBetter)}
                        className={`inline-flex items-center justify-end gap-1 hover:text-[#F4F4F5] transition-colors cursor-pointer ${
                          active ? 'text-[#F4F4F5]' : 'text-[#A1A1AA]'
                        }`}
                      >
                        <span>{col.label}</span>
                        {active ? (
                          sortDir === 'desc' ? (
                            <ArrowDown className="w-3 h-3 text-[#6366F1]" />
                          ) : (
                            <ArrowUp className="w-3 h-3 text-[#6366F1]" />
                          )
                        ) : (
                          <ArrowUpDown className="w-3 h-3 opacity-40" />
                        )}
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {sorted.map((engine) => {
                const isTop = engine.engine_id === topEngineId;
                return (
                  <tr
                    key={engine.engine_id}
                    className={`hover:bg-[#18181B]/70 transition-colors ${
                      isTop ? 'bg-[#10B981]/[0.04]' : ''
                    }`}
                  >
                    <td className="py-2.5 pr-3">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-[#F4F4F5] whitespace-nowrap">
                          {engine.display_name}
                        </span>
                        {isTop && (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#10B981]/15 border border-[#10B981]/30 text-[10px] font-medium text-[#10B981]">
                            <Trophy className="w-2.5 h-2.5" />
                            Top
                          </span>
                        )}
                      </div>
                      <div className="font-mono-code text-[11px] text-[#71717A]">
                        {engine.engine_id}
                      </div>
                    </td>
                    {COLUMNS.map((col) => {
                      const raw = engine[col.key];
                      const best = bestByCol[col.key];
                      const isBest = best !== undefined && Math.abs(raw - best) < 1e-6;
                      return (
                        <td
                          key={col.key}
                          className={`py-2.5 px-2 text-right tabular-nums whitespace-nowrap ${
                            isBest
                              ? col.lowerIsBetter
                                ? 'text-[#38BDF8] font-semibold'
                                : 'text-[#10B981] font-semibold'
                              : 'text-[#D4D4D8]'
                          }`}
                        >
                          {col.format(engine)}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
