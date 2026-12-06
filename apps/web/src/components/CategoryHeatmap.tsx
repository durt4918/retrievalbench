import { useMemo, useState } from 'react';
import type { CategoryMetric, EngineId, EngineMetrics, QueryCategory } from '../types/contracts';
import { CATEGORY_ORDER, CATEGORY_SHORT_LABELS, ENGINE_ORDER } from '../types/contracts';

interface CategoryHeatmapProps {
  engines: EngineMetrics[];
  loading: boolean;
}

interface HoveredCell {
  engineName: string;
  engineId: EngineId;
  category: QueryCategory;
  metric: CategoryMetric;
  primaryScore: number;
  metricLabel: string;
}

function getHeatmapCellStyle(score: number): { bg: string; border: string; text: string } {
  const pct = score * 100;
  if (pct >= 85) {
    return {
      bg: 'rgba(16, 185, 129, 0.24)',
      border: 'rgba(16, 185, 129, 0.42)',
      text: '#ECFDF5',
    };
  }
  if (pct >= 50) {
    return {
      bg: 'rgba(99, 102, 241, 0.18)',
      border: 'rgba(99, 102, 241, 0.32)',
      text: '#EEF2FF',
    };
  }
  if (pct >= 30) {
    return {
      bg: 'rgba(245, 158, 11, 0.16)',
      border: 'rgba(245, 158, 11, 0.30)',
      text: '#FEF3C7',
    };
  }
  return {
    bg: 'rgba(244, 63, 94, 0.16)',
    border: 'rgba(244, 63, 94, 0.30)',
    text: '#FFE4E6',
  };
}

export function CategoryHeatmap({ engines, loading }: CategoryHeatmapProps) {
  const [hovered, setHovered] = useState<HoveredCell | null>(null);

  const orderedEngines = useMemo(() => {
    const map = new Map(engines.map((e) => [e.engine_id, e]));
    return ENGINE_ORDER.map((id) => map.get(id)).filter((e): e is EngineMetrics => Boolean(e));
  }, [engines]);

  const bestPerCategory = useMemo(() => {
    const winners: Partial<Record<QueryCategory, number>> = {};
    for (const cat of CATEGORY_ORDER) {
      let maxScore = -1;
      for (const eng of orderedEngines) {
        const cm = eng.category_breakdown[cat];
        if (!cm) continue;
        const val = cat === 'unanswerable_abstention' ? cm.abstention_accuracy : cm.recall_at_5;
        if (val > maxScore) maxScore = val;
      }
      winners[cat] = maxScore;
    }
    return winners;
  }, [orderedEngines]);

  return (
    <div className="obsidian-card p-4 sm:p-5 flex flex-col gap-3 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[#F4F4F5] tracking-tight">
            5 × 6 Category Specialization Heatmap
          </h2>
          <p className="text-xs text-[#71717A]">
            Recall@5 on answerable categories and Abstention Accuracy on unanswerable traps.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5 text-[11px] text-[#A1A1AA] tabular-nums">
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#F43F5E]/25 border border-[#F43F5E]/45" />
            &lt;30%
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#F59E0B]/25 border border-[#F59E0B]/45" />
            30–49%
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#6366F1]/25 border border-[#6366F1]/45" />
            50–84%
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#10B981]/30 border border-[#10B981]/55" />
            ≥85%
          </span>
        </div>
      </div>

      {loading && orderedEngines.length === 0 ? (
        <div className="h-56 rounded bg-[#18181B] animate-pulse" />
      ) : orderedEngines.length === 0 ? (
        <div className="py-8 text-center text-xs text-[#71717A]">
          No category breakdown data available.
        </div>
      ) : (
        <>
          <div className="overflow-x-auto lg:overflow-x-visible">
            <table className="w-full border-separate border-spacing-1.5 text-xs">
              <thead>
                <tr>
                  <th className="text-left font-medium text-[#A1A1AA] py-1 pr-2 min-w-[130px]">
                    Engine
                  </th>
                  {CATEGORY_ORDER.map((cat) => (
                    <th
                      key={cat}
                      className="text-center font-medium text-[#A1A1AA] py-1 px-1 font-mono-code text-[11px] whitespace-nowrap"
                    >
                      {CATEGORY_SHORT_LABELS[cat]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {orderedEngines.map((engine) => (
                  <tr key={engine.engine_id}>
                    <td className="py-1 pr-2 align-middle">
                      <div className="font-medium text-[#F4F4F5] whitespace-nowrap">
                        {engine.display_name}
                      </div>
                      <div className="font-mono-code text-[10px] text-[#71717A]">
                        {engine.engine_id}
                      </div>
                    </td>
                    {CATEGORY_ORDER.map((cat) => {
                      const cm = engine.category_breakdown[cat];
                      if (!cm) {
                        return (
                          <td
                            key={cat}
                            className="text-center rounded-md bg-[#18181B]/40 text-[#71717A] py-2.5 px-1.5"
                          >
                            —
                          </td>
                        );
                      }
                      const isAbstention = cat === 'unanswerable_abstention';
                      const score = isAbstention ? cm.abstention_accuracy : cm.recall_at_5;
                      const style = getHeatmapCellStyle(score);
                      const isBest =
                        bestPerCategory[cat] !== undefined &&
                        Math.abs(score - (bestPerCategory[cat] ?? -1)) < 1e-6;

                      return (
                        <td key={cat} className="p-0">
                          <button
                            type="button"
                            onMouseEnter={() =>
                              setHovered({
                                engineName: engine.display_name,
                                engineId: engine.engine_id,
                                category: cat,
                                metric: cm,
                                primaryScore: score,
                                metricLabel: isAbstention ? 'Abstention Acc.' : 'Recall@5',
                              })
                            }
                            onFocus={() =>
                              setHovered({
                                engineName: engine.display_name,
                                engineId: engine.engine_id,
                                category: cat,
                                metric: cm,
                                primaryScore: score,
                                metricLabel: isAbstention ? 'Abstention Acc.' : 'Recall@5',
                              })
                            }
                            onMouseLeave={() => setHovered(null)}
                            style={{
                              backgroundColor: style.bg,
                              borderColor: isBest ? '#10B981' : style.border,
                              color: style.text,
                            }}
                            className={`w-full py-2.5 px-1.5 rounded-md border text-center tabular-nums font-medium transition-transform hover:scale-[1.03] focus:outline-none focus:ring-1 focus:ring-[#38BDF8] cursor-default ${
                              isBest ? 'ring-1 ring-[#10B981]/50' : ''
                            }`}
                          >
                            {(score * 100).toFixed(1)}%
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Interactive Hover Detail Strip (zero layout shift, fixed height) */}
          <div className="obsidian-subcard px-3 py-2 min-h-[42px] flex flex-wrap items-center justify-between gap-2 text-xs">
            {hovered ? (
              <>
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="font-medium text-[#F4F4F5]">{hovered.engineName}</span>
                  <span className="text-[#71717A]">on</span>
                  <span className="font-mono-code text-[#38BDF8]">
                    {CATEGORY_SHORT_LABELS[hovered.category]}
                  </span>
                  <span className="text-[#71717A] tabular-nums">
                    ({hovered.metric.query_count} queries)
                  </span>
                </div>
                <div className="flex items-center gap-3 flex-wrap tabular-nums text-[#A1A1AA]">
                  <span>
                    {hovered.metricLabel}:{' '}
                    <strong className="text-[#F4F4F5]">
                      {(hovered.primaryScore * 100).toFixed(1)}%
                    </strong>
                  </span>
                  <span>
                    MRR@10:{' '}
                    <strong className="text-[#F4F4F5]">
                      {(hovered.metric.mrr_at_10 * 100).toFixed(1)}%
                    </strong>
                  </span>
                  <span>
                    nDCG@10:{' '}
                    <strong className="text-[#F4F4F5]">
                      {(hovered.metric.ndcg_at_10 * 100).toFixed(1)}%
                    </strong>
                  </span>
                  <span>
                    Fact coverage:{' '}
                    <strong className="text-[#10B981]">
                      {(hovered.metric.faithfulness * 100).toFixed(1)}%
                    </strong>
                  </span>
                </div>
              </>
            ) : (
              <span className="text-[#71717A]">
                Hover any heatmap cell to inspect MRR@10, nDCG@10, and category fact coverage.
              </span>
            )}
          </div>
        </>
      )}
    </div>
  );
}
