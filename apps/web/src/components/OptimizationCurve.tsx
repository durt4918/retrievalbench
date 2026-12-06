import { AlertCircle, CheckCircle2, TrendingUp } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { OptimizationHistory, OptimizationIteration } from '../types/contracts';

interface OptimizationCurveProps {
  history: OptimizationHistory | null;
  loading: boolean;
}

interface SeriesConfig {
  key: 'mean_recall_at_5' | 'mean_ndcg_at_10' | 'mean_faithfulness' | 'abstention_precision';
  label: string;
  color: string;
}

const PCT_SERIES: SeriesConfig[] = [
  { key: 'mean_recall_at_5', label: 'Recall@5', color: '#38BDF8' },
  { key: 'mean_ndcg_at_10', label: 'nDCG@10', color: '#6366F1' },
  { key: 'mean_faithfulness', label: 'Fact coverage', color: '#10B981' },
  { key: 'abstention_precision', label: 'Abstention Prec.', color: '#F59E0B' },
];

export function OptimizationCurve({ history, loading }: OptimizationCurveProps) {
  const iterations = history?.iterations ?? [];
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const activeIdx =
    hoveredIdx !== null
      ? hoveredIdx
      : iterations.length > 0
        ? iterations.length - 1
        : null;

  const activeIteration: OptimizationIteration | null =
    activeIdx !== null && iterations[activeIdx] ? iterations[activeIdx] : null;

  const firstVer = iterations[0]?.version ?? 'v0';
  const lastVer = iterations[iterations.length - 1]?.version ?? 'v4';
  const transitionLabel = `${firstVer}\u00A0→\u00A0${lastVer}`;

  // Objective score domain on secondary right Y-axis
  const objDomain = useMemo(() => {
    if (iterations.length === 0) return { min: -30, max: 30 };
    const vals = iterations.map((i) => i.objective_score);
    const minVal = Math.min(0, ...vals);
    const maxVal = Math.max(0, ...vals);
    const pad = Math.max(4, (maxVal - minVal) * 0.15);
    return {
      min: Math.floor(minVal - pad),
      max: Math.ceil(maxVal + pad),
    };
  }, [iterations]);

  // SVG layout constants
  const width = 760;
  const height = 270;
  const padLeft = 48;
  const padRight = 54;
  const padTop = 22;
  const padBottom = 34;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xAt = (idx: number) => {
    if (iterations.length <= 1) return padLeft + plotW / 2;
    return padLeft + (idx / (iterations.length - 1)) * plotW;
  };

  // Strictly capped at [0, 100]% — NEVER exceeds 100%
  const yPctAt = (rawRatio: number) => {
    const pct = Math.min(100, Math.max(0, rawRatio * 100));
    return padTop + plotH - (pct / 100) * plotH;
  };

  const yObjAt = (score: number) => {
    const span = Math.max(1e-6, objDomain.max - objDomain.min);
    const norm = Math.min(1, Math.max(0, (score - objDomain.min) / span));
    return padTop + plotH - norm * plotH;
  };

  const pctTicks = [0, 25, 50, 75, 100];

  return (
    <section id="optimization" className="obsidian-card p-4 sm:p-5 space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-sm font-semibold text-[#F4F4F5] tracking-tight">
              <span className="whitespace-nowrap">{transitionLabel}</span> Retrieval Optimization Trajectory
            </h2>
            {history?.best_version && (
              <span className="font-mono-code text-[11px] px-2 py-0.5 rounded bg-[#10B981]/15 border border-[#10B981]/30 text-[#10B981]">
                Best: {history.best_version}
              </span>
            )}
          </div>
          <p className="text-xs text-[#71717A]">
            5-engine sweep across chunk boundaries, RRF k, contextual headers, cross-feature reranking, and CRAG abstention calibration.
          </p>
        </div>

        {/* Chart Legend */}
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#A1A1AA]">
          {PCT_SERIES.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 rounded-full" style={{ backgroundColor: s.color }} />
              {s.label}
            </span>
          ))}
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-0.5 border-t border-dashed border-[#E4E4E7]" />
            Objective Score
          </span>
        </div>
      </div>

      {loading && iterations.length === 0 ? (
        <div className="h-64 rounded bg-[#18181B] animate-pulse" />
      ) : iterations.length === 0 ? (
        <div className="py-8 text-center text-xs text-[#71717A]">
          No optimization history available.
        </div>
      ) : (
        <>
          {/* Interactive Hover Readout Bar (Zero Overlapping Chart Labels) */}
          {activeIteration && (
            <div className="obsidian-subcard px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="font-mono-code font-semibold text-[#F4F4F5]">
                  {activeIteration.version}
                </span>
                <span className="text-[#A1A1AA]">{activeIteration.label}</span>
                <ObjectivePill iteration={activeIteration} />
              </div>
              <div className="flex flex-wrap items-center gap-3.5 tabular-nums text-[11px]">
                <span className="text-[#38BDF8]">
                  Recall@5: {(activeIteration.mean_recall_at_5 * 100).toFixed(1)}%
                </span>
                <span className="text-[#A5B4FC]">
                  nDCG@10: {(activeIteration.mean_ndcg_at_10 * 100).toFixed(1)}%
                </span>
                <span className="text-[#10B981]">
                  Fact coverage: {(activeIteration.mean_faithfulness * 100).toFixed(1)}%
                </span>
                <span className="text-[#F59E0B]">
                  Abstain Prec.: {(activeIteration.abstention_precision * 100).toFixed(1)}%
                </span>
                <span className="text-[#E4E4E7]">
                  Obj: {activeIteration.objective_score >= 0 ? '+' : ''}
                  {activeIteration.objective_score.toFixed(2)}
                </span>
              </div>
            </div>
          )}

          {/* Custom SVG Chart (0..100% strictly capped left Y-axis) */}
          <div className="w-full">
            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="w-full h-auto max-h-[300px] select-none overflow-visible"
              role="img"
              aria-label="Optimization trajectory chart across v0 to v4"
            >
              {/* Horizontal percentage grid lines (0%, 25%, 50%, 75%, 100%) */}
              {pctTicks.map((tick) => {
                const y = padTop + plotH - (tick / 100) * plotH;
                return (
                  <g key={tick}>
                    <line
                      x1={padLeft}
                      y1={y}
                      x2={padLeft + plotW}
                      y2={y}
                      stroke="rgba(255,255,255,0.07)"
                      strokeWidth={1}
                    />
                    <text
                      x={padLeft - 8}
                      y={y + 3.5}
                      textAnchor="end"
                      fill="#71717A"
                      fontSize="10"
                      className="tabular-nums font-mono-code"
                    >
                      {tick}%
                    </text>
                  </g>
                );
              })}

              {/* Secondary Right Axis (Objective Score) */}
              {[objDomain.min, 0, objDomain.max].map((val, i) => {
                const y = yObjAt(val);
                return (
                  <g key={`obj-${i}`}>
                    {val === 0 && (
                      <line
                        x1={padLeft}
                        y1={y}
                        x2={padLeft + plotW}
                        y2={y}
                        stroke="rgba(255,255,255,0.18)"
                        strokeDasharray="3 3"
                        strokeWidth={1}
                      />
                    )}
                    <text
                      x={padLeft + plotW + 8}
                      y={y + 3.5}
                      textAnchor="start"
                      fill="#A1A1AA"
                      fontSize="10"
                      className="tabular-nums font-mono-code"
                    >
                      {val > 0 ? `+${val}` : val}
                    </text>
                  </g>
                );
              })}

              {/* Active vertical crosshair */}
              {activeIdx !== null && (
                <line
                  x1={xAt(activeIdx)}
                  y1={padTop}
                  x2={xAt(activeIdx)}
                  y2={padTop + plotH}
                  stroke="rgba(255,255,255,0.16)"
                  strokeWidth={1}
                />
              )}

              {/* Objective Score secondary dashed polyline */}
              <polyline
                fill="none"
                stroke="#E4E4E7"
                strokeWidth={1.75}
                strokeDasharray="5 4"
                strokeOpacity={0.75}
                points={iterations
                  .map((it, i) => `${xAt(i).toFixed(1)},${yObjAt(it.objective_score).toFixed(1)}`)
                  .join(' ')}
              />

              {/* Percentage metric lines */}
              {PCT_SERIES.map((series) => {
                const pts = iterations
                  .map((it, i) => `${xAt(i).toFixed(1)},${yPctAt(it[series.key]).toFixed(1)}`)
                  .join(' ');
                return (
                  <g key={series.key}>
                    <polyline
                      fill="none"
                      stroke={series.color}
                      strokeWidth={2.2}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={pts}
                    />
                    {iterations.map((it, i) => {
                      const cx = xAt(i);
                      const cy = yPctAt(it[series.key]);
                      const isActive = activeIdx === i;
                      return (
                        <circle
                          key={`${series.key}-${it.version}`}
                          cx={cx}
                          cy={cy}
                          r={isActive ? 4.5 : 3}
                          fill={series.color}
                          stroke="#09090B"
                          strokeWidth={1.5}
                        />
                      );
                    })}
                  </g>
                );
              })}

              {/* Objective score markers */}
              {iterations.map((it, i) => {
                const cx = xAt(i);
                const cy = yObjAt(it.objective_score);
                const isFeasiblePositive = it.feasible && it.objective_score > 0;
                return (
                  <rect
                    key={`obj-pt-${it.version}`}
                    x={cx - 3.5}
                    y={cy - 3.5}
                    width={7}
                    height={7}
                    rx={1.5}
                    fill={isFeasiblePositive ? '#10B981' : '#F43F5E'}
                    stroke="#09090B"
                    strokeWidth={1.2}
                  />
                );
              })}

              {/* X-axis version ticks + invisible wide hover columns */}
              {iterations.map((it, i) => {
                const cx = xAt(i);
                const colWidth = iterations.length > 1 ? plotW / (iterations.length - 1) : plotW;
                return (
                  <g key={`x-${it.version}`}>
                    <text
                      x={cx}
                      y={height - 10}
                      textAnchor="middle"
                      fill={activeIdx === i ? '#F4F4F5' : '#A1A1AA'}
                      fontSize="11"
                      fontWeight={activeIdx === i ? 600 : 400}
                      className="font-mono-code"
                    >
                      {it.version}
                    </text>
                    <rect
                      x={cx - colWidth / 2}
                      y={padTop}
                      width={colWidth}
                      height={plotH + 24}
                      fill="transparent"
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredIdx(i)}
                      onFocus={() => setHoveredIdx(i)}
                      onMouseLeave={() => setHoveredIdx(null)}
                    />
                  </g>
                );
              })}
            </svg>
          </div>

          {/* v0 -> v4 Iteration Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-3">
            {iterations.map((it, idx) => {
              const isSelected = activeIdx === idx;
              return (
                <div
                  key={it.version}
                  onMouseEnter={() => setHoveredIdx(idx)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  className={`obsidian-subcard p-3.5 flex flex-col justify-between gap-2.5 transition-colors ${
                    isSelected ? 'border-[#6366F1]/50 bg-[#18181B]/90' : ''
                  }`}
                >
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono-code text-xs font-semibold text-[#F4F4F5]">
                        {it.version}
                      </span>
                      <ObjectivePill iteration={it} />
                    </div>
                    <div className="text-xs font-medium text-[#F4F4F5]">{it.label}</div>
                    <p className="text-[11px] text-[#A1A1AA] leading-relaxed">{it.hypothesis}</p>
                  </div>

                  <div className="space-y-2 pt-2 border-t border-white/[0.06]">
                    <div className="grid grid-cols-2 gap-1.5 text-[11px] tabular-nums">
                      <div className="text-[#A1A1AA]">
                        Recall@5:{' '}
                        <span className="text-[#F4F4F5] font-medium">
                          {(it.mean_recall_at_5 * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="text-[#A1A1AA]">
                        Abstain:{' '}
                        <span className="text-[#F4F4F5] font-medium">
                          {(it.abstention_precision * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="text-[#A1A1AA]">
                        p95:{' '}
                        <span className="text-[#F4F4F5] font-medium">
                          {it.p95_latency_ms.toFixed(1)} ms
                        </span>
                      </div>
                      <div className="text-[#A1A1AA] inline-flex items-center gap-1">
                        <TrendingUp className="w-3 h-3 text-[#38BDF8]" />
                        <span className="text-[#38BDF8] font-medium">
                          {it.delta_vs_prev >= 0 ? '+' : ''}
                          {it.delta_vs_prev.toFixed(1)}
                        </span>
                      </div>
                    </div>

                    <div className="font-mono-code text-[10px] text-[#71717A] flex flex-wrap gap-1">
                      <span className="px-1.5 py-0.5 rounded bg-[#09090B]">
                        chunk={it.config.naive_chunk_chars}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-[#09090B]">
                        k={it.config.rrf_k}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-[#09090B]">
                        abstain={it.config.abstention_threshold.toFixed(2)}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-[#09090B]">
                        graph={it.config.graph_hop_boost.toFixed(2)}
                      </span>
                    </div>

                    {it.constraint_violations.length > 0 && (
                      <div className="text-[10px] text-[#FDA4AF] bg-[#F43F5E]/10 border border-[#F43F5E]/25 rounded px-2 py-1">
                        {it.constraint_violations.join(' · ')}
                      </div>
                    )}

                    <div className="text-[11px] text-[#D4D4D8] leading-snug">
                      {formatCardFinding(it)}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}

function formatCardFinding(iteration: OptimizationIteration): string {
  if (iteration.constraint_violations.length === 0) {
    return iteration.key_finding;
  }
  return iteration.key_finding.replace(
    /^Infeasible\s*\(\d+\s*violation\(s\):\s*.*?\):\s*/i,
    '',
  );
}

function ObjectivePill({ iteration }: { iteration: OptimizationIteration }) {
  // Emerald strictly for feasible === true && objective_score > 0;
  // Muted rose/amber for infeasible or non-positive objective_score.
  const isFeasiblePositive = iteration.feasible && iteration.objective_score > 0;
  const isBorderlineInfeasible = !iteration.feasible && iteration.objective_score > 0;

  if (isFeasiblePositive) {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium tabular-nums bg-[#10B981]/15 border border-[#10B981]/35 text-[#10B981]">
        <CheckCircle2 className="w-3 h-3" />
        +{iteration.objective_score.toFixed(1)} · Feasible
      </span>
    );
  }

  if (isBorderlineInfeasible) {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium tabular-nums bg-[#F59E0B]/15 border border-[#F59E0B]/35 text-[#FCD34D]">
        <AlertCircle className="w-3 h-3" />
        +{iteration.objective_score.toFixed(1)} · Infeasible
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium tabular-nums bg-[#F43F5E]/15 border border-[#F43F5E]/35 text-[#FDA4AF]">
      <AlertCircle className="w-3 h-3" />
      {iteration.objective_score.toFixed(1)} · Infeasible
    </span>
  );
}
