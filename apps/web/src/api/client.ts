import type {
  AutopsySummary,
  CompareResponse,
  CorpusStats,
  EngineId,
  FailureClass,
  GoldenQuery,
  HealthResponse,
  LeaderboardResponse,
  OptimizationHistory,
  QueryRunRequest,
  QueryRunResponse,
} from '../types/contracts';
import type { RealSummary } from '../components/PublicResults';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(`HTTP ${status}: ${detail}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let detail = response.statusText || 'Request failed';
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail;
      }
    } catch {
      // keep statusText
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health', { signal });
}

export function fetchLeaderboard(signal?: AbortSignal): Promise<LeaderboardResponse> {
  return requestJson<LeaderboardResponse>('/api/leaderboard', { signal });
}

export function fetchCorpusStats(signal?: AbortSignal): Promise<CorpusStats> {
  return requestJson<CorpusStats>('/api/corpus/stats', { signal });
}

export function fetchOptimizationHistory(signal?: AbortSignal): Promise<OptimizationHistory> {
  return requestJson<OptimizationHistory>('/api/optimization/history', { signal });
}

export interface AutopsyQueryParams {
  filter?: 'all' | 'recovered' | 'all_failed';
  engine?: EngineId | '';
  failure_class?: FailureClass | '';
  limit?: number;
}

export function fetchAutopsy(
  params: AutopsyQueryParams = {},
  signal?: AbortSignal,
): Promise<AutopsySummary> {
  const search = new URLSearchParams();
  if (params.filter) search.set('filter', params.filter);
  if (params.engine) search.set('engine', params.engine);
  if (params.failure_class) search.set('failure_class', params.failure_class);
  if (params.limit !== undefined) search.set('limit', String(params.limit));
  const qs = search.toString();
  return requestJson<AutopsySummary>(`/api/autopsy${qs ? `?${qs}` : ''}`, { signal });
}

export async function fetchPresets(signal?: AbortSignal): Promise<GoldenQuery[]> {
  const raw = await requestJson<GoldenQuery[] | { presets?: GoldenQuery[]; items?: GoldenQuery[] }>(
    '/api/presets',
    { signal },
  );
  if (Array.isArray(raw)) {
    return raw;
  }
  return raw.presets ?? raw.items ?? [];
}

export function fetchCompare(
  params: {
    query_id?: string;
    q?: string;
    left: EngineId;
    right: EngineId;
  },
  signal?: AbortSignal,
): Promise<CompareResponse> {
  const search = new URLSearchParams();
  if (params.query_id) search.set('query_id', params.query_id);
  if (params.q) search.set('q', params.q);
  search.set('left', params.left);
  search.set('right', params.right);
  return requestJson<CompareResponse>(`/api/compare?${search.toString()}`, { signal });
}

export function runQuery(
  payload: QueryRunRequest,
  signal?: AbortSignal,
): Promise<QueryRunResponse> {
  return requestJson<QueryRunResponse>('/api/query/run', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  });
}

export function fetchRealSummary(signal?: AbortSignal): Promise<RealSummary> {
  return requestJson<RealSummary>('/api/real/summary', { signal });
}
