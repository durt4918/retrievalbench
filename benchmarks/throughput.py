"""Async throughput, latency, and RSS memory benchmark across all 5 RetrievalBench engines."""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from packages.contracts.schemas import EngineId, GoldenQuery, RuntimeMode  # noqa: E402
from packages.corpus import load_dataset  # noqa: E402
from packages.engines.base import BaseRetrievalEngine  # noqa: E402
from packages.engines.factory import build_all_engines, default_tuning_config  # noqa: E402

MAX_RSS_MB = 512.0


def get_rss_mb() -> float:
    """Return process peak RSS in MiB, normalizing macOS bytes vs Linux KiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def _select_benchmark_queries(queries: list[GoldenQuery], sample_size: int) -> list[GoldenQuery]:
    """Deterministically select a balanced sample across the 300-query suite."""
    if sample_size >= len(queries):
        return list(queries)
    indices = np.linspace(0, len(queries) - 1, num=sample_size, dtype=int)
    return [queries[int(idx)] for idx in indices]


async def _run_sequential(
    engine: BaseRetrievalEngine,
    queries: list[GoldenQuery],
    top_k: int,
) -> dict[str, float]:
    latencies_ms: list[float] = []
    wall_start = time.perf_counter()
    for query in queries:
        t0 = time.perf_counter()
        await engine.retrieve(query.text, top_k=top_k, mode=RuntimeMode.REPLAY)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = max(time.perf_counter() - wall_start, 1e-9)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "queries": float(len(queries)),
        "total_s": round(total_s, 4),
        "qps": round(len(queries) / total_s, 2),
        "avg_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


async def _run_concurrent(
    engine: BaseRetrievalEngine,
    queries: list[GoldenQuery],
    top_k: int,
    concurrency: int,
) -> dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)

    async def _one(q: GoldenQuery) -> float:
        async with semaphore:
            t0 = time.perf_counter()
            await engine.retrieve(q.text, top_k=top_k, mode=RuntimeMode.REPLAY)
            return (time.perf_counter() - t0) * 1000.0

    wall_start = time.perf_counter()
    latencies_ms = await asyncio.gather(*(_one(q) for q in queries))
    total_s = max(time.perf_counter() - wall_start, 1e-9)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "queries": float(len(queries)),
        "concurrency": float(concurrency),
        "total_s": round(total_s, 4),
        "qps": round(len(queries) / total_s, 2),
        "avg_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


async def run_benchmark(
    num_queries: int = 100,
    concurrency: int = 8,
    top_k: int = 5,
) -> dict[str, Any]:
    """Execute sequential and concurrent throughput benchmarks for all 5 engines."""
    rss_before_mb = get_rss_mb()

    t_data_start = time.perf_counter()
    documents, all_queries = load_dataset()
    sample_queries = _select_benchmark_queries(all_queries, num_queries)
    data_load_s = time.perf_counter() - t_data_start

    t_build_start = time.perf_counter()
    config = default_tuning_config()
    engines = build_all_engines(documents, config)
    index_build_s = time.perf_counter() - t_build_start
    rss_after_index_mb = get_rss_mb()

    # Warm up each engine once so lazy caches/buffers are settled before timing.
    warmup_query = sample_queries[0].text
    for engine_id in EngineId:
        await engines[engine_id].retrieve(warmup_query, top_k=top_k, mode=RuntimeMode.REPLAY)

    engine_results: dict[str, Any] = {}
    for engine_id in EngineId:
        engine = engines[engine_id]
        seq_stats = await _run_sequential(engine, sample_queries, top_k=top_k)
        conc_stats = await _run_concurrent(
            engine,
            sample_queries,
            top_k=top_k,
            concurrency=concurrency,
        )
        engine_results[engine_id.value] = {
            "display_name": engine.display_name,
            "sequential": seq_stats,
            "concurrent": conc_stats,
        }

    rss_peak_mb = get_rss_mb()
    within_budget = rss_peak_mb < MAX_RSS_MB

    return {
        "corpus_docs": len(documents),
        "queries_per_engine": len(sample_queries),
        "concurrency": concurrency,
        "top_k": top_k,
        "data_load_s": round(data_load_s, 4),
        "index_build_s": round(index_build_s, 4),
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_index_mb": round(rss_after_index_mb, 2),
        "rss_peak_mb": round(rss_peak_mb, 2),
        "memory_limit_mb": MAX_RSS_MB,
        "within_memory_budget": within_budget,
        "engines": engine_results,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("RetrievalBench Async Throughput & Latency Benchmark")
    print(
        f"Corpus: {report['corpus_docs']} docs | "
        f"Workload: {report['queries_per_engine']} queries x 5 engines | "
        f"Concurrency: {report['concurrency']} | top_k={report['top_k']}"
    )
    print(
        f"Dataset load: {report['data_load_s']:.3f}s | "
        f"5-Engine index build: {report['index_build_s']:.3f}s"
    )
    print("-" * 96)
    print(
        f"{'Engine':<22} | {'Seq QPS':>8} | {'Seq p50':>8} | {'Seq p95':>8} | "
        f"{'Conc QPS':>9} | {'Conc p50':>9} | {'Conc p95':>9}"
    )
    print("-" * 96)
    for engine_id, row in report["engines"].items():
        seq = row["sequential"]
        conc = row["concurrent"]
        print(
            f"{engine_id:<22} | "
            f"{seq['qps']:>8.1f} | {seq['p50_ms']:>6.2f}ms | {seq['p95_ms']:>6.2f}ms | "
            f"{conc['qps']:>9.1f} | {conc['p50_ms']:>7.2f}ms | {conc['p95_ms']:>7.2f}ms"
        )
    print("-" * 96)
    status = "PASS" if report["within_memory_budget"] else "FAIL"
    print(
        f"Peak RSS Memory: {report['rss_peak_mb']:.2f} MB "
        f"(after index: {report['rss_after_index_mb']:.2f} MB, "
        f"limit: <{report['memory_limit_mb']:.0f} MB) -> {status}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="RetrievalBench async throughput benchmark")
    parser.add_argument(
        "--queries", type=int, default=100, help="Queries per engine (default: 100)"
    )
    parser.add_argument(
        "--concurrency", type=int, default=8, help="Concurrent workers (default: 8)"
    )
    parser.add_argument("--top-k", type=int, default=5, help="Hits per query (default: 5)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report instead of table")
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            num_queries=args.queries,
            concurrency=args.concurrency,
            top_k=args.top_k,
        )
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)

    return 0 if report["within_memory_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
