"""Black-box end-to-end smoke tests for RetrievalBench (live uvicorn + SPA + RSS + UI purity)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from packages.contracts.schemas import (
    AutopsySummary,
    CompareResponse,
    CorpusStats,
    EngineId,
    FailureClass,
    HealthResponse,
    LeaderboardResponse,
    OptimizationHistory,
    QueryCategory,
    QueryRunResponse,
    RuntimeMode,
)
from services.api.state import PresetQuery

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIST_DIR = REPO_ROOT / "apps" / "web" / "dist"
WEB_SRC_DIR = REPO_ROOT / "apps" / "web" / "src"
ARTIFACTS_DIR = REPO_ROOT / "evals" / "artifacts"

RSS_LIMIT_KB = 512 * 1024  # 512 MB = 524,288 KB


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def live_server() -> Iterator[tuple[str, int]]:
    """Boot a real single-worker uvicorn subprocess in Replay Mode serving apps/web/dist."""
    assert (WEB_DIST_DIR / "index.html").is_file(), (
        "Built frontend apps/web/dist/index.html not found; run npm --prefix apps/web run build"
    )
    assert (WEB_DIST_DIR / "assets").is_dir(), "Built frontend apps/web/dist/assets not found"

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["RETRIEVALBENCH_MODE"] = "replay"
    env.pop("GEMINI_API_KEY", None)
    env["PORT"] = str(port)
    env["PYTHONUNBUFFERED"] = "1"

    with tempfile.TemporaryFile(mode="w+b") as log_file:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "services.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        try:
            deadline = time.monotonic() + 30.0
            last_error: str | None = None
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                while time.monotonic() < deadline:
                    exit_code = proc.poll()
                    if exit_code is not None:
                        log_file.seek(0)
                        output = log_file.read().decode("utf-8", errors="replace")
                        pytest.fail(
                            f"uvicorn exited prematurely with code {exit_code}.\nLogs:\n{output}"
                        )
                    try:
                        resp = client.get(f"{base_url}/health")
                        if resp.status_code == 200:
                            break
                        last_error = f"HTTP {resp.status_code}"
                    except httpx.HTTPError as exc:
                        last_error = str(exc)
                    time.sleep(0.25)
                else:
                    log_file.seek(0)
                    output = log_file.read().decode("utf-8", errors="replace")
                    pytest.fail(
                        f"Timed out waiting for /health at {base_url} (last_error={last_error}).\n"
                        f"Logs:\n{output}"
                    )

            yield base_url, proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def test_e2e_health_replay_mode(live_server: tuple[str, int]) -> None:
    base_url, _ = live_server
    with httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        health = HealthResponse.model_validate(resp.json())

    assert health.status == "ok"
    assert health.mode == RuntimeMode.REPLAY
    assert health.gemini_configured is False
    assert health.corpus_docs == 120
    assert health.golden_queries == 300
    assert len(health.engines_loaded) == 5
    assert set(health.engines_loaded) == set(EngineId)


def test_e2e_spa_html_and_assets_load(live_server: tuple[str, int]) -> None:
    base_url, _ = live_server
    with httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers.get("content-type", "")
        html = root_resp.text
        assert '<div id="root">' in html

        asset_paths = re.findall(r"""(?:src|href)=["'](/assets/[^"']+)["']""", html)
        assert len(asset_paths) >= 1, f"Expected /assets/ bundles in HTML, got:\n{html}"

        for asset_path in asset_paths:
            asset_resp = client.get(asset_path)
            assert asset_resp.status_code == 200, f"Asset {asset_path} failed to load"
            assert len(asset_resp.content) > 0

        # SPA fallback serves index.html, while unknown /api/* path returns 404
        spa_resp = client.get("/autopsy/showcase")
        assert spa_resp.status_code == 200
        assert '<div id="root">' in spa_resp.text

        missing_api = client.get("/api/nonexistent-endpoint")
        assert missing_api.status_code == 404


def test_e2e_prometheus_metrics(live_server: tuple[str, int]) -> None:
    base_url, _ = live_server
    with httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client:
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert resp.headers.get("content-type", "").startswith("text/plain; version=0.0.4")
        body = resp.text

    for eid in EngineId:
        assert f'retrievalbench_engine_recall_at_5{{engine="{eid.value}"}}' in body
        assert f'retrievalbench_engine_faithfulness{{engine="{eid.value}"}}' in body
        assert f'retrievalbench_engine_p95_latency_ms{{engine="{eid.value}"}}' in body

    assert "retrievalbench_corpus_documents_total 120" in body
    assert "retrievalbench_live_queries_total " in body


def test_e2e_api_endpoints_contracts_and_showcase(live_server: tuple[str, int]) -> None:
    base_url, _ = live_server
    with httpx.Client(base_url=base_url, timeout=10.0, trust_env=False) as client:
        # 1. Leaderboard
        lb_resp = client.get("/api/leaderboard")
        assert lb_resp.status_code == 200
        leaderboard = LeaderboardResponse.model_validate(lb_resp.json())
        assert len(leaderboard.engines) == 5
        assert {e.engine_id for e in leaderboard.engines} == set(EngineId)
        assert leaderboard.optimization_version == "v4"
        assert 0.0 < leaderboard.kpis.top_recall_at_5 <= 1.0
        assert leaderboard.kpis.abstention_precision > 0.8

        # 2. Corpus Stats
        stats_resp = client.get("/api/corpus/stats")
        assert stats_resp.status_code == 200
        stats = CorpusStats.model_validate(stats_resp.json())
        assert stats.total_documents == 120
        assert stats.total_queries == 300
        assert stats.seed == 20261205

        # 3. Optimization History
        opt_resp = client.get("/api/optimization/history")
        assert opt_resp.status_code == 200
        opt = OptimizationHistory.model_validate(opt_resp.json())
        assert opt.best_version == "v4"
        assert [it.version for it in opt.iterations] == ["v0", "v1", "v2", "v3", "v4"]
        assert opt.iterations[0].feasible is False
        assert opt.iterations[0].objective_score < 0
        assert opt.iterations[-1].feasible is True
        assert opt.iterations[-1].objective_score > 0

        # 4. Autopsy & Showcase verification
        autopsy_resp = client.get("/api/autopsy")
        assert autopsy_resp.status_code == 200
        autopsy = AutopsySummary.model_validate(autopsy_resp.json())
        assert autopsy.total_queries == 300
        assert autopsy.total_evaluations == 1500
        assert set(autopsy.failure_counts_by_class.keys()) == set(FailureClass)
        assert set(autopsy.failure_counts_by_engine.keys()) == set(EngineId)

        showcase_qid = autopsy.default_showcase_query_id
        assert len(autopsy.showcase_records) == 5
        assert {r.engine_id for r in autopsy.showcase_records} == set(EngineId)
        assert all(r.query_id == showcase_qid for r in autopsy.showcase_records)

        showcase_by_engine = {r.engine_id: r for r in autopsy.showcase_records}
        assert showcase_by_engine[EngineId.NAIVE_DENSE].passed is False
        assert any(
            showcase_by_engine[eid].passed
            for eid in (EngineId.RERANK_CORRECTIVE, EngineId.GRAPH_HYBRID)
        )
        assert any(
            eid in showcase_by_engine[EngineId.NAIVE_DENSE].recovered_by
            for eid in (EngineId.RERANK_CORRECTIVE, EngineId.GRAPH_HYBRID)
        )

        # 5. Presets
        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        presets = [PresetQuery.model_validate(item) for item in presets_resp.json()]
        assert len(presets) >= 8
        assert {p.category for p in presets} == set(QueryCategory)
        assert any(p.query_id == showcase_qid for p in presets)

        # 6. Compare
        cmp_resp = client.get(
            "/api/compare",
            params={
                "query_id": showcase_qid,
                "left": EngineId.NAIVE_DENSE.value,
                "right": EngineId.RERANK_CORRECTIVE.value,
            },
        )
        assert cmp_resp.status_code == 200
        compare = CompareResponse.model_validate(cmp_resp.json())
        assert compare.query_id == showcase_qid
        assert compare.left_engine == EngineId.NAIVE_DENSE
        assert compare.right_engine == EngineId.RERANK_CORRECTIVE
        assert compare.left_trace.mode == RuntimeMode.REPLAY
        assert compare.right_trace.mode == RuntimeMode.REPLAY
        assert len(compare.recall_delta_summary) > 0

        # 7. Live Replay Query Run across all 5 engines
        metrics_before = client.get("/metrics").text
        before_count = int(
            next(
                line.split()[-1]
                for line in metrics_before.splitlines()
                if line.startswith("retrievalbench_live_queries_total ")
            )
        )

        showcase_text = showcase_by_engine[EngineId.NAIVE_DENSE].query_text
        run_resp = client.post(
            "/api/query/run",
            json={"query": showcase_text, "top_k": 5},
        )
        assert run_resp.status_code == 200
        run_data = QueryRunResponse.model_validate(run_resp.json())
        assert run_data.mode == RuntimeMode.REPLAY
        assert run_data.preset_match_query_id == showcase_qid
        assert set(run_data.traces.keys()) == set(EngineId)
        for eid, trace in run_data.traces.items():
            assert trace.engine_id == eid
            assert trace.mode == RuntimeMode.REPLAY
            assert len(trace.hits) <= 5
            assert 0.0 <= trace.faithfulness_score <= 1.0
            assert 0.0 <= trace.top_confidence <= 1.0

        # Unanswerable query run: rerank_corrective safely abstains in live E2E replay
        unanswerable_resp = client.post(
            "/api/query/run",
            json={
                "query": (
                    "What is the v3 GraphQL federation burst quota and schema directive "
                    "for checkout-api?"
                ),
                "top_k": 5,
            },
        )
        assert unanswerable_resp.status_code == 200
        unanswerable_data = QueryRunResponse.model_validate(unanswerable_resp.json())
        assert set(unanswerable_data.traces.keys()) == set(EngineId)
        assert unanswerable_data.traces[EngineId.RERANK_CORRECTIVE].abstained is True

        metrics_after = client.get("/metrics").text
        after_count = int(
            next(
                line.split()[-1]
                for line in metrics_after.splitlines()
                if line.startswith("retrievalbench_live_queries_total ")
            )
        )
        assert after_count == before_count + 2


def test_e2e_server_rss_memory_under_512mb(live_server: tuple[str, int]) -> None:
    _, pid = live_server
    ps_result = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=True,
    )
    rss_raw = ps_result.stdout.strip()
    assert rss_raw.isdigit(), f"Unexpected ps rss output: {rss_raw!r}"
    rss_kb = int(rss_raw)
    assert 0 < rss_kb < RSS_LIMIT_KB, (
        f"Server RSS {rss_kb} KB ({rss_kb / 1024:.1f} MB) exceeds 512 MB limit ({RSS_LIMIT_KB} KB)"
    )


def test_e2e_frontend_consumes_api_and_has_no_hardcoded_metrics() -> None:
    """Verify apps/web/src/ consumes live API endpoints with zero hardcoded metric fallbacks."""
    assert WEB_SRC_DIR.is_dir()

    source_files = sorted(
        p
        for p in WEB_SRC_DIR.rglob("*")
        if p.is_file() and p.suffix in {".ts", ".tsx", ".css"}
    )
    assert len(source_files) >= 6

    combined_src = "\n".join(p.read_text(encoding="utf-8") for p in source_files)

    # Must call live FastAPI endpoints via client.ts
    for required_endpoint in (
        "/health",
        "/api/leaderboard",
        "/api/corpus/stats",
        "/api/optimization/history",
        "/api/autopsy",
        "/api/presets",
        "/api/compare",
        "/api/query/run",
    ):
        assert required_endpoint in combined_src, (
            f"Expected frontend source to reference live endpoint {required_endpoint!r}"
        )

    # Must never import evals/artifacts directly or embed fake fallback metric payloads
    assert "evals/artifacts" not in combined_src
    for forbidden_pattern in (
        "fallbackMetrics",
        "mockLeaderboard",
        "hardcodedMetrics",
        "sampleLeaderboard",
    ):
        assert forbidden_pattern not in combined_src

    # Verify exact computed KPI & optimization numbers from evals/artifacts/ are NOT hardcoded in UI
    lb_data = json.loads((ARTIFACTS_DIR / "leaderboard.json").read_text(encoding="utf-8"))
    opt_data = json.loads(
        (ARTIFACTS_DIR / "optimization_history.json").read_text(encoding="utf-8")
    )

    computed_literals: list[str] = [
        str(lb_data["kpis"]["top_recall_at_5"]),
        str(lb_data["kpis"]["faithfulness_lift_vs_naive_pp"]),
        str(lb_data["kpis"]["abstention_precision"]),
        str(lb_data["kpis"]["p95_retrieval_latency_ms"]),
        str(lb_data["generated_at"]),
    ]
    for it in opt_data["iterations"]:
        computed_literals.append(str(it["objective_score"]))
        computed_literals.append(str(it["mean_recall_at_5"]))

    for literal in computed_literals:
        assert literal not in combined_src, (
            f"Hardcoded evaluation artifact value {literal!r} found in apps/web/src/"
        )

    # Visual craft guardrails in frontend components
    opt_curve_src = (WEB_SRC_DIR / "components" / "OptimizationCurve.tsx").read_text(
        encoding="utf-8"
    )
    assert "Math.min(100," in opt_curve_src
    assert "\\u00A0→\\u00A0" in opt_curve_src
    assert "whitespace-nowrap" in opt_curve_src
