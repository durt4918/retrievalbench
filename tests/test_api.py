"""Comprehensive API tests for RetrievalBench FastAPI service (Replay & Live Gemini)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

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
from services.api.config import Settings, load_settings
from services.api.main import app, create_app
from services.api.state import PresetQuery, load_app_state


@pytest.fixture(scope="module")
def api_client() -> Iterator[TestClient]:
    """Module-scoped TestClient running full FastAPI lifespan in Replay Mode.

    Clears GEMINI_API_KEY so the suite behaves the same on a developer machine that has
    a key exported as it does in CI.
    """
    mp = pytest.MonkeyPatch()
    mp.delenv("GEMINI_API_KEY", raising=False)
    mp.setenv("RETRIEVALBENCH_MODE", "replay")
    try:
        with TestClient(app) as client:
            yield client
    finally:
        mp.undo()


def test_health_replay_mode(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = HealthResponse.model_validate(resp.json())
    assert data.status == "ok"
    assert data.mode == RuntimeMode.REPLAY
    assert data.gemini_configured is False
    assert set(data.engines_loaded) == set(EngineId)
    assert data.corpus_docs == 120
    assert data.golden_queries == 300


def test_metrics_prometheus_exposition_and_counter(api_client: TestClient) -> None:
    resp = api_client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain; version=0.0.4")
    body = resp.text

    for eid in EngineId:
        assert f'retrievalbench_engine_recall_at_5{{engine="{eid.value}"}}' in body
        assert f'retrievalbench_engine_faithfulness{{engine="{eid.value}"}}' in body
        assert f'retrievalbench_engine_p95_latency_ms{{engine="{eid.value}"}}' in body

    assert "retrievalbench_corpus_documents_total 120" in body
    before_line = [
        line for line in body.splitlines() if line.startswith("retrievalbench_live_queries_total ")
    ][0]
    before_count = int(before_line.split()[-1])

    run_resp = api_client.post(
        "/api/query/run",
        json={"query": "What triggers ERR_PAY_4092?", "engines": ["hybrid_rrf"], "top_k": 3},
    )
    assert run_resp.status_code == 200

    after_body = api_client.get("/metrics").text
    after_line = [
        line
        for line in after_body.splitlines()
        if line.startswith("retrievalbench_live_queries_total ")
    ][0]
    after_count = int(after_line.split()[-1])
    assert after_count == before_count + 1


def test_leaderboard_corpus_stats_and_optimization_history(api_client: TestClient) -> None:
    lb_resp = api_client.get("/api/leaderboard")
    assert lb_resp.status_code == 200
    leaderboard = LeaderboardResponse.model_validate(lb_resp.json())
    assert len(leaderboard.engines) == 5
    assert leaderboard.optimization_version == "v4"
    assert 0.0 < leaderboard.kpis.top_recall_at_5 <= 1.0

    stats_resp = api_client.get("/api/corpus/stats")
    assert stats_resp.status_code == 200
    stats = CorpusStats.model_validate(stats_resp.json())
    assert stats.total_documents == 120
    assert stats.total_queries == 300
    assert stats.seed == 20261205

    opt_resp = api_client.get("/api/optimization/history")
    assert opt_resp.status_code == 200
    opt = OptimizationHistory.model_validate(opt_resp.json())
    assert opt.best_version == "v4"
    assert [it.version for it in opt.iterations] == ["v0", "v1", "v2", "v3", "v4"]


def test_autopsy_and_filters_preserve_showcase(api_client: TestClient) -> None:
    base_resp = api_client.get("/api/autopsy")
    assert base_resp.status_code == 200
    base = AutopsySummary.model_validate(base_resp.json())
    assert base.total_queries == 300
    assert base.total_evaluations == 1500
    assert set(base.failure_counts_by_class.keys()) == set(FailureClass)
    assert set(base.failure_counts_by_engine.keys()) == set(EngineId)
    assert len(base.showcase_records) == 5
    assert all(rec.query_id == base.default_showcase_query_id for rec in base.showcase_records)
    assert len(base.records) <= 100

    rec_resp = api_client.get("/api/autopsy", params={"filter": "recovered", "limit": 20})
    assert rec_resp.status_code == 200
    rec_summary = AutopsySummary.model_validate(rec_resp.json())
    assert len(rec_summary.records) <= 20
    assert len(rec_summary.records) > 0
    assert all(not r.all_engines_failed and len(r.recovered_by) > 0 for r in rec_summary.records)
    assert len(rec_summary.showcase_records) == 5
    assert rec_summary.default_showcase_query_id == base.default_showcase_query_id

    all_fail_resp = api_client.get("/api/autopsy", params={"filter": "all_failed", "limit": 50})
    assert all_fail_resp.status_code == 200
    all_fail_summary = AutopsySummary.model_validate(all_fail_resp.json())
    assert all(r.all_engines_failed for r in all_fail_summary.records)
    assert len(all_fail_summary.showcase_records) == 5

    combo_resp = api_client.get(
        "/api/autopsy",
        params={
            "engine": EngineId.NAIVE_DENSE.value,
            "failure_class": FailureClass.STALE_VERSION_CONFLICT.value,
            "limit": 5,
        },
    )
    assert combo_resp.status_code == 200
    combo = AutopsySummary.model_validate(combo_resp.json())
    assert len(combo.records) <= 5
    assert all(
        r.engine_id == EngineId.NAIVE_DENSE
        and r.failure_class == FailureClass.STALE_VERSION_CONFLICT
        for r in combo.records
    )


def test_presets_endpoint_covers_all_categories(api_client: TestClient) -> None:
    resp = api_client.get("/api/presets")
    assert resp.status_code == 200
    raw_list = resp.json()
    presets = [PresetQuery.model_validate(item) for item in raw_list]
    assert len(presets) == 10
    assert {p.category for p in presets} == set(QueryCategory)

    autopsy = AutopsySummary.model_validate(api_client.get("/api/autopsy").json())
    assert any(p.query_id == autopsy.default_showcase_query_id for p in presets)


def test_compare_endpoint_cached_live_local_and_errors(api_client: TestClient) -> None:
    # Missing both query_id and q -> 422
    missing_resp = api_client.get("/api/compare")
    assert missing_resp.status_code == 422

    blank_resp = api_client.get("/api/compare", params={"q": "   "})
    assert blank_resp.status_code == 422

    # Unknown query_id -> 404
    not_found_resp = api_client.get("/api/compare", params={"query_id": "q-9999"})
    assert not_found_resp.status_code == 404

    # Cached golden query comparison
    cached_resp = api_client.get(
        "/api/compare",
        params={
            "query_id": "q-152",
            "left": EngineId.NAIVE_DENSE.value,
            "right": EngineId.RERANK_CORRECTIVE.value,
        },
    )
    assert cached_resp.status_code == 200
    comp = CompareResponse.model_validate(cached_resp.json())
    assert comp.query_id == "q-152"
    assert comp.left_engine == EngineId.NAIVE_DENSE
    assert comp.right_engine == EngineId.RERANK_CORRECTIVE
    assert comp.left_trace.mode == RuntimeMode.REPLAY
    assert comp.right_trace.mode == RuntimeMode.REPLAY
    assert comp.left_trace.faithfulness_score == 0.0
    assert comp.left_trace.supported_claims == 0
    assert comp.left_trace.total_claims == 1
    assert comp.right_trace.faithfulness_score == 1.0
    assert comp.right_trace.supported_claims == 1
    assert comp.right_trace.total_claims == 1
    assert "0.00 -> 1.00" in comp.recall_delta_summary

    # Free-text comparison via q (local Replay retrieval, never calls Gemini)
    free_resp = api_client.get(
        "/api/compare",
        params={
            "q": "What HTTP status and circuit trigger condition correspond to ERR_PAY_4092?",
            "left": EngineId.NAIVE_DENSE.value,
            "right": EngineId.GRAPH_HYBRID.value,
        },
    )
    assert free_resp.status_code == 200
    free_comp = CompareResponse.model_validate(free_resp.json())
    assert free_comp.left_trace.mode == RuntimeMode.REPLAY
    assert free_comp.right_trace.mode == RuntimeMode.REPLAY
    assert len(free_comp.right_trace.hits) > 0


def test_query_run_replay_all_5_engines_and_validation(api_client: TestClient) -> None:
    presets = [PresetQuery.model_validate(item) for item in api_client.get("/api/presets").json()]
    showcase_preset = presets[0]

    resp = api_client.post(
        "/api/query/run",
        json={"query": showcase_preset.text, "top_k": 5},
    )
    assert resp.status_code == 200
    run_data = QueryRunResponse.model_validate(resp.json())
    assert run_data.mode == RuntimeMode.REPLAY
    assert set(run_data.traces.keys()) == set(EngineId)
    assert run_data.preset_match_query_id == showcase_preset.query_id
    if showcase_preset.query_id == "q-152":
        assert run_data.traces[EngineId.NAIVE_DENSE].faithfulness_score == 0.0
        assert run_data.traces[EngineId.NAIVE_DENSE].supported_claims == 0
        assert run_data.traces[EngineId.NAIVE_DENSE].total_claims == 1
        assert run_data.traces[EngineId.RERANK_CORRECTIVE].faithfulness_score == 1.0
        assert run_data.traces[EngineId.RERANK_CORRECTIVE].supported_claims == 1
        assert run_data.traces[EngineId.RERANK_CORRECTIVE].total_claims == 1
    for eid, trace in run_data.traces.items():
        assert trace.engine_id == eid
        assert trace.mode == RuntimeMode.REPLAY
        assert len(trace.hits) <= 5

    empty_engines = api_client.post(
        "/api/query/run",
        json={"query": "ERR_PAY_4092 circuit breaker", "engines": []},
    )
    assert empty_engines.status_code == 422

    blank_query = api_client.post(
        "/api/query/run",
        json={"query": "   "},
    )
    assert blank_query.status_code == 422


def test_live_mode_returns_503_without_gemini_key(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVALBENCH_MODE", "live")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    health_resp = api_client.get("/health")
    assert health_resp.status_code == 200
    health = HealthResponse.model_validate(health_resp.json())
    assert health.mode == RuntimeMode.LIVE
    assert health.gemini_configured is False

    # GET /api/compare remains offline/Replay even in live mode without key
    cmp_resp = api_client.get("/api/compare", params={"query_id": "q-001"})
    assert cmp_resp.status_code == 200

    # POST /api/query/run cleanly returns 503 when key is missing
    run_resp = api_client.post(
        "/api/query/run",
        json={"query": "What triggers ERR_PAY_4092?"},
    )
    assert run_resp.status_code == 503
    assert "GEMINI_API_KEY" in run_resp.json()["detail"]


def test_replay_mode_use_live_gemini_flag_returns_503_without_key(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVALBENCH_MODE", "replay")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    run_resp = api_client.post(
        "/api/query/run",
        json={"query": "What triggers ERR_PAY_4092?", "use_live_gemini": True},
    )
    assert run_resp.status_code == 503


def test_live_gemini_mocked_uses_header_never_url_and_respects_abstention(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_api_key = "test-live-gemini-header-token"
    monkeypatch.setenv("RETRIEVALBENCH_MODE", "live")
    monkeypatch.setenv("GEMINI_API_KEY", fake_api_key)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")

    captured_requests: list[dict[str, Any]] = []

    class _MockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self) -> _MockAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> httpx.Response:
            captured_requests.append(
                {
                    "url": url,
                    "headers": dict(headers or {}),
                    "json": json,
                    "kwargs": kwargs,
                }
            )
            req_obj = httpx.Request("POST", url, headers=headers)
            return httpx.Response(
                status_code=200,
                request=req_obj,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            "Synthesized grounded answer citing [doc-073]."
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr("services.api.gemini_client.httpx.AsyncClient", _MockAsyncClient)

    # Query with unanswerable v3 trap so rerank_corrective abstains while naive_dense does not
    unanswerable_q = (
        "What is the v3 GraphQL federation burst quota and schema directive for checkout-api?"
    )
    resp = api_client.post(
        "/api/query/run",
        json={
            "query": unanswerable_q,
            "engines": ["naive_dense", "rerank_corrective"],
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    result = QueryRunResponse.model_validate(resp.json())
    assert result.mode == RuntimeMode.LIVE

    naive_trace = result.traces[EngineId.NAIVE_DENSE]
    rerank_trace = result.traces[EngineId.RERANK_CORRECTIVE]

    # rerank_corrective abstained -> Gemini must NOT be called for abstained trace
    assert rerank_trace.abstained is True
    assert rerank_trace.mode == RuntimeMode.LIVE
    assert "Synthesized grounded answer" not in rerank_trace.answer_summary

    # naive_dense did not abstain -> Gemini called once with x-goog-api-key header
    assert naive_trace.abstained is False
    assert naive_trace.answer_summary == "Synthesized grounded answer citing [doc-073]."
    assert len(captured_requests) == 1

    req_info = captured_requests[0]
    assert req_info["headers"].get("x-goog-api-key") == fake_api_key
    assert "key=" not in req_info["url"]
    assert fake_api_key not in req_info["url"]
    assert "params" not in req_info["kwargs"]


def test_live_gemini_abstain_response_and_upstream_error_handling(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_api_key = "test-live-gemini-abstain-token"
    monkeypatch.setenv("RETRIEVALBENCH_MODE", "live")
    monkeypatch.setenv("GEMINI_API_KEY", fake_api_key)

    class _AbstainClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _AbstainClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            req_obj = httpx.Request("POST", url, headers=kwargs.get("headers"))
            return httpx.Response(
                status_code=200,
                request=req_obj,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "ABSTAIN: Retrieved excerpts lack required value."}
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr("services.api.gemini_client.httpx.AsyncClient", _AbstainClient)
    resp = api_client.post(
        "/api/query/run",
        json={"query": "What triggers ERR_PAY_4092?", "engines": ["hybrid_rrf"]},
    )
    assert resp.status_code == 200
    data = QueryRunResponse.model_validate(resp.json())
    trace = data.traces[EngineId.HYBRID_RRF]
    assert trace.abstained is True
    assert trace.faithfulness_score == 1.0
    assert trace.abstention_reason == "ABSTAIN: Retrieved excerpts lack required value."

    class _ErrorClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _ErrorClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            req_obj = httpx.Request("POST", url, headers=kwargs.get("headers"))
            return httpx.Response(status_code=500, request=req_obj, text="upstream error")

    monkeypatch.setattr("services.api.gemini_client.httpx.AsyncClient", _ErrorClient)
    err_resp = api_client.post(
        "/api/query/run",
        json={"query": "What triggers ERR_PAY_4092?", "engines": ["hybrid_rrf"]},
    )
    assert err_resp.status_code == 502
    assert fake_api_key not in err_resp.json()["detail"]


def test_spa_static_serving_and_reserved_api_paths(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>RetrievalBench SPA</body></html>")
    (assets_dir / "app.js").write_text("console.log('retrievalbench');")

    base = load_settings()
    custom_settings = Settings(
        mode=RuntimeMode.REPLAY,
        gemini_api_key=None,
        gemini_model=base.gemini_model,
        port=base.port,
        artifacts_dir=base.artifacts_dir,
        web_dist_dir=dist_dir,
    )
    spa_app = create_app(custom_settings)

    with TestClient(spa_app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "RetrievalBench SPA" in root_resp.text

        asset_resp = client.get("/assets/app.js")
        assert asset_resp.status_code == 200
        assert "retrievalbench" in asset_resp.text

        fallback_resp = client.get("/autopsy/q-152")
        assert fallback_resp.status_code == 200
        assert "RetrievalBench SPA" in fallback_resp.text

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        missing_api_resp = client.get("/api/does-not-exist")
        assert missing_api_resp.status_code == 404


def test_cold_lifespan_defers_engine_indexing_and_serves_cached_compare_instantly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan must not build engines synchronously; cached q-152 compare works cold."""
    cold_app = create_app(enable_background_warmup=False)

    t0 = time.perf_counter()
    with TestClient(cold_app) as client:
        startup_ms = (time.perf_counter() - t0) * 1000.0
        assert startup_ms < 2000.0

        rb_state = cold_app.state.rb_state
        assert rb_state.warmed_engine_ids() == []

        # Core precomputed endpoints and q-152 comparison succeed with zero live engines built
        assert client.get("/health").status_code == 200
        assert client.get("/api/leaderboard").status_code == 200
        assert client.get("/api/corpus/stats").status_code == 200
        assert client.get("/api/optimization/history").status_code == 200
        assert client.get("/api/autopsy").status_code == 200
        assert client.get("/api/presets").status_code == 200

        cmp_resp = client.get(
            "/api/compare",
            params={
                "query_id": "q-152",
                "left": EngineId.NAIVE_DENSE.value,
                "right": EngineId.RERANK_CORRECTIVE.value,
            },
        )
        assert cmp_resp.status_code == 200
        comp = CompareResponse.model_validate(cmp_resp.json())
        assert comp.query_id == "q-152"
        assert comp.right_trace.faithfulness_score == 1.0
        assert rb_state.warmed_engine_ids() == []

        # Lazy thread-safe initialization builds only the requested engine once even under race
        import packages.engines as engines_pkg

        real_build = engines_pkg.build_engine
        build_counts: dict[EngineId, int] = {}

        def _counting_build(eid: EngineId, docs: Any, cfg: Any) -> Any:
            build_counts[eid] = build_counts.get(eid, 0) + 1
            return real_build(eid, docs, cfg)

        monkeypatch.setattr(engines_pkg, "build_engine", _counting_build)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(rb_state.get_or_build_engine_sync, EngineId.NAIVE_DENSE)
                for _ in range(4)
            ]
            built_instances = [f.result() for f in futures]

        assert len({id(inst) for inst in built_instances}) == 1
        assert build_counts[EngineId.NAIVE_DENSE] == 1
        assert rb_state.warmed_engine_ids() == [EngineId.NAIVE_DENSE]

        run_resp = client.post(
            "/api/query/run",
            json={"query": "ERR_PAY_4092 circuit breaker", "engines": ["hybrid_rrf"], "top_k": 3},
        )
        assert run_resp.status_code == 200
        assert build_counts.get(EngineId.HYBRID_RRF) == 1
        assert set(rb_state.warmed_engine_ids()) == {
            EngineId.NAIVE_DENSE,
            EngineId.HYBRID_RRF,
        }


def test_load_app_state_fast_without_engine_builds() -> None:
    t0 = time.perf_counter()
    state = load_app_state(load_settings())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    assert state.warmed_engine_ids() == []
    assert len(state.documents) == 120
    assert len(state.queries) == 300


def test_real_summary_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/real/summary")
    assert resp.status_code == 200
    data = resp.json()
    names = {d["dataset"] for d in data["datasets"]}
    assert {"scifact", "nfcorpus", "hotpotqa"} <= names
    for d in data["datasets"]:
        assert d["systems"], d["dataset"]
        assert all("per_query_ndcg10" not in s for s in d["systems"])
        assert all(0.0 <= s["metrics"]["ndcg@10"] <= 1.0 for s in d["systems"])
