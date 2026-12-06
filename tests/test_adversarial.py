"""Adversarial empirical probes and regression tests for RetrievalBench."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from packages.contracts.schemas import (
    AutopsySummary,
    CorpusStats,
    EngineId,
    LeaderboardResponse,
    OptimizationHistory,
    RuntimeMode,
)
from packages.corpus.generator import generate_corpus
from packages.engines.factory import build_all_engines, default_tuning_config
from services.api.main import app

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "evals" / "artifacts"
WEB_SRC_DIR = REPO_ROOT / "apps" / "web" / "src"


@pytest.mark.asyncio
async def test_engines_boundary_inputs_and_explicit_v1() -> None:
    """All 5 engines handle unicode, 500-char, fabricated, and explicit-v1 queries."""
    docs = generate_corpus()
    engines = build_all_engines(docs, default_tuning_config())

    unicode_q = "checkout-api 故障 café résumé 🚀 ERR_PAY_4092 日本語"
    long_500_q = ("checkout-api ERR_PAY_4092 " + ("latency backoff circuit breaker " * 18))[:500]
    explicit_v1_q = "What was the v1 legacy authentication header for auth-gateway?"

    for q in (unicode_q, long_500_q, explicit_v1_q):
        for eid, engine in engines.items():
            trace = await engine.retrieve(q, top_k=5, mode=RuntimeMode.REPLAY)
            assert trace.engine_id == eid
            assert 0.0 <= trace.top_confidence <= 1.0
            assert 0.0 <= trace.faithfulness_score <= 1.0
            for hit in trace.hits:
                for cit in hit.citations:
                    assert hit.text[cit.start_char : cit.end_char] == cit.matched_text

    # Explicit v1 query must NOT suppress v1 docs in rerank_corrective
    v1_trace = await engines[EngineId.RERANK_CORRECTIVE].retrieve(
        explicit_v1_q, top_k=5, mode=RuntimeMode.REPLAY
    )
    assert v1_trace.abstained is False
    assert len(v1_trace.hits) > 0
    assert v1_trace.hits[0].version == "v1"

    # Fabricated v3 / ERR_FAKE_999 / unknown service must abstain in rerank_corrective
    for unans_q in (
        "What is the v3 GraphQL federation burst quota for checkout-api?",
        "Why does auth-gateway emit ERR_FAKE_999 during handshake?",
        "What is the retry policy for quantum-banana-service?",
    ):
        trace = await engines[EngineId.RERANK_CORRECTIVE].retrieve(
            unans_q, top_k=5, mode=RuntimeMode.REPLAY
        )
        assert trace.abstained is True, f"Expected abstention for: {unans_q!r}"
        assert trace.faithfulness_score == 1.0


@pytest.mark.asyncio
async def test_rerank_corrective_abstains_on_empty_and_punctuation_queries() -> None:
    """Regression: zero-content / punctuation-only queries must abstain, not score 0.70+."""
    docs = generate_corpus()
    cfg = default_tuning_config()
    rerank = build_all_engines(docs, cfg)[EngineId.RERANK_CORRECTIVE]

    for empty_like in ("", "   \t\n ", "???", "--- ||| ...", "what is the"):
        trace = await rerank.retrieve(empty_like, top_k=5, mode=RuntimeMode.REPLAY)
        assert trace.abstained is True, (
            f"rerank_corrective failed to abstain on {empty_like!r} "
            f"(top_confidence={trace.top_confidence}, hits={len(trace.hits)})"
        )
        assert trace.top_confidence < cfg.abstention_threshold


def test_api_boundary_and_adversarial_requests() -> None:
    """Verify FastAPI validation, top_k bounds, engine subsets, compare, and autopsy showcase."""
    with TestClient(app) as client:
        # top_k=1 and top_k=10 valid bounds
        for tk in (1, 10):
            resp = client.post(
                "/api/query/run",
                json={"query": "ERR_PAY_4092 checkout-api", "top_k": tk},
            )
            assert resp.status_code == 200
            traces = resp.json()["traces"]
            assert set(traces.keys()) == {e.value for e in EngineId}
            for tr in traces.values():
                assert len(tr["hits"]) <= tk

        # Out-of-range top_k -> 422
        for bad_tk in (0, 11):
            resp = client.post(
                "/api/query/run",
                json={"query": "ERR_PAY_4092", "top_k": bad_tk},
            )
            assert resp.status_code == 422

        # Single-engine subset
        single = client.post(
            "/api/query/run",
            json={"query": "ERR_PAY_4092", "engines": ["graph_hybrid"], "top_k": 3},
        )
        assert single.status_code == 200
        assert list(single.json()["traces"].keys()) == ["graph_hybrid"]

        # Invalid engine ID -> 422
        bad_eng = client.post(
            "/api/query/run",
            json={"query": "ERR_PAY_4092", "engines": ["invalid_engine"]},
        )
        assert bad_eng.status_code == 422

        # 500-char boundary passes; 501-char fails with 422
        q500 = ("checkout-api ERR_PAY_4092 " + ("latency backoff " * 35))[:500]
        assert client.post("/api/query/run", json={"query": q500}).status_code == 200
        assert client.post("/api/query/run", json={"query": q500 + "x"}).status_code == 422

        # Regression: punctuation-only query via API must trigger rerank_corrective abstention
        punct_resp = client.post(
            "/api/query/run",
            json={"query": "???", "engines": ["rerank_corrective"]},
        )
        assert punct_resp.status_code == 200
        punct_trace = punct_resp.json()["traces"]["rerank_corrective"]
        assert punct_trace["abstained"] is True, (
            f"API punctuation-only query bypassed CRAG abstention "
            f"(top_confidence={punct_trace['top_confidence']})"
        )

        # GET /api/compare validation and edge cases
        assert client.get("/api/compare").status_code == 422
        assert client.get("/api/compare", params={"query_id": "   "}).status_code == 422
        assert client.get("/api/compare", params={"query_id": "q-999999"}).status_code == 404
        assert (
            client.get("/api/compare", params={"query_id": "q-001", "left": "bad"}).status_code
            == 422
        )

        # GET /api/autopsy?filter=recovered&limit=1 preserves showcase_records & default ID
        aut_resp = client.get("/api/autopsy", params={"filter": "recovered", "limit": 1})
        assert aut_resp.status_code == 200
        aut = AutopsySummary.model_validate(aut_resp.json())
        assert len(aut.records) == 1
        assert len(aut.showcase_records) == 5
        assert all(r.query_id == aut.default_showcase_query_id for r in aut.showcase_records)


def test_cross_artifact_numerical_consistency() -> None:
    """Verify artifacts, FAILURE_LOG.md, and README.md agree on exact verified numbers."""
    lb = LeaderboardResponse.model_validate_json((ARTIFACTS_DIR / "leaderboard.json").read_text())
    aut = AutopsySummary.model_validate_json((ARTIFACTS_DIR / "autopsy.json").read_text())
    opt = OptimizationHistory.model_validate_json(
        (ARTIFACTS_DIR / "optimization_history.json").read_text()
    )
    stats = CorpusStats.model_validate_json((ARTIFACTS_DIR / "corpus_stats.json").read_text())
    traces = json.loads((ARTIFACTS_DIR / "per_query_traces.json").read_text())
    failure_log = (REPO_ROOT / "FAILURE_LOG.md").read_text()
    readme = (REPO_ROOT / "README.md").read_text()

    assert stats.total_documents == 120
    assert stats.total_queries == 300
    assert len(traces) == 300
    assert opt.best_version == "v4"
    assert lb.optimization_version == opt.best_version
    assert aut.total_queries == 300
    assert aut.total_evaluations == 1500
    assert aut.default_showcase_query_id in traces

    top_recall = max(e.recall_at_5 for e in lb.engines)
    assert lb.kpis.top_recall_at_5 == pytest.approx(top_recall, abs=1e-6)

    v4 = next(it for it in opt.iterations if it.version == opt.best_version)
    mean_r5 = sum(e.recall_at_5 for e in lb.engines) / len(lb.engines)
    assert v4.mean_recall_at_5 == pytest.approx(mean_r5, abs=1e-3)

    assert f"`{aut.recovered_count}`" in failure_log
    assert f"`{aut.all_engine_fail_count}`" in failure_log
    assert aut.default_showcase_query_id in failure_log

    for fc, count in aut.failure_counts_by_class.items():
        assert f"| `{fc.value}` | {count} |" in failure_log
        assert f"| `{fc.value}` | {count} |" in readme

    for it in opt.iterations:
        assert f"| `{it.version}` | {it.label} |" in readme


def test_frontend_arena_layout_no_desktop_clipping() -> None:
    """Regression: 8-col Leaderboard & 7-col Heatmap must not overflow xl:col-span-6 cards."""
    app_src = (WEB_SRC_DIR / "App.tsx").read_text()
    lb_src = (WEB_SRC_DIR / "components" / "ArenaLeaderboard.tsx").read_text()
    hm_src = (WEB_SRC_DIR / "components" / "CategoryHeatmap.tsx").read_text()

    # If App.tsx puts ArenaLeaderboard & CategoryHeatmap side-by-side in xl:col-span-6 (556px
    # inner width at 1280px), disabling scroll containment via lg:overflow-x-visible causes
    # the ~700-790px tables to overflow their cards and clip under html/body overflow-x:hidden.
    uses_half_width_at_xl = "xl:col-span-6" in app_src and "xl:grid-cols-12" in app_src
    disables_table_scroll_at_lg = (
        "lg:overflow-x-visible" in lb_src or "lg:overflow-x-visible" in hm_src
    )
    assert not (uses_half_width_at_xl and disables_table_scroll_at_lg), (
        "Desktop 1280px overflow/clipping bug: ArenaLeaderboard/CategoryHeatmap sit in "
        "xl:col-span-6 (~556px inner) while lg:overflow-x-visible disables scroll containment "
        "for 7-8 column whitespace-nowrap tables (~700-790px)."
    )
