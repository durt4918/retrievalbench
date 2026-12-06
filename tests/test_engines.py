"""Unit and behavioral differentiation tests for RetrievalBench's 5 engines."""

from __future__ import annotations

import pytest

from packages.contracts.schemas import (
    DocFormat,
    DocStatus,
    Document,
    EngineId,
    PassageSpan,
    RetrievalTrace,
    RuntimeMode,
)
from packages.engines import (
    ENGINE_CLASSES,
    BaseRetrievalEngine,
    build_all_engines,
    default_tuning_config,
)
from packages.engines.text_utils import (
    chunk_document_structure_aware,
    compute_source_passage_ids,
    tokenize_text,
)


def _make_doc(
    doc_id: str,
    title: str,
    doc_format: DocFormat,
    service: str,
    version: str,
    status: DocStatus,
    sections: list[tuple[str, str, list[str], bool, bool]],
    supersedes_doc_id: str | None = None,
) -> Document:
    """Build a synthetic Document with exact PassageSpan character offsets."""
    parts: list[str] = []
    passages: list[PassageSpan] = []
    cursor = 0
    for idx, (sec_title, body, symbols, is_table, has_code) in enumerate(sections, start=1):
        sec_text = f"## {sec_title}\n\n{body}\n\n"
        start = cursor
        end = cursor + len(sec_text)
        parts.append(sec_text)
        passages.append(
            PassageSpan(
                passage_id=f"{doc_id}#p{idx}",
                doc_id=doc_id,
                section_title=sec_title,
                start_char=start,
                end_char=end,
                text=sec_text.strip(),
                symbols=symbols,
                is_table=is_table,
                has_code_block=has_code,
            )
        )
        cursor = end
    return Document(
        doc_id=doc_id,
        title=title,
        doc_format=doc_format,
        service=service,
        version=version,
        status=status,
        effective_date="2026-11-01",
        supersedes_doc_id=supersedes_doc_id,
        tags=[service, version, doc_format.value],
        content="".join(parts),
        passages=passages,
    )


def _build_synthetic_corpus() -> list[Document]:
    """Create a rich synthetic corpus testing all 5 engine specialization traps."""
    docs: list[Document] = []

    # 1. Exact symbol & large Markdown table doc (checkout-api, v2)
    large_table_rows = "\n".join(
        [
            f"| CODE_{i:03d} | {400 + (i % 5)} | {100 + i * 10}ms | generic_flag_{i} |"
            for i in range(1, 20)
        ]
    )
    docs.append(
        _make_doc(
            doc_id="doc-001",
            title="Checkout API Error Reference",
            doc_format=DocFormat.ERROR_CODE_TABLE,
            service="checkout-api",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Overview",
                    (
                        "Standard latency and gateway status codes for payment processing.\n"
                        "Use structured logging and correlation headers across ingress nodes."
                    ),
                    [],
                    False,
                    False,
                ),
                (
                    "Error Matrix",
                    (
                        "| Code | HTTP | Latency Budget | Mitigation Key |\n"
                        "|---|---|---|---|\n"
                        f"{large_table_rows}\n"
                        "| ERR_PAY_4092 | 409 | 250ms | acquire_lease_or_throw |"
                    ),
                    ["ERR_PAY_4092", "acquire_lease_or_throw"],
                    True,
                    False,
                ),
                (
                    "Idempotency Handler",
                    (
                        "```python\n"
                        "def process_charge(headers):\n"
                        "    key = headers.get('X-Idempotency-Key-V2')\n"
                        "    return acquire_lease_or_throw(key, ttl_ms=450)\n"
                        "```"
                    ),
                    ["X-Idempotency-Key-V2", "acquire_lease_or_throw"],
                    False,
                    True,
                ),
            ],
        )
    )

    # 2. Contextual disambiguation pair: table bodies OMIT service/version/title!
    docs.append(
        _make_doc(
            doc_id="doc-002",
            title="Ledger Service Rate Limit & Port Matrix",
            doc_format=DocFormat.ERROR_CODE_TABLE,
            service="ledger-service",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Port and Quota Table",
                    (
                        "| Tier | Port | Rate Limit | Burst |\n"
                        "|---|---|---|---|\n"
                        "| standard | 8443 | 1200 rps | 200 |\n"
                        "| enterprise | 9443 | 4800 rps | 600 |"
                    ),
                    ["8443", "4800"],
                    True,
                    False,
                ),
            ],
        )
    )
    docs.append(
        _make_doc(
            doc_id="doc-003",
            title="Billing Worker Rate Limit & Port Matrix",
            doc_format=DocFormat.ERROR_CODE_TABLE,
            service="billing-worker",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Port and Quota Table",
                    (
                        "| Tier | Port | Rate Limit | Burst |\n"
                        "|---|---|---|---|\n"
                        "| standard | 7443 | 600 rps | 100 |\n"
                        "| enterprise | 7444 | 2400 rps | 300 |"
                    ),
                    ["7443", "2400"],
                    True,
                    False,
                ),
            ],
        )
    )
    docs.append(
        _make_doc(
            doc_id="doc-004",
            title="Auth Gateway Rate Limit & Port Matrix",
            doc_format=DocFormat.ERROR_CODE_TABLE,
            service="auth-gateway",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Port and Quota Table",
                    (
                        "| Tier | Port | Rate Limit | Burst |\n"
                        "|---|---|---|---|\n"
                        "| standard | 6443 | 900 rps | 150 |\n"
                        "| enterprise | 6444 | 3600 rps | 450 |"
                    ),
                    ["6443", "3600"],
                    True,
                    False,
                ),
            ],
        )
    )

    # 3. Version conflict pair: v1 deprecated (lexically bloated) vs v2 active
    docs.append(
        _make_doc(
            doc_id="doc-005",
            title="Auth Gateway Pagination & Token Migration v1",
            doc_format=DocFormat.API_MIGRATION,
            service="auth-gateway",
            version="v1",
            status=DocStatus.DEPRECATED,
            sections=[
                (
                    "Auth Header & Pagination Spec",
                    (
                        "> DEPRECATED in v2.0 — see doc-006.\n"
                        "For auth-gateway pagination and authentication header configuration: "
                        "the legacy authentication header is X-Legacy-Token-V1 and pagination "
                        "uses numeric page_offset=0 with max page_size=50. "
                        "All auth-gateway pagination requests and auth-gateway header checks "
                        "in v1 rely on X-Legacy-Token-V1 and page_offset."
                    ),
                    ["X-Legacy-Token-V1", "page_offset"],
                    False,
                    False,
                ),
            ],
        )
    )
    docs.append(
        _make_doc(
            doc_id="doc-006",
            title="Auth Gateway Pagination & Token Migration v2",
            doc_format=DocFormat.API_MIGRATION,
            service="auth-gateway",
            version="v2",
            status=DocStatus.ACTIVE,
            supersedes_doc_id="doc-005",
            sections=[
                (
                    "Auth Header & Pagination Spec",
                    (
                        "Clients must send `X-Auth-Signature-V2` for request verification and "
                        "pass opaque `cursor_token` with `page_limit=100` for keyset pagination."
                    ),
                    ["X-Auth-Signature-V2", "cursor_token"],
                    False,
                    False,
                ),
            ],
        )
    )

    # 4. Paraphrase / Conceptual docs (no exact query words like "thundering herd" or "brownout")
    docs.append(
        _make_doc(
            doc_id="doc-007",
            title="Resilience & Traffic Shedding RFC",
            doc_format=DocFormat.RFC,
            service="edge-proxy",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Backoff & Circuit Breaking",
                    (
                        "To stop synchronized client retries from overwhelming saturated "
                        "databases during partial degradation, enforce exponential backoff "
                        "with full jitter and trip the circuit breaker after 5 failures."
                    ),
                    ["circuit_breaker.threshold"],
                    False,
                    False,
                ),
                (
                    "JWKS Key Rotation",
                    (
                        "Automated signing key rotation refreshes the JWKS endpoint every "
                        "15 minutes with a 24-hour dual-key overlap window."
                    ),
                    ["jwks.refresh_minutes"],
                    False,
                    False,
                ),
            ],
        )
    )

    # 5. Multi-hop chain: Doc A (k8s_postmortem) -> ERR_CACHE_POOL_904 -> Doc B (zero shared nouns!)
    docs.append(
        _make_doc(
            doc_id="doc-008",
            title="Postmortem: Order Worker Pod CrashLoop",
            doc_format=DocFormat.K8S_POSTMORTEM,
            service="order-worker",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Incident Root Cause",
                    (
                        "During peak flash sales, order-worker pods hit pod eviction and "
                        "emitted `ERR_CACHE_POOL_904` when upstream connections saturated."
                    ),
                    ["ERR_CACHE_POOL_904"],
                    False,
                    False,
                ),
            ],
        )
    )
    docs.append(
        _make_doc(
            doc_id="doc-009",
            title="Storage & Pool Diagnostics",
            doc_format=DocFormat.SECURITY_RUNBOOK,
            service="redis-cluster",
            version="v2",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Socket Pool Tuning",
                    (
                        "When `ERR_CACHE_POOL_904` triggers, set `redis.max_idle_conns=64` "
                        "and `pool.acquire_timeout_ms=150` to stabilize socket allocation."
                    ),
                    ["ERR_CACHE_POOL_904", "redis.max_idle_conns", "pool.acquire_timeout_ms"],
                    False,
                    False,
                ),
            ],
        )
    )

    # 6. Extra distractor docs for realistic TF-IDF / SVD subspaces
    for idx, (svc, topic) in enumerate(
        [
            ("inventory-service", "grpc.max_concurrent_streams set to 256 for warehouse sync"),
            ("notification-api", "webhook HMAC signature verification uses SHA-256"),
            ("search-indexer", "k8s pod termination grace period handles SIGTERM exit code 143"),
            ("analytics-db", "OOMKilled container exit code 137 occurs when heap exceeds 4GB"),
            ("edge-router", "HSTS strict transport security enforces TLS 1.3 redirect rules"),
            ("oauth-proxy", "PKCE code_verifier prevents authorization code interception"),
            ("queue-broker", "dead letter queue consumer retries max 3 times before parking"),
            ("metrics-collector", "Prometheus scrape interval defaults to 15s on port 9090"),
            ("audit-trail", "immutable ledger checksum appends SHA-512 merkle digest"),
            ("dns-resolver", "coredns negative cache TTL is configured to 30 seconds"),
            ("vault-kms", "envelope encryption rotates data keys every 90 days automatically"),
            ("session-store", "sticky cookie affinity uses signed HttpOnly session tokens"),
        ],
        start=10,
    ):
        docs.append(
            _make_doc(
                doc_id=f"doc-{idx:03d}",
                title=f"{svc} Operational Notes",
                doc_format=DocFormat.RFC,
                service=svc,
                version="v2",
                status=DocStatus.ACTIVE,
                sections=[("Operations", topic, [], False, False)],
            )
        )

    return docs


def test_tokenizer_preserves_engineering_symbols_and_subtokens() -> None:
    tokens = tokenize_text("ERR_FOO_123 foo.bar_baz X-Header-Name v2.1")
    assert "err_foo_123" in tokens
    assert "err" in tokens
    assert "foo" in tokens
    assert "123" in tokens
    assert "foo.bar_baz" in tokens
    assert "bar_baz" in tokens or "bar" in tokens
    assert "x-header-name" in tokens
    assert "v2.1" in tokens


def test_structure_aware_chunker_repeats_table_headers_and_keeps_code() -> None:
    corpus = _build_synthetic_corpus()
    doc1 = corpus[0]
    chunks = chunk_document_structure_aware(
        doc=doc1,
        engine_id=EngineId.HYBRID_RRF,
        max_chunk_chars=420,
        include_contextual_header=False,
    )
    table_chunks = [c for c in chunks if "| Code | HTTP |" in c.text]
    # Large table split across chunks should preserve header row in each split part
    assert len(table_chunks) >= 2
    code_chunks = [c for c in chunks if "def process_charge" in c.text]
    assert len(code_chunks) == 1
    assert code_chunks[0].text.strip().endswith("```")


def test_source_passage_overlap_rule() -> None:
    corpus = _build_synthetic_corpus()
    doc1 = corpus[0]
    p2 = doc1.passages[1]
    # 120 chars overlap inside long passage -> included even if < 45% of length
    ids = compute_source_passage_ids(doc1, p2.start_char, p2.start_char + 125)
    assert p2.passage_id in ids
    # Tiny 10-char graze -> excluded
    ids_small = compute_source_passage_ids(doc1, p2.start_char, p2.start_char + 10)
    assert p2.passage_id not in ids_small


@pytest.mark.asyncio
async def test_all_engines_implement_interface_and_return_valid_traces() -> None:
    corpus = _build_synthetic_corpus()
    engines = build_all_engines(corpus, default_tuning_config())
    assert set(engines.keys()) == set(EngineId)

    for engine_id, engine in engines.items():
        assert isinstance(engine, BaseRetrievalEngine)
        assert isinstance(engine, ENGINE_CLASSES[engine_id])
        trace = await engine.retrieve("What is ERR_PAY_4092?", top_k=5, mode=RuntimeMode.REPLAY)
        assert isinstance(trace, RetrievalTrace)
        assert trace.engine_id == engine_id
        assert len(trace.hits) >= 1
        assert 0.0 <= trace.faithfulness_score <= 1.0
        assert 0.0 <= trace.top_confidence <= 1.0
        assert trace.hits[0].scores.final_score >= 0.0
        if engine_id != EngineId.NAIVE_DENSE:
            assert len(trace.hits[0].citations) >= 1
        # Verify citation spans are valid substrings when present
        for hit in trace.hits:
            for cit in hit.citations:
                assert hit.text[cit.start_char : cit.end_char] == cit.matched_text


@pytest.mark.asyncio
async def test_hybrid_rrf_beats_naive_dense_on_exact_symbol_and_table() -> None:
    corpus = _build_synthetic_corpus()
    engines = build_all_engines(corpus, default_tuning_config())
    naive = engines[EngineId.NAIVE_DENSE]
    hybrid = engines[EngineId.HYBRID_RRF]

    q_sym = "What HTTP status and mitigation key correspond to ERR_PAY_4092?"
    t_naive = await naive.retrieve(q_sym, top_k=3)
    t_hybrid = await hybrid.retrieve(q_sym, top_k=3)

    assert "ERR_PAY_4092" in t_hybrid.hits[0].text
    assert "acquire_lease_or_throw" in t_hybrid.hits[0].text
    # Hybrid rank-1 directly hits ERR_PAY_4092; naive either misses rank-1 or lacks intact header
    hybrid_rank1_has_header = "| Code | HTTP |" in t_hybrid.hits[0].text
    naive_rank1_has_both = (
        "ERR_PAY_4092" in t_naive.hits[0].text and "| Code | HTTP |" in t_naive.hits[0].text
    )
    assert hybrid_rank1_has_header and not naive_rank1_has_both


@pytest.mark.asyncio
async def test_contextual_retrieval_beats_hybrid_when_table_omits_service_and_version() -> None:
    corpus = _build_synthetic_corpus()
    engines = build_all_engines(corpus, default_tuning_config())
    hybrid = engines[EngineId.HYBRID_RRF]
    contextual = engines[EngineId.CONTEXTUAL_RETRIEVAL]

    # Table body in doc-003 says only "| enterprise | 7444 | 2400 rps | 300 |" with zero mention
    # of "billing-worker" or "v2".
    query = "What is the enterprise rate limit for billing-worker v2?"
    t_hybrid = await hybrid.retrieve(query, top_k=1)
    t_ctx = await contextual.retrieve(query, top_k=1)

    assert t_ctx.hits[0].doc_id == "doc-003"
    assert "2400 rps" in t_ctx.hits[0].text
    assert t_ctx.hits[0].scores.final_score >= t_hybrid.hits[0].scores.final_score


@pytest.mark.asyncio
async def test_rerank_corrective_version_conflict_rewrite_and_abstention() -> None:
    corpus = _build_synthetic_corpus()
    engines = build_all_engines(corpus, default_tuning_config())
    naive = engines[EngineId.NAIVE_DENSE]
    rerank = engines[EngineId.RERANK_CORRECTIVE]

    # 1. Version conflict: doc-005 (v1 deprecated) has bloated overlap vs doc-006 (v2 active)
    q_ver = "What is the current auth-gateway authentication header and pagination parameter?"
    t_naive = await naive.retrieve(q_ver, top_k=3)
    t_rerank = await rerank.retrieve(q_ver, top_k=3)
    assert t_naive.hits[0].doc_id == "doc-005"  # naive falls into v1 lexical trap
    assert t_rerank.abstained is False
    assert t_rerank.hits[0].doc_id == "doc-006"
    assert "X-Auth-Signature-V2" in t_rerank.hits[0].text
    assert t_rerank.hits[0].scores.version_boost > 0.0

    # 2. Paraphrase conceptual query must NOT falsely abstain
    q_para = "How do we prevent thundering herd retry storms during database brownout?"
    t_para = await rerank.retrieve(q_para, top_k=3)
    assert t_para.abstained is False
    assert t_para.hits[0].doc_id == "doc-007"

    # 3. Conversational / acronym query triggers CRAG rewrite when initial confidence < trigger
    cfg_rw = default_tuning_config().model_copy(update={"rewrite_trigger_threshold": 0.85})
    rerank_rw = build_all_engines(corpus, cfg_rw)[EngineId.RERANK_CORRECTIVE]
    q_rw = "Can you explain OOM?"
    t_rw = await rerank_rw.retrieve(q_rw, top_k=3)
    assert t_rw.abstained is False
    assert t_rw.rewritten_query is not None
    assert t_rw.faithfulness_score >= 0.8

    # 4. Unanswerable fabricated v3 / ERR_FAKE_999 queries abstain cleanly
    for q_unans in [
        "Why does checkout-api emit ERR_FAKE_999 during v3 handshakes?",
        "What is the v3 gRPC quantum_teleport_timeout setting for auth-gateway?",
    ]:
        t_unans = await rerank.retrieve(q_unans, top_k=5)
        assert t_unans.abstained is True
        assert t_unans.rewritten_query is not None
        assert t_unans.faithfulness_score == 1.0
        assert t_unans.supported_claims == 0
        assert t_unans.total_claims == 0
        assert t_unans.abstention_reason is not None

    # 5. Active v1 RFC for a service with a v2 API_MIGRATION doc must NOT be penalized
    mixed_corpus = [
        *_build_synthetic_corpus(),
        _make_doc(
            doc_id="doc-030",
            title="Auth Gateway Session Revocation RFC",
            doc_format=DocFormat.RFC,
            service="auth-gateway",
            version="v1",
            status=DocStatus.ACTIVE,
            sections=[
                (
                    "Session Revocation",
                    (
                        "To revoke stolen session tokens immediately across auth-gateway edge "
                        "nodes, publish a short-lived revocation epoch to the distributed bloom "
                        "filter cache."
                    ),
                    ["revocation_epoch"],
                    False,
                    False,
                ),
            ],
        ),
    ]
    mixed_rerank = build_all_engines(mixed_corpus, default_tuning_config())[
        EngineId.RERANK_CORRECTIVE
    ]
    t_active_v1 = await mixed_rerank.retrieve(
        "How does auth-gateway revoke stolen session tokens immediately?", top_k=3
    )
    assert t_active_v1.abstained is False
    assert t_active_v1.hits[0].doc_id == "doc-030"
    assert t_active_v1.hits[0].scores.version_boost > 0.0

    # 6. Empty / punctuation-only / stopword-only queries must abstain cleanly
    for empty_q in ("", "   \t ", "???", "--- ||| ...", "what is the"):
        t_empty = await rerank.retrieve(empty_q, top_k=5)
        assert t_empty.abstained is True
        assert t_empty.top_confidence == 0.0
        assert t_empty.faithfulness_score == 1.0
        assert t_empty.supported_claims == 0
        assert t_empty.total_claims == 0


@pytest.mark.asyncio
async def test_graph_hybrid_discovers_2hop_zero_noun_overlap_passage() -> None:
    corpus = _build_synthetic_corpus()
    engines = build_all_engines(corpus, default_tuning_config())
    naive = engines[EngineId.NAIVE_DENSE]
    graph = engines[EngineId.GRAPH_HYBRID]

    # Query mentions "order-worker" and "pod eviction", sharing ZERO surface nouns with doc-009
    query = "What configuration parameters fix the order-worker pod eviction incident?"
    t_naive = await naive.retrieve(query, top_k=5)
    t_graph = await graph.retrieve(query, top_k=5)

    naive_docs = {h.doc_id for h in t_naive.hits}
    graph_docs = {h.doc_id for h in t_graph.hits}

    assert "doc-008" in graph_docs
    assert "doc-009" in graph_docs
    assert "doc-009" not in naive_docs
    assert len(t_graph.graph_hops) >= 1
    assert t_graph.hits[0].doc_id == "doc-008"  # Rank-1 direct hit preserved
    assert any(h.doc_id == "doc-009" and h.scores.graph_boost > 0.0 for h in t_graph.hits)
