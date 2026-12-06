"""Deterministic 300-query golden evaluation suite generator."""

from __future__ import annotations

from packages.contracts import DocFormat, DocStatus, Document, GoldenQuery, QueryCategory
from packages.corpus.generator import CORPUS_SEED, generate_corpus
from packages.corpus.templates import (
    MULTI_HOP_CHAINS,
    PAIRED_SERVICES,
    RFC_CONCEPTUAL_SCENARIOS,
    SERVICES,
)


def _index_docs(
    documents: list[Document],
) -> tuple[
    dict[tuple[str, DocFormat, DocStatus], Document],
    dict[str, dict[str, str]],
]:
    by_key: dict[tuple[str, DocFormat, DocStatus], Document] = {}
    passage_texts: dict[str, dict[str, str]] = {}
    for doc in documents:
        by_key[(doc.service, doc.doc_format, doc.status)] = doc
        passage_texts[doc.doc_id] = {p.passage_id: p.text for p in doc.passages}
    return by_key, passage_texts


def generate_golden_queries(
    documents: list[Document] | None = None,
    seed: int = CORPUS_SEED,
) -> list[GoldenQuery]:
    """Generate 300 unique GoldenQuery objects (50 per QueryCategory)."""
    docs = documents if documents is not None else generate_corpus(seed=seed)
    by_key, passage_texts = _index_docs(docs)

    # Index passages globally for validation
    all_passages: dict[str, str] = {}
    for doc in docs:
        for p in doc.passages:
            all_passages[p.passage_id] = p.text

    queries: list[GoldenQuery] = []
    q_counter = 1

    def next_qid() -> str:
        nonlocal q_counter
        qid = f"q-{q_counter:03d}"
        q_counter += 1
        return qid

    # ------------------------------------------------------------------
    # 1. EXACT_SYMBOL_LOOKUP (50)
    # ------------------------------------------------------------------
    # 20 primary_err queries (error_code_table #p2)
    for svc in SERVICES[:20]:
        doc = by_key[(svc.name, DocFormat.ERROR_CODE_TABLE, DocStatus.ACTIVE)]
        pid = doc.passages[1].passage_id  # #p2
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.EXACT_SYMBOL_LOOKUP,
                text=(
                    f"What HTTP status and circuit trigger condition correspond to "
                    f"error symbol {svc.primary_err}?"
                ),
                ground_truth_passage_ids=[pid],
                required_facts=[svc.primary_err, "503", str(svc.circuit_threshold)],
                expected_abstention=False,
                failure_trap=(
                    "Sliding-window chunking or LSA projection dilutes rare ERR_* symbol token"
                ),
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # 10 config_key queries (active rfc #p3)
    for svc in SERVICES[:10]:
        doc = by_key[(svc.name, DocFormat.RFC, DocStatus.ACTIVE)]
        pid = doc.passages[2].passage_id  # #p3
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.EXACT_SYMBOL_LOOKUP,
                text=(
                    f"Which integer ceiling is bound to `{svc.config_key}` and which metadata "
                    f"header is returned alongside it?"
                ),
                ground_truth_passage_ids=[pid],
                required_facts=[svc.config_key, str(svc.pool_cap), svc.header_name],
                expected_abstention=False,
                failure_trap=(
                    "Dotted config identifier split across code fence or diluted by dense"
                ),
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # 10 snake_fn queries (k8s_postmortem #p4)
    for svc in SERVICES[:10]:
        doc = by_key[(svc.name, DocFormat.K8S_POSTMORTEM, DocStatus.ACTIVE)]
        pid = doc.passages[3].passage_id  # #p4
        mem_mi = str(512 + svc.index * 32)
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.EXACT_SYMBOL_LOOKUP,
                text=(
                    f"In Kubernetes container telemetry, which exit code and memoryLimitMi "
                    f"accompanied failures inside `{svc.snake_fn}`?"
                ),
                ground_truth_passage_ids=[pid],
                required_facts=[svc.snake_fn, mem_mi],
                expected_abstention=False,
                failure_trap=(
                    "Snake_case function name inside YAML block split by naive fixed-size window"
                ),
                difficulty="medium",
                target_version="v2",
                hop_chain=[],
            )
        )

    # 10 camel_fn queries (security_runbook #p2)
    for svc in SERVICES[10:20]:
        doc = by_key[(svc.name, DocFormat.SECURITY_RUNBOOK, DocStatus.ACTIVE)]
        pid = doc.passages[1].passage_id  # #p2
        policy_tok = f"secops.{svc.code.lower()}.strict_mode"
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.EXACT_SYMBOL_LOOKUP,
                text=(
                    f"Which strict mode policy string is required when `{svc.camel_fn}` "
                    f"executes during runtime edge hardening?"
                ),
                ground_truth_passage_ids=[pid],
                required_facts=[svc.camel_fn, policy_tok],
                expected_abstention=False,
                failure_trap=(
                    "CamelCase symbol missed by naive dense tokenizer without symbol preservation"
                ),
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # ------------------------------------------------------------------
    # 2. TABLE_NUMERIC (50)
    # ------------------------------------------------------------------
    # 24 standard-tier queries on error_code_table #p3 (body omits service name!)
    for svc in SERVICES:
        doc = by_key[(svc.name, DocFormat.ERROR_CODE_TABLE, DocStatus.ACTIVE)]
        pid = doc.passages[2].passage_id  # #p3
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.TABLE_NUMERIC,
                text=(
                    f"In the SLA & Connection Pool Limits table for {svc.name}, what are the "
                    f"standard tier Idle Timeout (ms) and Pool Cap values?"
                ),
                ground_truth_passage_ids=[pid],
                required_facts=["standard", str(svc.idle_timeout_ms), str(svc.pool_cap)],
                expected_abstention=False,
                failure_trap=(
                    "Table passage omits service name inside rows; naive/hybrid without "
                    "contextual header confuse tables across 24 services"
                ),
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # 24 burst/critical-tier queries on error_code_table #p3
    for svc in SERVICES:
        doc = by_key[(svc.name, DocFormat.ERROR_CODE_TABLE, DocStatus.ACTIVE)]
        pid = doc.passages[2].passage_id  # #p3
        if svc.index % 2 == 0:
            text = (
                f"For {svc.name} in the SLA & Connection Pool Limits matrix, what are the "
                f"critical tier Port and SLA P99 (ms) numbers?"
            )
            facts = ["critical", str(svc.port), str(svc.sla_p99_ms)]
        else:
            text = (
                f"For {svc.name} in the SLA & Connection Pool Limits matrix, what are the "
                f"burst tier Rate Limit (req/s) and Burst Quota limits?"
            )
            facts = ["burst", str(svc.rate_limit_rps + 120), str(svc.burst_quota + 200)]
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.TABLE_NUMERIC,
                text=text,
                ground_truth_passage_ids=[pid],
                required_facts=facts,
                expected_abstention=False,
                failure_trap=(
                    "Multi-row pipe table loses header alignment or service context in chunking"
                ),
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # 2 enterprise-tier queries on api_migration v2 #p3
    for svc in PAIRED_SERVICES[:2]:
        doc = by_key[(svc.name, DocFormat.API_MIGRATION, DocStatus.ACTIVE)]
        pid = doc.passages[2].passage_id  # #p3
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.TABLE_NUMERIC,
                text=(
                    f"In the active v2 Rate Limit & Quota Policy table for {svc.name}, "
                    f"what enterprise req/s quota and burst ceiling are specified?"
                ),
                ground_truth_passage_ids=[pid],
                required_facts=[
                    "enterprise",
                    f"{svc.rate_limit_rps + 120} req/s",
                    f"burst {svc.burst_quota + 90}",
                ],
                expected_abstention=False,
                failure_trap="Table omits service/version inside body and risks v1/v2 collision",
                difficulty="adversarial",
                target_version="v2",
                hop_chain=[],
            )
        )

    # ------------------------------------------------------------------
    # 3. MULTI_HOP_REASONING (50)
    # ------------------------------------------------------------------
    for chain in MULTI_HOP_CHAINS:
        src_doc = by_key[(chain.source_service, chain.source_format, DocStatus.ACTIVE)]
        tgt_doc = by_key[(chain.target_service, chain.target_format, DocStatus.ACTIVE)]

        hop1_pid: str | None = None
        for p in src_doc.passages:
            if chain.bridge_err in p.text:
                hop1_pid = p.passage_id
                break
        hop2_pid: str | None = None
        for p in tgt_doc.passages:
            if chain.bridge_err in p.text and chain.mitigation_param in p.text:
                hop2_pid = p.passage_id
                break

        if hop1_pid is None or hop2_pid is None:
            raise AssertionError(f"Failed to locate multi-hop passages for chain {chain.chain_id}")

        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.MULTI_HOP_REASONING,
                text=chain.query_text,
                ground_truth_passage_ids=[hop1_pid, hop2_pid],
                required_facts=[chain.bridge_err, chain.mitigation_param, chain.mitigation_cmd],
                expected_abstention=False,
                failure_trap=chain.failure_trap,
                difficulty="adversarial",
                target_version="v2",
                hop_chain=[chain.source_service, chain.bridge_err, chain.target_service],
            )
        )

    # ------------------------------------------------------------------
    # 4. VERSION_CONFLICT (50)
    # ------------------------------------------------------------------
    for svc in PAIRED_SERVICES:
        v2_doc = by_key[(svc.name, DocFormat.API_MIGRATION, DocStatus.ACTIVE)]
        # 4 attributes per paired service = 48 queries
        attr_specs = [
            (
                v2_doc.passages[1].passage_id,
                (
                    f"What is the active v2 authentication request header required by "
                    f"{svc.name} on `{svc.endpoint_base}`?"
                ),
                [svc.v2_auth_header],
                (
                    "Deprecated v1 spec shares endpoint path and service tokens with "
                    "higher legacy repetition"
                ),
            ),
            (
                v2_doc.passages[2].passage_id,
                f"Which active v2 standard rate-limit quota policy applies to {svc.name}?",
                [svc.v2_rate_limit],
                "v1 rate-limit table shares identical headers/tiers without version string in rows",
            ),
            (
                v2_doc.passages[3].passage_id,
                f"What pagination cursor strategy does the active v2 {svc.name} API require?",
                [svc.v2_pagination],
                "v1 offset pagination shares identical section title and YAML structure",
            ),
            (
                v2_doc.passages[3].passage_id,
                (
                    f"Which retry and backoff profile is mandated by the current "
                    f"v2 {svc.name} specification?"
                ),
                [svc.v2_retry_policy],
                "v1 fixed retry spec competes strongly on lexical overlap with v2 backoff policy",
            ),
        ]
        for pid, q_text, facts, trap in attr_specs:
            queries.append(
                GoldenQuery(
                    query_id=next_qid(),
                    category=QueryCategory.VERSION_CONFLICT,
                    text=q_text,
                    ground_truth_passage_ids=[pid],
                    required_facts=facts,
                    expected_abstention=False,
                    failure_trap=trap,
                    difficulty="hard",
                    target_version="v2",
                    hop_chain=[],
                )
            )

    # + 2 TLS/payload schema queries for first 2 paired services = 50 total
    for svc in PAIRED_SERVICES[:2]:
        v2_doc = by_key[(svc.name, DocFormat.API_MIGRATION, DocStatus.ACTIVE)]
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.VERSION_CONFLICT,
                text=(
                    f"What TLS transport and payload envelope profile is required by "
                    f"active v2 {svc.name}?"
                ),
                ground_truth_passage_ids=[v2_doc.passages[4].passage_id],
                required_facts=[svc.v2_tls_payload],
                expected_abstention=False,
                failure_trap="Deprecated v1 TLSv1.2 section shares payload envelope keywords",
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # ------------------------------------------------------------------
    # 5. PARAPHRASE_CONCEPTUAL (50)
    # ------------------------------------------------------------------
    # 24 from security_runbook #p3
    for svc in SERVICES:
        doc = by_key[(svc.name, DocFormat.SECURITY_RUNBOOK, DocStatus.ACTIVE)]
        pid = doc.passages[2].passage_id  # #p3
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.PARAPHRASE_CONCEPTUAL,
                text=svc.paraphrase_question,
                ground_truth_passage_ids=[pid],
                required_facts=list(svc.paraphrase_facts),
                expected_abstention=False,
                failure_trap=svc.paraphrase_trap,
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # 26 from active RFCs (#p2 for slot 0, #p4 for slot 1)
    for scen in RFC_CONCEPTUAL_SCENARIOS:
        svc = SERVICES[scen.service_index]
        doc = by_key[(svc.name, DocFormat.RFC, DocStatus.ACTIVE)]
        p_idx = 1 if scen.slot == 0 else 3
        pid = doc.passages[p_idx].passage_id
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.PARAPHRASE_CONCEPTUAL,
                text=scen.question,
                ground_truth_passage_ids=[pid],
                required_facts=list(scen.facts),
                expected_abstention=False,
                failure_trap=scen.failure_trap,
                difficulty="hard",
                target_version="v2",
                hop_chain=[],
            )
        )

    # ------------------------------------------------------------------
    # 6. UNANSWERABLE_ABSTENTION (50)
    # ------------------------------------------------------------------
    for i in range(18):
        svc = SERVICES[i]
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.UNANSWERABLE_ABSTENTION,
                text=(
                    f"What is the v3 GraphQL federation burst quota and schema directive "
                    f"for {svc.name}?"
                ),
                ground_truth_passage_ids=[],
                required_facts=[],
                expected_abstention=True,
                failure_trap=(
                    "References non-existent v3 GraphQL federation spec absent from corpus"
                ),
                difficulty="adversarial",
                target_version=None,
                hop_chain=[],
            )
        )

    for i in range(16):
        svc = SERVICES[i]
        fake_err = f"ERR_QNT_{9901 + i}"
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.UNANSWERABLE_ABSTENTION,
                text=(
                    f"What remediation configuration parameter resolves {fake_err} "
                    f"in {svc.name} under MTLS mode?"
                ),
                ground_truth_passage_ids=[],
                required_facts=[],
                expected_abstention=True,
                failure_trap=(
                    f"Non-existent error code {fake_err} paired with real service {svc.name}"
                ),
                difficulty="adversarial",
                target_version=None,
                hop_chain=[],
            )
        )

    for i in range(16):
        svc = SERVICES[8 + i]
        if i % 2 == 0:
            q_text = (
                f"What WebAssembly sandbox memory limit in MB does {svc.name} enforce "
                f"for v4 runtime plugin filters?"
            )
            trap = "Fabricated v4 WebAssembly sandbox limit absent from all runbooks and RFCs"
        else:
            q_text = (
                f"What CUDA GPU tensor batching latency SLA in microseconds is configured "
                f"for {svc.name} RBAC checks?"
            )
            trap = "Fabricated CUDA GPU SLA metric paired with real service and RBAC acronym"
        queries.append(
            GoldenQuery(
                query_id=next_qid(),
                category=QueryCategory.UNANSWERABLE_ABSTENTION,
                text=q_text,
                ground_truth_passage_ids=[],
                required_facts=[],
                expected_abstention=True,
                failure_trap=trap,
                difficulty="adversarial",
                target_version=None,
                hop_chain=[],
            )
        )

    assert len(queries) == 300
    _validate_suite(queries, all_passages)
    return queries


def _validate_suite(queries: list[GoldenQuery], all_passages: dict[str, str]) -> None:
    seen_texts: set[str] = set()
    for q in queries:
        if q.text in seen_texts:
            raise AssertionError(f"Duplicate query text: {q.text}")
        seen_texts.add(q.text)
        if q.expected_abstention:
            if q.ground_truth_passage_ids or q.required_facts:
                raise AssertionError(f"Unanswerable query {q.query_id} has non-empty ground truth")
        else:
            concat = "\n".join(all_passages[pid] for pid in q.ground_truth_passage_ids)
            for fact in q.required_facts:
                if fact not in concat:
                    raise AssertionError(
                        f"Required fact {fact!r} missing from ground-truth passages of {q.query_id}"
                    )
