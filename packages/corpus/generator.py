"""Deterministic 120-document technical engineering corpus generator."""

from __future__ import annotations

import random

from packages.contracts import DocFormat, DocStatus, Document, PassageSpan
from packages.corpus.templates import (
    CHAINS_BY_SOURCE,
    CHAINS_BY_TARGET,
    PAIRED_SERVICES,
    RFC_SCENARIO_BY_KEY,
    SERVICES,
    ServiceSpec,
)

CORPUS_SEED = 20261205


def _assemble_document(
    *,
    doc_id: str,
    title: str,
    doc_format: DocFormat,
    service: str,
    version: str,
    status: DocStatus,
    effective_date: str,
    supersedes_doc_id: str | None,
    tags: list[str],
    sections: list[tuple[str, str, list[str], bool, bool]],
) -> Document:
    """Assemble a Document from 4-6 sections with exact PassageSpan character offsets."""
    passages: list[PassageSpan] = []
    offset = 0
    for idx, (sec_title, body, symbols, is_table, has_code) in enumerate(sections, start=1):
        clean_body = body.strip()
        start_char = offset
        end_char = start_char + len(clean_body)
        passages.append(
            PassageSpan(
                passage_id=f"{doc_id}#p{idx}",
                doc_id=doc_id,
                section_title=sec_title,
                start_char=start_char,
                end_char=end_char,
                text=clean_body,
                symbols=symbols,
                is_table=is_table,
                has_code_block=has_code,
            )
        )
        offset = end_char + 2  # "\n\n" separator

    content = "\n\n".join(p.text for p in passages)
    doc = Document(
        doc_id=doc_id,
        title=title,
        doc_format=doc_format,
        service=service,
        version=version,
        status=status,
        effective_date=effective_date,
        supersedes_doc_id=supersedes_doc_id,
        tags=tags,
        content=content,
        passages=passages,
    )
    for p in doc.passages:
        if doc.content[p.start_char : p.end_char] != p.text:
            raise AssertionError(f"Span mismatch in {p.passage_id}")
    return doc


def _build_api_migration_pair(
    svc: ServiceSpec,
    v1_doc_id: str,
    v2_doc_id: str,
    rng: random.Random,
) -> tuple[Document, Document]:
    v1_month = rng.randint(1, 5)
    v2_month = rng.randint(7, 11)
    v1_date = f"2025-{v1_month:02d}-14"
    v2_date = f"2026-{v2_month:02d}-01"

    v1_sections: list[tuple[str, str, list[str], bool, bool]] = [
        (
            "Overview & Deprecation Notice",
            (
                f"# {svc.name} API Migration Spec (v1 Legacy)\n\n"
                f"> DEPRECATED in v2.0 — superseded by {v2_doc_id}. Legacy v1 traffic on "
                f"`{svc.endpoint_base}` for {svc.name} remains frozen for compatibility audits.\n\n"
                f"This legacy {svc.name} contract covers {svc.domain} endpoints under "
                f"`{svc.endpoint_base}`. "
                f"Clients calling {svc.name} v1 must migrate before legacy gateway retirement."
            ),
            [svc.endpoint_base, v2_doc_id],
            False,
            False,
        ),
        (
            "Authentication & Request Headers",
            (
                f"## Authentication & Request Headers\n\n"
                f"Legacy v1 requests require the static shared secret header "
                f"`{svc.v1_auth_header}` "
                f"validated at the ingress edge before routing to `{svc.endpoint_base}`.\n\n"
                f"```json\n"
                f"{{\n"
                f'  "auth_header": "{svc.v1_auth_header}",\n'
                f'  "token_mode": "static_hmac_v1",\n'
                f'  "endpoint": "{svc.endpoint_base}"\n'
                f"}}\n"
                f"```"
            ),
            [svc.v1_auth_header, svc.endpoint_base],
            False,
            True,
        ),
        (
            "Rate Limit & Quota Policy",
            (
                "## Rate Limit & Quota Policy\n\n"
                "| Tier | Quota Policy | Enforcement Scope | Burst Handling |\n"
                "| --- | --- | --- | --- |\n"
                f"| standard | {svc.v1_rate_limit} | legacy ingress bucket | hard drop 429 |\n"
                f"| partner | {svc.v1_rate_limit} | static CIDR whitelist | queue 100ms |"
            ),
            [svc.v1_rate_limit],
            True,
            False,
        ),
        (
            "Pagination & Retry Semantics",
            (
                "## Pagination & Retry Semantics\n\n"
                f"### Cursor Strategy\n"
                f"List calls use numeric offset parameter `{svc.v1_pagination}` and client-side "
                f"retry profile `{svc.v1_retry_policy}`.\n\n"
                f"```yaml\n"
                f"pagination:\n"
                f"  mode: {svc.v1_pagination}\n"
                f"retry:\n"
                f"  policy: {svc.v1_retry_policy}\n"
                f"```"
            ),
            [svc.v1_pagination, svc.v1_retry_policy],
            False,
            True,
        ),
        (
            "TLS Transport & Payload Envelope",
            (
                "## TLS Transport & Payload Envelope\n\n"
                f"Transport accepts `{svc.v1_tls_payload}` without mutual client certificates.\n\n"
                f"```json\n"
                f'{{"transport_profile": "{svc.v1_tls_payload}", "envelope": "flat_v1"}}\n'
                f"```"
            ),
            [svc.v1_tls_payload],
            False,
            True,
        ),
    ]

    v2_sections: list[tuple[str, str, list[str], bool, bool]] = [
        (
            "Overview & Active Specification",
            (
                f"# {svc.name} API Migration Spec (v2 Active)\n\n"
                f"> ACTIVE in v2.0 — supersedes {v1_doc_id}.\n\n"
                f"Authoritative v2 specification for {svc.name} ({svc.domain}) on "
                f"`{svc.endpoint_base}`."
            ),
            [svc.endpoint_base, v1_doc_id],
            False,
            False,
        ),
        (
            "Authentication & Request Headers",
            (
                "## Authentication & Request Headers\n\n"
                f"Callers must send asymmetric signature header `{svc.v2_auth_header}` with "
                f"short-lived bearer assertions on `{svc.endpoint_base}`.\n\n"
                f"```json\n"
                f"{{\n"
                f'  "auth_header": "{svc.v2_auth_header}",\n'
                f'  "token_mode": "ed25519_mtls_v2",\n'
                f'  "endpoint": "{svc.endpoint_base}"\n'
                f"}}\n"
                f"```"
            ),
            [svc.v2_auth_header, svc.endpoint_base],
            False,
            True,
        ),
        (
            "Rate Limit & Quota Policy",
            (
                "## Rate Limit & Quota Policy\n\n"
                "| Tier | Quota Policy | Enforcement Scope | Burst Handling |\n"
                "| --- | --- | --- | --- |\n"
                f"| standard | {svc.v2_rate_limit} | distributed token bucket "
                f"| adaptive 429 + Retry-After |\n"
                f"| enterprise | {svc.rate_limit_rps + 120} req/s | dedicated tenant slice "
                f"| burst {svc.burst_quota + 90} |"
            ),
            [svc.v2_rate_limit, str(svc.rate_limit_rps + 120)],
            True,
            False,
        ),
        (
            "Pagination & Retry Semantics",
            (
                "## Pagination & Retry Semantics\n\n"
                f"### Cursor Strategy\n"
                f"Keyset pagination enforces opaque cursor `{svc.v2_pagination}` and backoff "
                f"policy `{svc.v2_retry_policy}`.\n\n"
                f"```yaml\n"
                f"pagination:\n"
                f"  mode: {svc.v2_pagination}\n"
                f"retry:\n"
                f"  policy: {svc.v2_retry_policy}\n"
                f"```"
            ),
            [svc.v2_pagination, svc.v2_retry_policy],
            False,
            True,
        ),
        (
            "TLS Transport & Payload Envelope",
            (
                "## TLS Transport & Payload Envelope\n\n"
                f"All callers must negotiate `{svc.v2_tls_payload}` with strict schema "
                f"envelope validation.\n\n"
                f"```json\n"
                f'{{"transport_profile": "{svc.v2_tls_payload}", "envelope": "signed_v2"}}\n'
                f"```"
            ),
            [svc.v2_tls_payload],
            False,
            True,
        ),
    ]

    doc_v1 = _assemble_document(
        doc_id=v1_doc_id,
        title=f"{svc.name} API Migration Spec v1",
        doc_format=DocFormat.API_MIGRATION,
        service=svc.name,
        version="v1",
        status=DocStatus.DEPRECATED,
        effective_date=v1_date,
        supersedes_doc_id=None,
        tags=[svc.name, "api-migration", "v1", "deprecated"],
        sections=v1_sections,
    )
    doc_v2 = _assemble_document(
        doc_id=v2_doc_id,
        title=f"{svc.name} API Migration Spec v2",
        doc_format=DocFormat.API_MIGRATION,
        service=svc.name,
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date=v2_date,
        supersedes_doc_id=v1_doc_id,
        tags=[svc.name, "api-migration", "v2", "active"],
        sections=v2_sections,
    )
    return doc_v1, doc_v2


def _build_rfc_doc(
    *,
    doc_id: str,
    svc: ServiceSpec,
    version: str,
    status: DocStatus,
    supersedes_doc_id: str | None,
    superseded_by_doc_id: str | None,
    rng: random.Random,
) -> Document:
    date_str = (
        f"2025-{rng.randint(2, 6):02d}-10"
        if status == DocStatus.DEPRECATED
        else f"2026-{rng.randint(1, 11):02d}-18"
    )

    if status == DocStatus.DEPRECATED:
        banner = (
            f"> DEPRECATED in v2.0 — superseded by {superseded_by_doc_id}. "
            f"Retained for historical protocol reference only."
        )
        p1_body = (
            f"# RFC-{100 + svc.index}: {svc.name} Legacy Protocol Design (v1)\n\n"
            f"{banner}\n\n"
            f"Legacy architecture note for {svc.name} covering {svc.domain} and "
            f"upstream `{svc.upstream}`."
        )
        p2_title = "Legacy Transport Assumptions"
        p2_body = (
            "## Legacy Transport Assumptions\n\n"
            "Legacy workers opened unpooled short-lived sockets with static 5000ms blocking "
            "timeouts and synchronous single-threaded retries."
        )
        p2_syms: list[str] = []
        p3_title = "Deprecated Serialization Notes"
        p3_body = (
            "## Deprecated Serialization Notes\n\n"
            "Payloads relied on unversioned JSON structs without schema registry checksum headers."
        )
        p3_syms = []
        p4_title = "Legacy Failure Handling"
        p4_body = (
            "## Legacy Failure Handling\n\n"
            "On upstream stalls, pods emitted generic HTTP 500 responses without structured "
            "backoff hints."
        )
        p4_syms = []
        p5_title = "Migration Exit Criteria"
        p5_body = (
            "## Migration Exit Criteria\n\n"
            f"All traffic must move to `{superseded_by_doc_id}` prior to Q4 cluster upgrade."
        )
        p5_syms = [superseded_by_doc_id] if superseded_by_doc_id else []
        p5_code = False
    elif status == DocStatus.DRAFT:
        p1_body = (
            f"# RFC-{300 + svc.index}: {svc.name} Next-Gen Telemetry Proposal (Draft)\n\n"
            f"> DRAFT — Exploratory architecture note for {svc.name}; not yet ratified for "
            f"production.\n\n"
            f"Discusses future eBPF socket tracing experiments for {svc.domain}."
        )
        p2_title = "Proposed eBPF Ring Buffer"
        p2_body = (
            "## Proposed eBPF Ring Buffer\n\n"
            "Evaluates kernel-space socket metadata capture overhead under synthetic load."
        )
        p2_syms = []
        p3_title = "Open Design Questions"
        p3_body = (
            "## Open Design Questions\n\n"
            "Benchmarks across ARM64 nodes remain pending before formal RFC acceptance."
        )
        p3_syms = []
        p4_title = "Prototype Configuration"
        p4_body = (
            "## Prototype Configuration\n\n"
            "```yaml\nexperimental:\n  ebpf_ring_pages: 16\n```"
        )
        p4_syms = []
        p5_title = "Rollout Prerequisites"
        p5_body = (
            "## Rollout Prerequisites\n\n"
            "Requires Linux kernel 6.6+ and production SRE sign-off."
        )
        p5_syms = []
        p5_code = False
    else:
        # ACTIVE v2 RFC
        sup_note = (
            f"> ACTIVE RFC (v2) — supersedes {supersedes_doc_id}.\n\n"
            if supersedes_doc_id
            else ""
        )
        p1_body = (
            f"# RFC-{200 + svc.index}: {svc.name} Production Resilience Spec\n\n"
            f"{sup_note}"
            f"Normative architecture specification for {svc.name} ({svc.domain}) integrating "
            f"with `{svc.upstream}`."
        )
        scen0 = RFC_SCENARIO_BY_KEY.get((svc.index, 0))
        if scen0:
            p2_title = scen0.section_title
            # Deliberately omit svc.name inside body so contextual_retrieval disambiguates
            p2_body = f"## {scen0.section_title}\n\n{scen0.body}"
            p2_syms = list(scen0.facts)
        else:
            p2_title = "Service Resilience Guarantees"
            p2_body = (
                "## Service Resilience Guarantees\n\n"
                "Enforces bounded queue depth, deterministic timeouts, and SLO isolation."
            )
            p2_syms = []

        p3_title = "Control Plane & Header Contract"
        p3_body = (
            "## Control Plane & Header Contract\n\n"
            f"Runtime configuration binds `{svc.config_key}` to enforce stream concurrency "
            f"limits and propagates correlation header `{svc.header_name}` across gRPC.\n\n"
            f"```python\n"
            f"def configure_runtime(cfg):\n"
            f'    cfg["{svc.config_key}"] = {svc.pool_cap}\n'
            f'    return "{svc.header_name}"\n'
            f"```"
        )
        p3_syms = [svc.config_key, svc.header_name]

        scen1 = RFC_SCENARIO_BY_KEY.get((svc.index, 1))
        if scen1:
            p4_title = scen1.section_title
            p4_body = f"## {scen1.section_title}\n\n{scen1.body}"
            p4_syms = list(scen1.facts)
        else:
            p4_title = "Operational Telemetry & SLOs"
            p4_body = (
                "## Operational Telemetry & SLOs\n\n"
                "Exports OpenTelemetry histograms, RBAC audit events, and HSTS transport "
                "metrics every 15s."
            )
            p4_syms = []

        rfc_chains = CHAINS_BY_SOURCE.get((svc.name, DocFormat.RFC), [])
        if rfc_chains:
            c = rfc_chains[0]
            p5_title = c.condition_title
            p5_body = (
                f"## {c.condition_title}\n\n"
                f"{c.condition_narrative}\n\n"
                f"```yaml\n"
                f"upstream_dependency: {c.target_service}\n"
                f"emitted_fault: {c.bridge_err}\n"
                f"config_reference: {c.bridge_cfg}\n"
                f"```"
            )
            p5_syms = [c.bridge_err, c.bridge_cfg, c.target_service]
            p5_code = True
        else:
            p5_title = "Compliance & Audit Verification"
            p5_body = (
                "## Compliance & Audit Verification\n\n"
                "Quarterly chaos drills verify MTLS handshake rotation, RBAC policy enforcement, "
                "and SLO error budgets."
            )
            p5_syms = []
            p5_code = False

    sections: list[tuple[str, str, list[str], bool, bool]] = [
        ("RFC Overview & Status", p1_body, [svc.upstream], False, False),
        (p2_title, p2_body, p2_syms, False, False),
        (p3_title, p3_body, p3_syms, False, status == DocStatus.ACTIVE),
        (p4_title, p4_body, p4_syms, False, status == DocStatus.DRAFT),
        (p5_title, p5_body, p5_syms, False, p5_code),
    ]
    rfc_num = 100 + svc.index if status == DocStatus.DEPRECATED else 200 + svc.index
    return _assemble_document(
        doc_id=doc_id,
        title=f"RFC-{rfc_num}: {svc.name} Spec",
        doc_format=DocFormat.RFC,
        service=svc.name,
        version=version,
        status=status,
        effective_date=date_str,
        supersedes_doc_id=supersedes_doc_id,
        tags=[svc.name, "rfc", version, status.value],
        sections=sections,
    )


def _build_k8s_postmortem(doc_id: str, svc: ServiceSpec, rng: random.Random) -> Document:
    exit_code = 137 if svc.index % 2 == 0 else 143
    reason = "OOMKilled" if exit_code == 137 else "CrashLoopBackOff"
    day = rng.randint(10, 27)
    mttr = 18 + (svc.index % 7) * 6

    chains = CHAINS_BY_SOURCE.get((svc.name, DocFormat.K8S_POSTMORTEM), [])
    chain_a = chains[0]
    chain_b = chains[1]

    sections: list[tuple[str, str, list[str], bool, bool]] = [
        (
            "Incident Summary & Timeline",
            (
                f"# Kubernetes Incident Postmortem: {svc.name} ({reason})\n\n"
                f"- **Service**: `{svc.name}` | **Version**: `v2` | **Pod Exit Code**: "
                f"`{exit_code}` ({reason})\n"
                f"- **Date**: `2026-09-{day:02d}` | **MTTR**: `{mttr}m` | **Upstream**: "
                f"`{svc.upstream}`\n\n"
                f"Pods in namespace `prod-{svc.code.lower()}` experienced cascading restarts "
                f"affecting {svc.domain}."
            ),
            [str(exit_code), reason, svc.upstream],
            False,
            False,
        ),
        (
            chain_a.condition_title,
            (
                f"## {chain_a.condition_title}\n\n"
                f"{chain_a.condition_narrative}"
            ),
            [chain_a.bridge_err, chain_a.bridge_cfg, chain_a.target_service],
            False,
            False,
        ),
        (
            chain_b.condition_title,
            (
                f"## {chain_b.condition_title}\n\n"
                f"{chain_b.condition_narrative}"
            ),
            [chain_b.bridge_err, chain_b.bridge_cfg, chain_b.target_service],
            False,
            False,
        ),
        (
            "Diagnostic Container & Handler Telemetry",
            (
                "## Diagnostic Container & Handler Telemetry\n\n"
                f"Pod probes flagged `lastState.terminated.exitCode={exit_code}` inside "
                f"`{svc.snake_fn}` "
                f"during lock acquisition.\n\n"
                f"```yaml\n"
                f"container: {svc.name}\n"
                f"terminationReason: {reason}\n"
                f"handlerSymbol: {svc.snake_fn}\n"
                f"memoryLimitMi: {512 + svc.index * 32}\n"
                f"```"
            ),
            [svc.snake_fn, str(exit_code)],
            False,
            True,
        ),
        (
            "Action Items & SLO Follow-Up",
            (
                "## Action Items & SLO Follow-Up\n\n"
                "Updated PodDisruptionBudget (PDB) alerts, tightened HPA cooldown windows, and "
                "scheduled weekly game-day verification for SLO burn-rate thresholds."
            ),
            ["PDB", "SLO", "HPA"],
            False,
            False,
        ),
    ]
    return _assemble_document(
        doc_id=doc_id,
        title=f"K8s Postmortem: {svc.name} Exit {exit_code} ({reason})",
        doc_format=DocFormat.K8S_POSTMORTEM,
        service=svc.name,
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date=f"2026-09-{day:02d}",
        supersedes_doc_id=None,
        tags=[svc.name, "k8s-postmortem", reason.lower(), f"exit-{exit_code}"],
        sections=sections,
    )


def _build_error_code_table(doc_id: str, svc: ServiceSpec) -> Document:
    inbound_chains = CHAINS_BY_TARGET.get((svc.name, DocFormat.ERROR_CODE_TABLE), [])
    chain_rows = "\n".join(
        f"| {c.bridge_err} | {c.bridge_cfg} | {c.mitigation_param} | `{c.mitigation_cmd}` |"
        for c in inbound_chains
    )
    if not chain_rows:
        chain_rows = (
            f"| ERR_{svc.code}_NONE | {svc.config_key} | "
            f"{svc.config_key}={svc.pool_cap} | `rbctl status` |"
        )
    chain_syms = [
        s for c in inbound_chains for s in (c.bridge_err, c.bridge_cfg, c.mitigation_param)
    ]

    # Deliberately omit svc.name, doc title, and version inside p2, p3, p4 bodies so
    # naive_dense/hybrid_rrf face cross-service disambiguation ambiguity while
    # contextual_retrieval (with prepended header) wins cleanly.
    sections: list[tuple[str, str, list[str], bool, bool]] = [
        (
            "Service Error Reference Overview",
            (
                f"# {svc.name} Error Code & SLA Reference (v2)\n\n"
                f"Authoritative operational reference for `{svc.name}` (`v2`, active). "
                f"Covers {svc.domain} fault diagnostics, connection limits, and remediation tables."
            ),
            [],
            False,
            False,
        ),
        (
            "Primary Fault Code Matrix",
            (
                "## Primary Fault Code Matrix\n\n"
                "| Error Code | HTTP Status | Trigger Condition | Remediation Action |\n"
                "| --- | --- | --- | --- |\n"
                f"| {svc.primary_err} | 503 | Lease pool contention above threshold "
                f"{svc.circuit_threshold} | Drain idle sockets and reset circuit epoch |\n"
                f"| {svc.secondary_err} | 429 | Burst ceiling exceeded beyond "
                f"{svc.burst_quota} | Back off {svc.backoff_base_ms}ms with full jitter |"
            ),
            [svc.primary_err, svc.secondary_err],
            True,
            False,
        ),
        (
            "SLA & Connection Pool Limits",
            (
                "## SLA & Connection Pool Limits\n\n"
                "| Tier | Pool Cap | Idle Timeout (ms) | Circuit Threshold | "
                "Rate Limit (req/s) | Burst Quota | Backoff Base (ms) | Port | "
                "SLA P99 (ms) | Retry Cap |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                f"| standard | {svc.pool_cap} | {svc.idle_timeout_ms} | "
                f"{svc.circuit_threshold} | {svc.rate_limit_rps} | {svc.burst_quota} | "
                f"{svc.backoff_base_ms} | {svc.port} | {svc.sla_p99_ms} | {svc.retry_cap} |\n"
                f"| burst | {svc.pool_cap + 16} | {svc.idle_timeout_ms + 400} | "
                f"{svc.circuit_threshold + 3} | {svc.rate_limit_rps + 120} | "
                f"{svc.burst_quota + 200} | {svc.backoff_base_ms + 40} | {svc.port} | "
                f"{svc.sla_p99_ms + 30} | {svc.retry_cap + 1} |\n"
                f"| critical | {svc.pool_cap + 32} | {svc.idle_timeout_ms + 800} | "
                f"{svc.circuit_threshold + 6} | {svc.rate_limit_rps + 240} | "
                f"{svc.burst_quota + 400} | {svc.backoff_base_ms + 80} | {svc.port} | "
                f"{svc.sla_p99_ms + 60} | {svc.retry_cap + 2} |"
            ),
            [str(svc.pool_cap), str(svc.idle_timeout_ms), str(svc.sla_p99_ms), str(svc.port)],
            True,
            False,
        ),
        (
            "Downstream Fault Remediation Matrix",
            (
                "## Downstream Fault Remediation Matrix\n\n"
                "| Error Code | Config Key | Mitigation Parameter | CLI Command |\n"
                "| --- | --- | --- | --- |\n"
                f"{chain_rows}"
            ),
            chain_syms,
            True,
            False,
        ),
    ]
    return _assemble_document(
        doc_id=doc_id,
        title=f"{svc.name} Error Code & SLA Table",
        doc_format=DocFormat.ERROR_CODE_TABLE,
        service=svc.name,
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date="2026-10-05",
        supersedes_doc_id=None,
        tags=[svc.name, "error-codes", "sla-table", "v2"],
        sections=sections,
    )


def _build_security_runbook(doc_id: str, svc: ServiceSpec) -> Document:
    inbound_chains = CHAINS_BY_TARGET.get((svc.name, DocFormat.SECURITY_RUNBOOK), [])
    if inbound_chains:
        chain_blocks = []
        chain_syms: list[str] = []
        for c in inbound_chains:
            chain_blocks.append(
                f"### Remediation for {c.bridge_err} (`{c.bridge_cfg}`)\n"
                f"{c.mitigation_detail}\n\n"
                f"```bash\n{c.mitigation_cmd}\n```"
            )
            chain_syms.extend([c.bridge_err, c.bridge_cfg, c.mitigation_param])
        p4_body = "## Automated Remediation & Enforcement\n\n" + "\n\n".join(chain_blocks)
    else:
        p4_body = (
            "## Automated Remediation & Enforcement\n\n"
            f"Run baseline enforcement via `secops-cli verify --service={svc.code.lower()}`.\n\n"
            f"```bash\nsecops-cli verify --service={svc.code.lower()}\n```"
        )
        chain_syms = []

    sections: list[tuple[str, str, list[str], bool, bool]] = [
        (
            "Runbook Scope & Security Controls",
            (
                f"# Security & Operational Runbook: {svc.name}\n\n"
                f"Operational security controls for `{svc.name}` (`v2`, active) enforcing MTLS, "
                f"JWKS rotation, RBAC policy bindings, HSTS headers, and OAuth2 PKCE verification."
            ),
            ["MTLS", "JWKS", "RBAC", "HSTS", "PKCE"],
            False,
            False,
        ),
        (
            "Detection & Runtime Hardening",
            (
                "## Detection & Runtime Hardening\n\n"
                f"On policy violation or lease drift, runtime guards invoke `{svc.camel_fn}` "
                f"with edge enforcement token `secops.{svc.code.lower()}.strict_mode` to "
                f"isolate offending sessions.\n\n"
                f"```python\n"
                f"def harden_edge(ctx):\n"
                f'    ctx.require_policy("secops.{svc.code.lower()}.strict_mode")\n'
                f"    return {svc.camel_fn}(ctx)\n"
                f"```"
            ),
            [svc.camel_fn, f"secops.{svc.code.lower()}.strict_mode"],
            False,
            True,
        ),
        (
            svc.paraphrase_section,
            # Deliberately omit svc.name inside p3 body so contextual_retrieval disambiguates
            f"## {svc.paraphrase_section}\n\n{svc.paraphrase_body}",
            list(svc.paraphrase_facts),
            False,
            False,
        ),
        (
            "Automated Remediation & Enforcement",
            # Deliberately omit source_service and condition narrative for 2-hop graph retrieval
            p4_body,
            chain_syms,
            False,
            True,
        ),
        (
            "Verification & Rollback Checklist",
            (
                "## Verification & Rollback Checklist\n\n"
                "```bash\n"
                f"kubectl rollout status deploy/{svc.code.lower()}-worker --timeout=90s\n"
                "```\n\n"
                "Confirm MTLS leaf certificate serials, zero RBAC deny spikes, and clean "
                "OAuth2 token introspection."
            ),
            ["MTLS", "RBAC", "OAuth2"],
            False,
            True,
        ),
    ]
    return _assemble_document(
        doc_id=doc_id,
        title=f"{svc.name} Security & Ops Runbook",
        doc_format=DocFormat.SECURITY_RUNBOOK,
        service=svc.name,
        version="v2",
        status=DocStatus.ACTIVE,
        effective_date="2026-10-12",
        supersedes_doc_id=None,
        tags=[svc.name, "security-runbook", "mtls", "rbac"],
        sections=sections,
    )


def generate_corpus(seed: int = CORPUS_SEED) -> list[Document]:
    """Deterministically generate all 120 Documents (24 per DocFormat)."""
    rng = random.Random(seed)
    documents: list[Document] = []
    doc_counter = 1

    def next_doc_id() -> str:
        nonlocal doc_counter
        did = f"doc-{doc_counter:03d}"
        doc_counter += 1
        return did

    # 1. 24 api_migration docs (12 v1 deprecated + 12 v2 active pairs)
    for svc in PAIRED_SERVICES:
        v1_id = next_doc_id()
        v2_id = next_doc_id()
        v1_doc, v2_doc = _build_api_migration_pair(svc, v1_id, v2_id, rng)
        documents.extend([v1_doc, v2_doc])

    # 2. 24 rfc docs (5 superseded v1+v2 pairs = 10, 12 standalone v2 active, 2 v1 draft)
    for idx in range(5):
        svc = SERVICES[idx]
        v1_id = next_doc_id()
        v2_id = next_doc_id()
        v1_doc = _build_rfc_doc(
            doc_id=v1_id,
            svc=svc,
            version="v1",
            status=DocStatus.DEPRECATED,
            supersedes_doc_id=None,
            superseded_by_doc_id=v2_id,
            rng=rng,
        )
        v2_doc = _build_rfc_doc(
            doc_id=v2_id,
            svc=svc,
            version="v2",
            status=DocStatus.ACTIVE,
            supersedes_doc_id=v1_id,
            superseded_by_doc_id=None,
            rng=rng,
        )
        documents.extend([v1_doc, v2_doc])

    for idx in range(5, 17):
        svc = SERVICES[idx]
        documents.append(
            _build_rfc_doc(
                doc_id=next_doc_id(),
                svc=svc,
                version="v2",
                status=DocStatus.ACTIVE,
                supersedes_doc_id=None,
                superseded_by_doc_id=None,
                rng=rng,
            )
        )

    for idx in (17, 18):
        svc = SERVICES[idx]
        documents.append(
            _build_rfc_doc(
                doc_id=next_doc_id(),
                svc=svc,
                version="v1",
                status=DocStatus.DRAFT,
                supersedes_doc_id=None,
                superseded_by_doc_id=None,
                rng=rng,
            )
        )

    # 3. 24 k8s_postmortem docs (1 per service)
    for svc in SERVICES:
        documents.append(_build_k8s_postmortem(next_doc_id(), svc, rng))

    # 4. 24 error_code_table docs (1 per service)
    for svc in SERVICES:
        documents.append(_build_error_code_table(next_doc_id(), svc))

    # 5. 24 security_runbook docs (1 per service)
    for svc in SERVICES:
        documents.append(_build_security_runbook(next_doc_id(), svc))

    assert len(documents) == 120
    return documents
