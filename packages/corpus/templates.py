"""Deterministic domain catalogs and templates for the 120-doc technical corpus."""

from __future__ import annotations

from dataclasses import dataclass

from packages.contracts import DocFormat


@dataclass(frozen=True, slots=True)
class ServiceSpec:
    index: int
    name: str
    code: str
    domain: str
    upstream: str
    is_paired_api: bool
    endpoint_base: str
    primary_err: str
    secondary_err: str
    snake_fn: str
    camel_fn: str
    config_key: str
    header_name: str
    port: int
    pool_cap: int
    idle_timeout_ms: int
    circuit_threshold: int
    retry_cap: int
    backoff_base_ms: int
    sla_p99_ms: int
    rate_limit_rps: int
    burst_quota: int
    # v1 vs v2 api_migration attributes
    v1_auth_header: str
    v2_auth_header: str
    v1_rate_limit: str
    v2_rate_limit: str
    v1_pagination: str
    v2_pagination: str
    v1_retry_policy: str
    v2_retry_policy: str
    v1_tls_payload: str
    v2_tls_payload: str
    # Paraphrase scenario
    paraphrase_question: str
    paraphrase_section: str
    paraphrase_body: str
    paraphrase_facts: tuple[str, str]
    paraphrase_trap: str


@dataclass(frozen=True, slots=True)
class MultiHopChainSpec:
    chain_id: int
    source_service: str
    source_format: DocFormat
    target_service: str
    target_format: DocFormat
    condition_title: str
    condition_narrative: str
    bridge_err: str
    bridge_cfg: str
    mitigation_param: str
    mitigation_cmd: str
    mitigation_detail: str
    query_text: str
    failure_trap: str


_RAW_SERVICES: tuple[tuple[str, str, str, str, bool], ...] = (
    ("checkout-api", "PAY", "payment authorization and cart finalization", "cache-proxy", True),
    ("ledger-service", "LDG", "double-entry accounting and settlement", "vault-kms", True),
    ("auth-gateway", "AUTH", "edge token verification and session issuance", "rate-limiter", True),
    ("inventory-core", "INV", "stock reservation and allocation", "shard-coordinator", True),
    ("billing-engine", "BILL", "recurring invoice and tax calculation", "audit-trail", True),
    ("order-router", "ORD", "fulfillment routing and regional dispatch", "mesh-ingress", True),
    ("search-indexer", "SRCH", "catalog ingestion and inverted indexing", "ingest-pipeline", True),
    ("notification-hub", "NOTIF", "webhook and push fanout", "telemetry-collector", True),
    ("payout-worker", "POUT", "merchant disbursement and ACH settlement", "vault-kms", True),
    ("fraud-sentinel", "FRD", "real-time risk scoring and velocity checks", "edge-waf", True),
    ("webhook-dispatcher", "WHK", "signed outbound delivery and DLQ", "blob-store", True),
    ("session-broker", "SESS", "distributed session lease and revocation", "cache-proxy", True),
    ("cache-proxy", "CACHE", "sharded Redis connection pooling", "telemetry-collector", False),
    ("rate-limiter", "RLIM", "token-bucket quota enforcement", "cache-proxy", False),
    ("vault-kms", "KMS", "envelope encryption and JWKS key rotation", "audit-trail", False),
    ("ingest-pipeline", "ING", "streaming ingestion and normalization", "schema-registry", False),
    ("telemetry-collector", "TEL", "OpenTelemetry span aggregation", "blob-store", False),
    ("edge-waf", "WAF", "L7 ingress inspection and SSRF filtering", "mesh-ingress", False),
    ("shard-coordinator", "SHRD", "consistent hashing and quorum leases", "cron-scheduler", False),
    ("blob-store", "BLOB", "immutable object storage and checksums", "vault-kms", False),
    ("schema-registry", "SCHM", "protobuf compatibility and versioning", "audit-trail", False),
    ("cron-scheduler", "CRON", "periodic job locking and backfills", "shard-coordinator", False),
    ("audit-trail", "AUD", "tamper-evident log and Merkle checkpoints", "blob-store", False),
    ("mesh-ingress", "MESH", "mTLS Envoy routing and outlier detection", "edge-waf", False),
)

_PARAPHRASE_TEMPLATES: tuple[tuple[str, str, str, tuple[str, str], str], ...] = (
    (
        (
            "How can {svc} avoid retry storms and thundering herd spikes when "
            "downstream storage slows down?"
        ),
        "Adaptive Resilience & Jitter",
        (
            "Under elevated latency, clients must enable exponential backoff with full "
            "jitter and trip the adaptive circuit breaker before connection queues saturate."
        ),
        ("exponential backoff", "circuit breaker"),
        (
            "Conceptual query uses 'retry storms' and 'thundering herd' without "
            "'exponential backoff' or 'circuit breaker'"
        ),
    ),
    (
        (
            "What mechanism prevents {svc} from crashing due to memory exhaustion on "
            "unbounded payload buffering?"
        ),
        "Bounded Queue & Backpressure",
        (
            "Stream consumers enforce cgroup heap ceilings and strict bounded ring buffers "
            "with HTTP 429 load shedding so OOM kills (exit code 137) never cascade."
        ),
        ("bounded ring buffers", "load shedding"),
        "Query asks about 'memory exhaustion' instead of 'bounded ring buffers'",
    ),
    (
        (
            "How does {svc} perform zero-downtime credential swaps without invalidating "
            "active caller tokens?"
        ),
        "Dual-Key JWKS Grace Window",
        (
            "Key rotation publishes both the active signing key ID and previous public key "
            "in JWKS during a 3600s overlap window while signing new tokens with the successor."
        ),
        ("JWKS", "3600s overlap window"),
        "Query says 'credential swaps' instead of 'key rotation' and 'JWKS'",
    ),
    (
        (
            "During partial regional brownouts, how does {svc} keep core transactions "
            "alive while shedding non-essential traffic?"
        ),
        "Graceful Degradation Policy",
        (
            "Brownout handlers activate priority tiering, dropping telemetry enrichment and "
            "returning cached fallback projections while preserving write-path budgets."
        ),
        ("priority tiering", "cached fallback"),
        (
            "Query uses 'brownouts' and 'non-essential traffic' without "
            "'priority tiering' or 'cached fallback'"
        ),
    ),
    (
        (
            "How does {svc} stop duplicate financial or state mutations when callers "
            "replay timed-out network requests?"
        ),
        "Idempotency Lock Enforcement",
        (
            "Incoming mutations require a deterministic idempotency digest stored in an "
            "atomic compare-and-set lease ledger for 24 hours, returning the cached outcome."
        ),
        ("idempotency digest", "compare-and-set"),
        (
            "Query paraphrases idempotency as 'duplicate state mutations' and "
            "'replay timed-out requests'"
        ),
    ),
    (
        (
            "What stops two competing workers in {svc} from simultaneously claiming "
            "leadership during a network partition?"
        ),
        "Split-Brain Fencing Quorum",
        (
            "Partition leadership requires a monotonically increasing fencing epoch token "
            "verified against a majority Raft quorum before any storage mutation commits."
        ),
        ("fencing epoch", "Raft quorum"),
        (
            "Query refers to 'competing workers during a network partition' instead of "
            "'fencing epoch' and 'Raft quorum'"
        ),
    ),
    (
        (
            "How does {svc} isolate malformed poison-pill messages so one bad event "
            "cannot stall an entire consumer partition?"
        ),
        "Dead-Letter Isolation",
        (
            "After three deterministic deserialization failures, poisoned frames are "
            "quarantined to a dead-letter topic so consumer offsets continue advancing."
        ),
        ("dead-letter topic", "consumer offsets"),
        "Query says 'poison-pill messages' and 'stall partition' without 'dead-letter topic'",
    ),
    (
        (
            "How does {svc} prevent cold-start latency spikes immediately after "
            "autoscaling adds fresh pods?"
        ),
        "Pre-Warm Readiness Gate",
        (
            "New replicas remain out of service discovery until local connection pools, "
            "TLS session tickets, and hot LRU entries complete deterministic pre-warming."
        ),
        ("connection pools", "pre-warming"),
        "Query uses 'cold-start latency spikes' instead of 'pre-warming'",
    ),
    (
        (
            "What safeguards prevent {svc} from leaking internal metadata endpoints "
            "when fetching caller-supplied URLs?"
        ),
        "Egress SSRF Hardening",
        (
            "Outbound fetchers block RFC1918 and link-local 169.254.169.254 CIDRs at the "
            "DNS resolver hook and enforce strict SNI allowlist validation."
        ),
        ("169.254.169.254", "SNI allowlist"),
        (
            "Query paraphrases SSRF as 'leaking internal metadata endpoints' without "
            "'RFC1918' or 'SNI allowlist'"
        ),
    ),
    (
        (
            "How does {svc} ensure strict request deadlines propagate across "
            "multi-service RPC hops to avoid wasted work?"
        ),
        "Deadline Budget Propagation",
        (
            "Ingress interceptors stamp remaining deadline budgets onto gRPC metadata "
            "headers and abort downstream execution when remaining TTL drops below 15ms."
        ),
        ("deadline budgets", "15ms"),
        "Query asks about 'wasted work across RPC hops' instead of 'deadline budgets'",
    ),
    (
        (
            "What ensures {svc} detects silent clock drift before distributed lease "
            "expirations drift out of order?"
        ),
        "Monotonic Lease Skew Guard",
        (
            "Nodes poll chrony stratum-1 peers every 10s and halt lease renewals whenever "
            "clock skew exceeds 50ms bounds relative to the coordinator."
        ),
        ("chrony", "50ms"),
        "Query uses 'silent clock drift' instead of 'chrony' and '50ms'",
    ),
    (
        (
            "How does {svc} protect shared multi-tenant pools so one noisy customer "
            "cannot starve other tenants?"
        ),
        "Tenant Bulkhead Isolation",
        (
            "Per-tenant token buckets and isolated worker semaphores cap single-tenant "
            "concurrency at 18% of cluster capacity, guaranteeing fair-share scheduling."
        ),
        ("isolated worker semaphores", "18%"),
        "Query uses 'noisy customer starve other tenants' instead of 'semaphores'",
    ),
    (
        (
            "How does {svc} prevent cascading queue stalls when an upstream dependency "
            "hangs without closing TCP sockets?"
        ),
        "Socket Read-Timeout & Hedging",
        (
            "Clients bind aggressive 450ms socket read deadlines and issue bounded hedged "
            "retries to secondary replicas while opening half-open probes every 30s."
        ),
        ("450ms socket read deadlines", "hedged retries"),
        (
            "Query says 'hangs without closing TCP sockets' instead of "
            "'socket read deadlines' and 'hedged retries'"
        ),
    ),
    (
        (
            "What strategy keeps {svc} cache entries populated safely when thousands "
            "of requests miss the same expired key at once?"
        ),
        "Singleflight Stampede Coalescing",
        (
            "Concurrent misses for identical keys collapse behind an in-process "
            "singleflight barrier with probabilistic early recomputation before TTL expiry."
        ),
        ("singleflight barrier", "probabilistic early recomputation"),
        "Query paraphrases cache stampede without 'singleflight barrier'",
    ),
    (
        (
            "How does {svc} guarantee schema evolution never breaks older deployed "
            "consumers during rolling upgrades?"
        ),
        "Backward-Compatible Wire Rules",
        (
            "Protobuf schemas enforce additive-only field numbering, forbid reusing "
            "retired tags, and validate dual-version deserialization in CI gates."
        ),
        ("additive-only field numbering", "retired tags"),
        (
            "Query asks about 'older deployed consumers during rolling upgrades' "
            "without 'additive-only field numbering'"
        ),
    ),
    (
        (
            "How does {svc} avoid dropping in-flight requests when Kubernetes scales "
            "down or rotates worker pods?"
        ),
        "PreStop Drain & Grace Window",
        (
            "Pod lifecycle hooks emit Connection: close headers, wait 25s in a preStop "
            "sleep after readiness flips false, and flush gRPC streams before SIGTERM."
        ),
        ("preStop sleep", "25s"),
        "Query says 'dropping in-flight requests during pod rotation' without 'preStop'",
    ),
    (
        (
            "How does {svc} verify that archived compliance records have not been "
            "silently altered at rest?"
        ),
        "Merkle Checkpoint Attestation",
        (
            "Daily digest jobs compute SHA-256 Merkle tree roots across immutable object "
            "segments and anchor signed root hashes to cold write-once storage."
        ),
        ("Merkle tree roots", "SHA-256"),
        "Query asks about 'silently altered at rest' without 'Merkle tree roots'",
    ),
    (
        (
            "What protects {svc} from exhausting ephemeral NAT ports under bursts of "
            "short-lived TLS connections?"
        ),
        "Persistent Keepalive Multiplexing",
        (
            "Sidecar proxies pool persistent HTTP/2 multiplexed trunks with 90s idle "
            "keepalives, eliminating per-request TCP handshakes and TIME_WAIT buildup."
        ),
        ("HTTP/2 multiplexed trunks", "TIME_WAIT"),
        "Query paraphrases ephemeral port exhaustion without 'HTTP/2 multiplexed trunks'",
    ),
    (
        (
            "How does {svc} prevent background backfill jobs from starving live "
            "interactive user traffic?"
        ),
        "Weighted Fair Queueing",
        (
            "Interactive RPC lanes hold strict DSCP priority weights while asynchronous "
            "batch workers yield immediately when p95 queue depth exceeds 40ms."
        ),
        ("DSCP priority weights", "40ms"),
        "Query says 'background backfill starving live traffic' without 'DSCP'",
    ),
    (
        (
            "How does {svc} ensure sensitive bearer secrets never end up persisted "
            "inside structured application logs?"
        ),
        "Structured Field Redaction",
        (
            "Logging middleware compiles deterministic regex scrubbers that mask "
            "Authorization headers, JWT signatures, and PAN digits before serialization."
        ),
        ("regex scrubbers", "mask Authorization"),
        "Query says 'sensitive bearer secrets persisted in logs' without 'regex scrubbers'",
    ),
    (
        (
            "What approach allows {svc} to safely test risky routing changes in "
            "production without impacting live customers?"
        ),
        "Dark-Launch Shadow Mirroring",
        (
            "Ingress proxies asynchronously mirror 2% of production reads to canary pods, "
            "discarding canary responses while comparing latency and status offline."
        ),
        ("canary pods", "2% of production reads"),
        "Query paraphrases canary shadowing without '2% of production reads'",
    ),
    (
        (
            "How does {svc} recover cleanly when a corrupt local memory cache causes "
            "repeated worker startup crashes?"
        ),
        "Cold-Boot Cache Bypass Flag",
        (
            "CrashLoopBackOff detectors flip the bootstrap bypass toggle after two "
            "exit-137 restarts, hydrating state directly from durable quorum snapshots."
        ),
        ("bootstrap bypass toggle", "quorum snapshots"),
        "Query asks about 'corrupt local cache' without 'bootstrap bypass toggle'",
    ),
    (
        (
            "How does {svc} stop rogue internal services from impersonating trusted "
            "control-plane callers?"
        ),
        "SPIFFE Workload mTLS Pinning",
        (
            "Every service pod presents a short-lived SPIFFE X.509 SVID certificate "
            "verified against strict SAN URI allowlists at the Envoy sidecar boundary."
        ),
        ("SPIFFE X.509 SVID", "SAN URI allowlists"),
        "Query says 'rogue internal services impersonating callers' without 'SPIFFE'",
    ),
    (
        (
            "How does {svc} handle sudden traffic spikes across availability zones "
            "when one zone loses capacity?"
        ),
        "Zonal Load-Balancer Shedding",
        (
            "Locality-weighted Envoy endpoints detect zonal health drops below 70% and "
            "spill overflow across healthy peer zones via adaptive panic thresholds."
        ),
        ("Locality-weighted", "70%"),
        "Query asks about 'one zone loses capacity' without 'Locality-weighted'",
    ),
)

_SPECIFIC_PRIMARY_ERRS: dict[str, str] = {
    "checkout-api": "ERR_PAY_4092",
    "cache-proxy": "ERR_CACHE_POOL_904",
}

_SPECIFIC_SNAKE_FNS: dict[str, str] = {
    "checkout-api": "acquire_lease_or_throw",
}

_SPECIFIC_CONFIG_KEYS: dict[str, str] = {
    "checkout-api": "grpc.max_concurrent_streams",
}

_SPECIFIC_HEADERS: dict[str, str] = {
    "checkout-api": "X-Idempotency-Key-V2",
}


def _build_services() -> tuple[ServiceSpec, ...]:
    specs: list[ServiceSpec] = []
    for idx, (name, code, domain, upstream, is_paired) in enumerate(_RAW_SERVICES):
        slug = name.replace("-", "_")
        pascal = "".join(part.capitalize() for part in name.split("-"))
        p_tmpl = _PARAPHRASE_TEMPLATES[idx % len(_PARAPHRASE_TEMPLATES)]
        p_question = p_tmpl[0].format(svc=name)
        p_section = p_tmpl[1]
        p_body = p_tmpl[2]
        p_facts = p_tmpl[3]
        p_trap = p_tmpl[4]

        primary_err = _SPECIFIC_PRIMARY_ERRS.get(name, f"ERR_{code}_{4100 + idx * 17}")
        secondary_err = f"ERR_{code}_{5200 + idx * 19}"
        snake_fn = _SPECIFIC_SNAKE_FNS.get(name, f"dispatch_{slug}_lease")
        camel_fn = f"Reconcile{pascal}State"
        config_key = _SPECIFIC_CONFIG_KEYS.get(name, f"{slug}.pool.max_inflight_ops")
        header_name = _SPECIFIC_HEADERS.get(name, f"X-{pascal}-Trace-V2")

        specs.append(
            ServiceSpec(
                index=idx,
                name=name,
                code=code,
                domain=domain,
                upstream=upstream,
                is_paired_api=is_paired,
                endpoint_base=f"/api/{name.split('-')[0]}/dispatch",
                primary_err=primary_err,
                secondary_err=secondary_err,
                snake_fn=snake_fn,
                camel_fn=camel_fn,
                config_key=config_key,
                header_name=header_name,
                port=8100 + idx * 3,
                pool_cap=32 + idx * 4,
                idle_timeout_ms=2400 + idx * 175,
                circuit_threshold=6 + (idx % 9),
                retry_cap=3 + (idx % 4),
                backoff_base_ms=110 + idx * 15,
                sla_p99_ms=85 + idx * 12,
                rate_limit_rps=250 + idx * 45,
                burst_quota=500 + idx * 60,
                v1_auth_header=f"X-Legacy-{code}-Key",
                v2_auth_header=f"X-{pascal}-Auth-Ed25519",
                v1_rate_limit=f"{100 + idx * 15} req/min per IP",
                v2_rate_limit=f"{420 + idx * 35} req/min per tenant_id",
                v1_pagination=f"legacy_page_offset_{idx + 1}",
                v2_pagination=f"opaque_cursor_b64_{code.lower()}_v2",
                v1_retry_policy=f"fixed_{200 + idx * 10}ms_3_attempts",
                v2_retry_policy=f"exp_jitter_{90 + idx * 5}ms_5_attempts",
                v1_tls_payload=f"TLSv1.2_flat_json_v1_{code.lower()}",
                v2_tls_payload=f"TLSv1.3_mTLS_envelope_v2_{code.lower()}",
                paraphrase_question=p_question,
                paraphrase_section=p_section,
                paraphrase_body=p_body,
                paraphrase_facts=p_facts,
                paraphrase_trap=p_trap,
            )
        )
    return tuple(specs)


SERVICES: tuple[ServiceSpec, ...] = _build_services()
SERVICE_BY_NAME: dict[str, ServiceSpec] = {s.name: s for s in SERVICES}
PAIRED_SERVICES: tuple[ServiceSpec, ...] = tuple(s for s in SERVICES if s.is_paired_api)


def _build_multi_hop_chains() -> tuple[MultiHopChainSpec, ...]:
    """Build 50 deterministic multi-hop chains across 30+ Hop-1 -> Hop-2 document pairs.

    Crucial design invariant:
    - Query mentions `source_service` and `condition_narrative` (found ONLY in Hop-1 doc).
    - Hop-1 (`k8s_postmortem` or `rfc` for `source_service`) links Condition C to `bridge_err`
      and `bridge_cfg` on `target_service` (`target_service != source_service`).
    - Hop-2 (`error_code_table` or `security_runbook` for `target_service`) documents `bridge_err`
      and `bridge_cfg` alongside the exact `mitigation_param` and `mitigation_cmd`, WITHOUT
      repeating `source_service` or `condition_narrative`.
    """
    chains: list[MultiHopChainSpec] = []
    # 24 chains from k8s_postmortem (services 0..23) -> error_code_table (target = upstream service)
    # 24 chains from k8s_postmortem (services 0..23) -> security_runbook (target = (idx + 7) % 24)
    # 2 chains from rfc (services 0..1) -> security_runbook (target = (idx + 13) % 24)
    k8s_conditions_a = (
        "holiday checkout traffic surge causing cgroup memory exhaustion",
        "midnight settlement batch spike exhausting ephemeral sockets",
        "JWKS cache miss storm triggering upstream token lookup saturation",
        "flash-sale SKU contention causing distributed lock queue buildup",
        "month-end tax invoice burst overloading worker thread pools",
        "regional failover storm creating cross-AZ RPC connection backlog",
        "bulk catalog reindex backfill flooding disk write descriptors",
        "webhook fanout burst stalling outbound worker event loops",
        "ACH batch window retry cascade saturating signing workers",
        "bot-net credential stuffing surge spiking feature-store latency",
        "partner endpoint tarpit holding HTTP keepalive sockets open",
        "SSO login wave creating concurrent Redis session lock contention",
        "eviction storm from oversized hot-key slab allocations",
        "sudden tenant burst overflowing sliding-window counter buckets",
        "HSM PKCS#11 session leak after certificate reload",
        "schema-drift burst stalling Kafka consumer rebalance cycles",
        "cardinality explosion in custom span tag attributes",
        "regex backtracking spike on malformed query-string payloads",
        "split-brain leader election churn after rack switch flap",
        "large multipart upload stream stalling checksum worker buffers",
        "protobuf forward-compatibility probe flooding registry lookups",
        "daylight-saving cron trigger overlap spawning duplicate jobs",
        "Merkle segment compaction pause blocking audit log flushes",
        "Envoy outlier-detection flap draining upstream endpoint weights",
    )
    k8s_conditions_b = (
        "silent connection leak after TLS session ticket rotation",
        "unbounded ledger replay queue triggering pod exit code 137",
        "clock skew anomaly invalidating short-lived bearer assertions",
        "stale partition epoch causing optimistic lock retry loops",
        "orphan tax calculation futures leaking off-heap memory",
        "DNS resolver cache TTL expiry routing traffic to cold pods",
        "inverted index segment merge exceeding IOPS burst budget",
        "APNs/FCM gateway timeout triggering unbounded retry buffers",
        "idempotency lease table scan blocking disbursement commits",
        "ML model scoring timeout causing synchronous fallback cascade",
        "TLS handshake stall on legacy partner cipher negotiation",
        "pubsub revocation fanout lagging behind active token TTL",
        "sentinel failover split leaving read replicas stale",
        "distributed rate-counter desync during clock step adjustment",
        "envelope DEK rotation race rejecting valid wrapped payloads",
        "dead-letter queue overflow halting partition offset commits",
        "gRPC exporter backpressure dropping tail-sampled spans",
        "egress SSRF filter blocking legitimate webhook callback IPs",
        "quorum heartbeat jitter triggering false node eviction",
        "ETag verification mismatch during concurrent part uploads",
        "Avro/Protobuf wire-tag collision rejecting v2 events",
        "backfill DAG lock starvation delaying hourly SLA jobs",
        "append-only WAL segment fsync latency spike",
        "HTTP/2 GOAWAY frame storm resetting active ingress streams",
    )

    for idx, svc in enumerate(SERVICES):
        # Chain A: k8s_postmortem (svc) -> error_code_table (svc.upstream)
        target_a = SERVICE_BY_NAME[svc.upstream]
        bridge_err_a = f"ERR_{target_a.code}_MH{801 + idx}"
        bridge_cfg_a = f"{target_a.name.replace('-', '_')}.hop_guard.cap_{idx + 1}"
        mitigation_param_a = f"{bridge_cfg_a}={64 + idx * 4}"
        mitigation_cmd_a = (
            f"rbctl apply --target={target_a.code.lower()} --set {mitigation_param_a}"
        )
        chains.append(
            MultiHopChainSpec(
                chain_id=len(chains) + 1,
                source_service=svc.name,
                source_format=DocFormat.K8S_POSTMORTEM,
                target_service=target_a.name,
                target_format=DocFormat.ERROR_CODE_TABLE,
                condition_title=f"Incident Chain A: {k8s_conditions_a[idx]}",
                condition_narrative=(
                    f"During {k8s_conditions_a[idx]} in {svc.name}, pod telemetry recorded "
                    f"downstream saturation emitting {bridge_err_a} across {target_a.name} "
                    f"while referencing {bridge_cfg_a}. See the downstream error matrix for "
                    f"authoritative mitigation thresholds."
                ),
                bridge_err=bridge_err_a,
                bridge_cfg=bridge_cfg_a,
                mitigation_param=mitigation_param_a,
                mitigation_cmd=mitigation_cmd_a,
                mitigation_detail=(
                    f"Set {mitigation_param_a} and run `{mitigation_cmd_a}` to drain queues."
                ),
                query_text=(
                    f"During the {svc.name} incident caused by {k8s_conditions_a[idx]}, "
                    f"what configuration parameter and CLI command resolve the downstream fault?"
                ),
                failure_trap=(
                    f"Query names {svc.name} and incident condition only; Hop-2 error table on "
                    f"{target_a.name} has {bridge_err_a} and {mitigation_param_a}."
                ),
            )
        )

        # Chain B: k8s_postmortem (svc) -> security_runbook (target_b != svc)
        target_b = SERVICES[(idx + 7) % len(SERVICES)]
        if target_b.name == svc.name:
            target_b = SERVICES[(idx + 8) % len(SERVICES)]
        bridge_err_b = f"ERR_{target_b.code}_RB{901 + idx}"
        bridge_cfg_b = f"{target_b.name.replace('-', '_')}.runbook.guard_{idx + 1}"
        mitigation_param_b = f"{bridge_cfg_b}={180 + idx * 10}ms"
        mitigation_cmd_b = (
            f"secops-cli enforce --policy={target_b.code.lower()}-guard "
            f"--param {mitigation_param_b}"
        )
        chains.append(
            MultiHopChainSpec(
                chain_id=len(chains) + 1,
                source_service=svc.name,
                source_format=DocFormat.K8S_POSTMORTEM,
                target_service=target_b.name,
                target_format=DocFormat.SECURITY_RUNBOOK,
                condition_title=f"Incident Chain B: {k8s_conditions_b[idx]}",
                condition_narrative=(
                    f"A secondary incident in {svc.name} involving {k8s_conditions_b[idx]} "
                    f"triggered {bridge_err_b} and flagged {bridge_cfg_b} on {target_b.name}. "
                    f"The security runbook holds the mandatory enforcement command."
                ),
                bridge_err=bridge_err_b,
                bridge_cfg=bridge_cfg_b,
                mitigation_param=mitigation_param_b,
                mitigation_cmd=mitigation_cmd_b,
                mitigation_detail=(
                    f"Apply {mitigation_param_b} via `{mitigation_cmd_b}` during remediation."
                ),
                query_text=(
                    f"When {svc.name} suffers {k8s_conditions_b[idx]}, which enforcement parameter "
                    f"and secops-cli command must operators execute to stabilize it?"
                ),
                failure_trap=(
                    f"Hop-1 postmortem on {svc.name} bridges via {bridge_err_b} to Hop-2 security "
                    f"runbook on {target_b.name}; Hop-2 omits {svc.name} and condition keywords."
                ),
            )
        )

    # 2 additional chains from active RFCs (services 0 and 1) -> security_runbook
    rfc_extras = (
        (
            SERVICES[0],
            SERVICES[13],
            "cross-region payment token pre-authorization burst",
            "ERR_RLIM_RFC951",
            "rate_limiter.rfc_burst.window_ms",
            "rate_limiter.rfc_burst.window_ms=350ms",
            (
                "secops-cli enforce --policy=rlim-rfc "
                "--param rate_limiter.rfc_burst.window_ms=350ms"
            ),
        ),
        (
            SERVICES[1],
            SERVICES[14],
            "multi-currency cryptographic journal sealing contention",
            "ERR_KMS_RFC952",
            "vault_kms.rfc_seal.batch_limit",
            "vault_kms.rfc_seal.batch_limit=24",
            (
                "secops-cli enforce --policy=kms-rfc "
                "--param vault_kms.rfc_seal.batch_limit=24"
            ),
        ),
    )
    for src_svc, tgt_svc, cond, b_err, b_cfg, m_param, m_cmd in rfc_extras:
        chains.append(
            MultiHopChainSpec(
                chain_id=len(chains) + 1,
                source_service=src_svc.name,
                source_format=DocFormat.RFC,
                target_service=tgt_svc.name,
                target_format=DocFormat.SECURITY_RUNBOOK,
                condition_title=f"Architecture Dependency: {cond}",
                condition_narrative=(
                    f"For {src_svc.name} under {cond}, architecture telemetry emits {b_err} "
                    f"and delegates throttling/sealing to {tgt_svc.name} via {b_cfg}."
                ),
                bridge_err=b_err,
                bridge_cfg=b_cfg,
                mitigation_param=m_param,
                mitigation_cmd=m_cmd,
                mitigation_detail=f"Set {m_param} and run `{m_cmd}` for RFC compliance.",
                query_text=(
                    f"In the {src_svc.name} architecture spec, how should operators remediate "
                    f"{cond} with exact config and CLI flags?"
                ),
                failure_trap=(
                    f"RFC Hop-1 on {src_svc.name} links via {b_err} to Hop-2 security runbook on "
                    f"{tgt_svc.name} with zero shared surface terms."
                ),
            )
        )

    assert len(chains) == 50
    return tuple(chains)


MULTI_HOP_CHAINS: tuple[MultiHopChainSpec, ...] = _build_multi_hop_chains()
CHAINS_BY_SOURCE: dict[tuple[str, DocFormat], list[MultiHopChainSpec]] = {}
CHAINS_BY_TARGET: dict[tuple[str, DocFormat], list[MultiHopChainSpec]] = {}

for _c in MULTI_HOP_CHAINS:
    CHAINS_BY_SOURCE.setdefault((_c.source_service, _c.source_format), []).append(_c)
    CHAINS_BY_TARGET.setdefault((_c.target_service, _c.target_format), []).append(_c)


@dataclass(frozen=True, slots=True)
class RfcConceptualScenario:
    service_index: int
    slot: int  # 0 -> placed in RFC p2, 1 -> placed in RFC p4
    question: str
    section_title: str
    body: str
    facts: tuple[str, str]
    failure_trap: str


RFC_CONCEPTUAL_SCENARIOS: tuple[RfcConceptualScenario, ...] = (
    RfcConceptualScenario(
        0,
        0,
        (
            "How does checkout-api prevent duplicate card authorizations if a mobile client "
            "submits the same order twice during flaky cellular handoffs?"
        ),
        "Idempotent Commit Ledger",
        (
            "All payment mutations hash request body + merchant key into a 24-hour "
            "compare-and-set commit ledger so repeated deliveries replay the receipt."
        ),
        ("compare-and-set commit ledger", "24-hour"),
        (
            "Conceptual phrasing 'flaky cellular handoffs' and 'same order twice' "
            "without 'compare-and-set commit ledger'"
        ),
    ),
    RfcConceptualScenario(
        1,
        0,
        (
            "How does ledger-service ensure concurrent balance updates never produce "
            "negative drift or lost updates?"
        ),
        "Serializable Optimistic Versioning",
        (
            "Account rows carry a strict monotonic revision counter checked via "
            "conditional SQL CAS predicates; conflicting writers abort and recompute."
        ),
        ("monotonic revision counter", "SQL CAS predicates"),
        "Paraphrases optimistic concurrency without 'monotonic revision counter'",
    ),
    RfcConceptualScenario(
        2,
        0,
        (
            "How does auth-gateway keep verifying caller sessions smoothly even if the "
            "identity provider suffers brief network unavailability?"
        ),
        "Stale-While-Revalidate Key Cache",
        (
            "Edge verifiers retain signed JWKS keysets in local shared memory with a "
            "15-minute stale-while-revalidate grace TTL during OIDC discovery timeouts."
        ),
        ("stale-while-revalidate", "15-minute"),
        "Uses 'brief network unavailability' instead of 'stale-while-revalidate'",
    ),
    RfcConceptualScenario(
        3,
        0,
        (
            "How does inventory-core prevent overselling the last unit of a popular "
            "product during simultaneous flash-sale checkouts?"
        ),
        "Atomic Pessimistic Stock Hold",
        (
            "Stock decrements execute inside bounded 80ms Redis Lua reservation scripts "
            "that atomically decrement available count and stamp an expiring hold token."
        ),
        ("Lua reservation scripts", "80ms"),
        "Paraphrases atomic inventory locking without 'Lua reservation scripts'",
    ),
    RfcConceptualScenario(
        4,
        0,
        (
            "How does billing-engine avoid double-charging annual subscribers when a "
            "billing worker crashes mid-run?"
        ),
        "Checkpoint Cursor Watermarking",
        (
            "Subscription sweeps persist deterministic billing-period watermarks per "
            "tenant ledger before capture, skipping already-sealed cycle IDs on restart."
        ),
        ("billing-period watermarks", "sealed cycle IDs"),
        "Asks about worker crash mid-run without 'billing-period watermarks'",
    ),
    RfcConceptualScenario(
        5,
        0,
        (
            "How does order-router steer fulfillment away from degraded warehouses "
            "before customer latency breaches SLA?"
        ),
        "Adaptive EWMA Outlier Ejection",
        (
            "Router scorecards track exponentially weighted moving average error rates "
            "over 10s windows and quarantine warehouses exceeding 4% 5xx failure ratios."
        ),
        ("exponentially weighted moving average", "4% 5xx"),
        "Uses 'degraded warehouses' without 'EWMA' or 'outlier ejection'",
    ),
    RfcConceptualScenario(
        6,
        0,
        (
            "How does search-indexer serve zero-downtime catalog schema refreshes "
            "without dropping live queries?"
        ),
        "Blue-Green Alias Atomic Swap",
        (
            "Full reindex pipelines populate an isolated shadow index generation and "
            "atomically repoint the read alias after shard checksum parity passes."
        ),
        ("shadow index generation", "read alias"),
        "Paraphrases zero-downtime reindexing without 'read alias' or 'shadow index'",
    ),
    RfcConceptualScenario(
        7,
        0,
        (
            "How does notification-hub prevent urgent security alerts from getting "
            "stuck behind millions of marketing newsletters?"
        ),
        "Priority Lane Partitioning",
        (
            "Critical transactional alerts publish to dedicated low-latency Kafka "
            "topics with reserved consumer pods isolated from bulk campaign fanout."
        ),
        ("dedicated low-latency Kafka topics", "reserved consumer pods"),
        "Uses 'security alerts stuck behind marketing' without 'Kafka topics'",
    ),
    RfcConceptualScenario(
        8,
        0,
        (
            "How does payout-worker safeguard merchant bank transfers against partial "
            "failures across multi-step settlement?"
        ),
        "Saga Compensation State Machine",
        (
            "Each disbursement step records durable saga transition logs and invokes "
            "compensating reversal entries whenever banking rails return a hard reject."
        ),
        ("saga transition logs", "compensating reversal"),
        "Paraphrases distributed saga rollback without 'saga' or 'reversal'",
    ),
    RfcConceptualScenario(
        9,
        0,
        (
            "How does fraud-sentinel stay responsive under latency limits when an "
            "external ML feature store slows down?"
        ),
        "Bounded Feature Degradation Mode",
        (
            "If feature hydration exceeds 22ms, the scoring engine falls back to "
            "deterministic local velocity heuristics instead of blocking checkout."
        ),
        ("22ms", "local velocity heuristics"),
        "Uses 'stay responsive when external store slows' without '22ms'",
    ),
    RfcConceptualScenario(
        10,
        0,
        (
            "How does webhook-dispatcher avoid overwhelming slow customer callback "
            "servers?"
        ),
        "Per-Endpoint AIMD Pacing",
        (
            "Delivery workers apply additive-increase multiplicative-decrease "
            "concurrency pacing and park unreachable targets into exponential cooldowns."
        ),
        ("additive-increase multiplicative-decrease", "cooldowns"),
        "Paraphrases congestion control without 'AIMD' or 'multiplicative-decrease'",
    ),
    RfcConceptualScenario(
        11,
        0,
        (
            "How does session-broker propagate forced user logouts globally within "
            "sub-second bounds?"
        ),
        "Bloom-Filtered Revocation Broadcast",
        (
            "Revoked session JTIs stream over a dedicated pubsub fanout channel into "
            "compact in-memory Bloom filters at every regional edge node within 400ms."
        ),
        ("Bloom filters", "400ms"),
        "Asks about global forced logouts without 'Bloom filters' or 'JTIs'",
    ),
    RfcConceptualScenario(
        12,
        0,
        (
            "How does cache-proxy prevent a single viral hot key from saturating one "
            "Redis shard CPU?"
        ),
        "Local L1 Near-Cache Micro-TTL",
        (
            "Hot-key detectors promote keys above 2000 RPS into a 500ms in-process "
            "L1 LRU near-cache across app pods with jittered refresh."
        ),
        ("L1 LRU near-cache", "500ms"),
        "Paraphrases hot-key shard saturation without 'L1 LRU near-cache'",
    ),
    RfcConceptualScenario(
        13,
        0,
        (
            "How does rate-limiter enforce accurate global quotas across distributed "
            "edge POPs without central round-trips per request?"
        ),
        "Asynchronous Quota Gossip Sync",
        (
            "POP nodes deduct tokens from local sliding-window leases and synchronize "
            "delta counters asynchronously every 250ms over a mesh gossip channel."
        ),
        ("local sliding-window leases", "250ms"),
        "Asks about distributed edge quotas without 'sliding-window leases'",
    ),
    RfcConceptualScenario(
        14,
        0,
        "How does vault-kms minimize plaintext key exposure in application memory?",
        "Envelope DEK Ephemeral Wrapping",
        (
            "Services hold only short-lived data encryption keys wrapped by "
            "HSM-resident KEKs and zeroize heap buffers immediately after AEAD sealing."
        ),
        ("HSM-resident KEKs", "zeroize heap buffers"),
        "Paraphrases envelope encryption without 'KEKs' or 'zeroize'",
    ),
    RfcConceptualScenario(
        15,
        0,
        (
            "How does ingest-pipeline handle sudden schema additions from upstream "
            "producers without dropping events?"
        ),
        "Quarantine Sidecar & Schema Fallback",
        (
            "Unrecognized fields preserve raw wire bytes in an extension bag while "
            "backward-compatible parsers continue indexing canonical columns."
        ),
        ("extension bag", "backward-compatible parsers"),
        "Asks about unexpected producer fields without 'extension bag'",
    ),
    RfcConceptualScenario(
        16,
        0,
        (
            "How does telemetry-collector keep monitoring storage bills bounded during "
            "massive incident metric explosions?"
        ),
        "Tail-Based Adaptive Sampling",
        (
            "Collectors buffer spans in a 10s ring and retain 100% of error or "
            "high-latency traces while downsampling healthy 200-OK flows to 5%."
        ),
        ("100% of error", "downsampling healthy"),
        "Paraphrases tail sampling cost control without 'tail-based'",
    ),
    # 9 additional conceptual sections in slot=1 (RFC p4) for services 0..8
    RfcConceptualScenario(
        0,
        1,
        (
            "How does checkout-api prevent thundering-herd database saturation right "
            "after a brief primary failover?"
        ),
        "Jittered Reconnect Ramp-Up",
        (
            "Pool managers stagger reconnect attempts across a randomized 15s ramp "
            "window and cap concurrent TLS handshakes at 12 per pod."
        ),
        ("randomized 15s ramp window", "12 per pod"),
        "Uses 'thundering-herd after failover' without 'ramp window'",
    ),
    RfcConceptualScenario(
        1,
        1,
        (
            "How does ledger-service isolate slow analytical audit queries from "
            "slowing down live transactional writes?"
        ),
        "Read-Replica Workload Routing",
        (
            "Analytical scans route strictly to dedicated asynchronous read replicas "
            "pinned with 5s statement timeouts, preserving primary WAL throughput."
        ),
        ("asynchronous read replicas", "5s statement timeouts"),
        "Asks about isolating slow analytical queries without 'read replicas'",
    ),
    RfcConceptualScenario(
        2,
        1,
        (
            "How does auth-gateway defend token endpoints against automated "
            "credential brute-force attacks?"
        ),
        "Adaptive Tarpit & Proof-of-Work",
        (
            "Repeated failed logins from suspicious ASN blocks trigger exponential "
            "challenge delays and stateless Hashcash verification before hashing."
        ),
        ("exponential challenge delays", "Hashcash"),
        "Paraphrases brute-force defense without 'Hashcash' or 'ASN'",
    ),
    RfcConceptualScenario(
        3,
        1,
        (
            "How does inventory-core reconcile drift between physical warehouse scans "
            "and digital stock counts?"
        ),
        "Periodic Snapshots & Delta Audit",
        (
            "Nightly reconciliation jobs compare immutable movement journals against "
            "ERP cycle counts and emit compensating events above 0.5% variance."
        ),
        ("movement journals", "0.5% variance"),
        "Asks about physical vs digital stock drift without 'movement journals'",
    ),
    RfcConceptualScenario(
        4,
        1,
        (
            "How does billing-engine handle late-arriving usage metering events after "
            "an invoice window closes?"
        ),
        "Grace-Window Adjustment Credit",
        (
            "Events arriving within a 4-hour late-watermark grace period attach as "
            "carryover line items onto the next cycle rather than mutating PDFs."
        ),
        ("4-hour late-watermark", "carryover line items"),
        "Paraphrases late-arriving usage data without 'late-watermark'",
    ),
    RfcConceptualScenario(
        5,
        1,
        (
            "How does order-router prevent split shipments from creating orphaned "
            "fulfillment tasks on partial failure?"
        ),
        "Transactional Outbox Relay",
        (
            "Order splits write child dispatch rows and outbox events inside one "
            "ACID database transaction before CDC relays publish downstream commands."
        ),
        ("Transactional Outbox", "ACID database transaction"),
        "Asks about orphaned tasks on partial split without 'Transactional Outbox'",
    ),
    RfcConceptualScenario(
        6,
        1,
        (
            "How does search-indexer stop costly wildcard queries from pinning search "
            "cluster worker threads?"
        ),
        "Regex AST Cost Guardrail",
        (
            "Query planners reject leading-wildcard AST nodes exceeding 64 DFA states "
            "and enforce a strict 120ms per-shard cancellation slice."
        ),
        ("64 DFA states", "120ms per-shard"),
        "Paraphrases wildcard CPU starvation without 'DFA states'",
    ),
    RfcConceptualScenario(
        7,
        1,
        (
            "How does notification-hub guarantee external email bounces quickly "
            "suppress future sends to invalid addresses?"
        ),
        "Feedback Suppression Bloom Cache",
        (
            "SMTP 5xx hard-bounce webhooks write SHA-256 address hashes into a shared "
            "suppression store consulted pre-dispatch with 99.9% hit rate."
        ),
        ("hard-bounce webhooks", "suppression store"),
        "Asks about suppressing invalid email addresses without 'suppression store'",
    ),
    RfcConceptualScenario(
        8,
        1,
        (
            "How does payout-worker prevent clock jumps on VM hosts from prematurely "
            "expiring settlement locks?"
        ),
        "CLOCK_MONOTONIC Lease Timers",
        (
            "Worker lock managers measure lease TTL strictly via OS CLOCK_MONOTONIC "
            "ticks rather than wall-clock NTP timestamps."
        ),
        ("CLOCK_MONOTONIC", "wall-clock NTP"),
        "Paraphrases VM clock jump lock expiry without 'CLOCK_MONOTONIC'",
    ),
)

RFC_SCENARIO_BY_KEY: dict[tuple[int, int], RfcConceptualScenario] = {
    (s.service_index, s.slot): s for s in RFC_CONCEPTUAL_SCENARIOS
}

