# RetrievalBench — Automated Failure-Mode Autopsy Log (`FAILURE_LOG.md`)

Generated from the verified `v4` 5-engine × 300-query (`1,500` total evaluations) benchmark run (`seed=20261205`, 120 documents, 576 canonical passages, 1,146 graph nodes, 4,131 graph edges).

## 1. Corpus-Wide Autopsy Summary

- **Total Queries**: `300` (50 per category across 6 categories)
- **Total Evaluations**: `1,500` (5 engines × 300 queries)
- **Recovered Queries** (`>= 1` engine failed, `>= 1` engine passed): `251`
- **All-Engine Failures** (all 5 engines failed): `15`
- **Default Showcase Query**: `q-152` (`version_conflict`) — `naive_dense` (`chunk-boundary split`) and `hybrid_rrf` (`stale-version conflict`) failed, while `contextual_retrieval`, `rerank_corrective`, and `graph_hybrid` all recovered (`Recall@5=1.00`, `Faithfulness=1.00`).

### 7-Class Failure Taxonomy Counts (`v4`)

| Failure Class | Total | `naive_dense` | `hybrid_rrf` | `contextual_retrieval` | `rerank_corrective` | `graph_hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `chunk-boundary split` | 20 | 20 | 0 | 0 | 0 | 0 |
| `lexical/acronym miss` | 20 | 19 | 1 | 0 | 0 | 0 |
| `semantic drift` | 76 | 48 | 20 | 1 | 6 | 1 |
| `stale-version conflict` | 108 | 31 | 67 | 9 | 1 | 0 |
| `multi-hop gap` | 186 | 34 | 50 | 50 | 49 | 3 |
| `rerank drop` | 126 | 16 | 32 | 21 | 24 | 33 |
| `unsupported citation` | 200 | 50 | 50 | 50 | 0 | 50 |

---

## 2. Verified Failure & Recovery Cases (Real `query_id`s & Evidence)

### Case 1 — `chunk-boundary split` & `stale-version conflict` (`q-152`, Default Showcase)
- **Query**: *"Which active v2 standard rate-limit quota policy applies to checkout-api?"* (`version_conflict`)
- **`naive_dense` Failure (`chunk-boundary split`)**:
  - **Chunk**: `naive_dense::doc-002::c01` (`doc-002`, rank `#1`)
  - **Excerpt**: `9` with short-lived bearer assertions on `/api/checkout/dispatch`. ```json { "auth_header": "X-CheckoutApi-Auth-Ed25519" ... ## Rate Limit & Quo...`
  - **Detail**: Fixed 360-character sliding window overlapped `doc-002#p3` by 154 chars, cutting off the table body before the `420 req/min per tenant_id` quota row.
- **`hybrid_rrf` Failure (`stale-version conflict`)**:
  - **Chunk**: `hybrid_rrf::doc-001::c00` (`doc-001`, rank `#4`)
  - **Excerpt**: `# checkout-api API Migration Spec (v1 Legacy) > DEPRECATED in v2.0 — superseded by doc-002.`
  - **Detail**: Without contextual headers or version-freshness scoring, deprecated `v1` chunks outranked the active `v2` target `doc-002#p3`.
- **Recovery (`contextual_retrieval`, `rerank_corrective`, `graph_hybrid`)**:
  - Contextualized header `[Doc: ... | Service: checkout-api | Version: v2 | Status: active | Section: Rate Limit & Quota Policy]` preserved the intact Markdown table in `doc-002#p3` (`420 req/min per tenant_id`), achieving `Recall@5=1.00`, `Faithfulness=1.00`.

### Case 2 — `lexical/acronym miss` (`q-001`)
- **Query**: *"What HTTP status and circuit trigger condition correspond to error symbol ERR_PAY_4092?"* (`exact_symbol_lookup`)
- **`naive_dense` Failure**:
  - **Hit**: `naive_dense::doc-089::c00` (`doc-089`, `telemetry-collector`, rank `#1`)
  - **Detail**: Top-5 hits missed exact lexical token `ERR_PAY_4092`. SVD projection smoothed the rare error-code token into generic SLA/error vocabulary.
- **Recovery (`hybrid_rrf`, `contextual_retrieval`, `rerank_corrective`, `graph_hybrid`)**:
  - Symbol-preserving `BM25Okapi` tokenization kept `err_pay_4092` intact, retrieving `doc-073#p2` (`ERR_PAY_4092 | 503 | Lease pool contention above threshold 6`) at rank `#1`.

### Case 3 — `rerank drop` (`q-013`)
- **Query**: *"What HTTP status and circuit trigger condition correspond to error symbol ERR_CACHE_POOL_904?"* (`exact_symbol_lookup`)
- **`naive_dense` Failure**:
  - **Evidence**: `doc-085#p2` (`## Primary Fault Code Matrix | Error Code | HTTP Status | Trigger Condition | ... | ERR_CACHE_POOL_904 | 503 | Lease pool contention above threshold 9`)
  - **Detail**: Target passage `doc-085#p2` appeared in the Stage-1 top-20 dense pool but dropped below the top-5 cutoff during ranking (`Recall@5=0.00`).
- **Recovery (`hybrid_rrf`, `contextual_retrieval`, `rerank_corrective`, `graph_hybrid`)**:
  - RRF fusion + exact-symbol matching promoted `doc-085#p2` cleanly into rank `#1`.

### Case 4 — `semantic drift` (`q-051`)
- **Query**: *"In the SLA & Connection Pool Limits table for checkout-api, what are the standard tier Idle Timeout (ms) and Pool Cap values?"* (`table_numeric`)
- **`naive_dense` Failure**:
  - **Hit**: `naive_dense::doc-086::c01` (`doc-086`, `rate-limiter`)
  - **Excerpt**: `| ERR_RLIM_4321 | 503 | Lease pool contention above threshold 10 | ...`
  - **Detail**: Because `error_code_table` inner tables deliberately omit service names, `naive_dense` drifted onto `rate-limiter` (`doc-086`) with zero ground-truth overlap with `doc-073#p3`.
- **Recovery (`hybrid_rrf`, `contextual_retrieval`, `rerank_corrective`, `graph_hybrid`)**:
  - Contextual headers + structure-aware table chunking disambiguated `checkout-api` (`doc-073#p3`), hitting `1.00` `table_numeric` `Recall@5` across all three contextualized engines.

### Case 5 — `multi-hop gap` (`q-101`)
- **Query**: *"During the checkout-api incident caused by holiday checkout traffic surge causing cgroup memory exhaustion, what configuration parameter and CLI command resolve the downstream fault?"* (`multi_hop_reasoning`)
- **`hybrid_rrf` / `contextual_retrieval` / `rerank_corrective` Failure**:
  - **Hit**: `hybrid_rrf::doc-049::c01` (`doc-049#p2`, rank `#1`)
  - **Detail**: Retrieved Hop-1 postmortem (`doc-049#p2`, emitting `ERR_CACHE_POOL_904`), but missed Hop-2 mitigation (`doc-085#p4`, `cache_proxy.hop_guard.cap_1=64` / `rbctl apply --target=cache --set cache_proxy.hop_guard.cap_1=64`) because `doc-085#p4` shares zero surface incident nouns with the query.
- **Recovery (`graph_hybrid`)**:
  - NetworkX 2-hop traversal followed `svc:checkout-api -> passage:doc-049#p2 -> EMITS_ERROR -> err:ERR_CACHE_POOL_904 -> MITIGATED_BY -> passage:doc-085#p4` (`graph_boost=0.09`), achieving `0.97` `multi_hop_reasoning` `Recall@5` (`+31.0 pp` vs `naive_dense`).

### Case 6 — `unsupported citation` (`q-251`)
- **Query**: *"What is the v3 GraphQL federation burst quota and schema directive for checkout-api?"* (`unanswerable_abstention`)
- **`naive_dense` (plus `hybrid_rrf`, `contextual_retrieval`, `graph_hybrid`) Failure**:
  - **Hit**: `naive_dense::doc-026::c00` (`doc-026#p1`, `checkout-api`, `top_confidence=0.54`)
  - **Detail**: Cited an active `v2` resilience spec (`doc-026`) as distractor evidence for a non-existent `v3 GraphQL` spec.
- **Recovery (`rerank_corrective`)**:
  - Hard-anchor verification detected missing `v3` and `GraphQL` anchors in top-3 candidates, ran deterministic CRAG rewrite, and abstained cleanly (`Abstention Precision = 0.9804`, `Abstention Recall = 1.0000`, `1.00` unanswerable faithfulness).

---

## 3. Honest All-Engine Failures (`15 / 300` Queries)

Even with `v4` calibration, `15` queries failed across all 5 engines. Two distinct root causes explain every all-engine failure:

1. **Multi-Hop Rank-1/2 Displacement & Deep Chain Gaps (`3` multi-hop queries: `q-145`, `q-149`, `q-150`)**:
   - Example (`q-145`): *"During the audit-trail incident caused by Merkle segment compaction pause blocking audit log flushes, what configuration parameter and CLI command resolve the downstream fault?"*
   - In `graph_hybrid`, `q-145`, `q-149`, and `q-150` failed when competing entity edges (`svc:*` fan-out or intermediate config hubs) promoted an adjacent service's mitigation passage into top-5 ahead of the exact Hop-2 passage, leaving 3/50 multi-hop queries with 1/2 passages (`0.97` `Recall@5`).
2. **Conceptual Paraphrase Vocabulary Gap (`12` paraphrase queries, e.g., `q-202`, `q-209`)**:
   - Example (`q-202`): *"What mechanism prevents ledger-service from crashing due to memory exhaustion on unbounded payload buffering?"* (`GT: doc-098#p3`, required facts: `bounded ring buffers`, `load shedding`).
   - Example (`q-209`): *"What safeguards prevent payout-worker from leaking internal metadata endpoints when fetching caller-supplied URLs?"*
   - Because `paraphrase_conceptual` queries rephrase concepts with low lexical overlap (`bounded ring buffers` vs `unbounded payload buffering`) and our lean SVD index (`128` components over TF-IDF bigrams, `<512MB` RAM) lacks dense neural semantic similarity for rare phrasing combinations not covered by `CONCEPT_SYNONYM_GROUPS`, all 5 engines topped out at `0.36–0.42` `Recall@5` on `paraphrase_conceptual`.
