"""Automated 7-class Failure-Mode Autopsy Engine for RetrievalBench."""

from __future__ import annotations

from packages.contracts.schemas import (
    AutopsyEvidence,
    AutopsySummary,
    Chunk,
    DocStatus,
    Document,
    EngineId,
    FailureAutopsyRecord,
    FailureClass,
    GoldenQuery,
    PassageSpan,
    QueryCategory,
    RankedHit,
    RetrievalTrace,
)
from packages.engines.text_utils import extract_hard_anchors, extract_symbols
from packages.evals.metrics import QueryEvalResult, hit_matches_passage


def _excerpt(text: str, max_len: int = 220) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def _missing_lexical_tokens(query: str, candidate_texts: list[str]) -> list[str]:
    """Return exact query symbols/acronyms/numbers absent from candidate_texts."""
    anchors = extract_hard_anchors(query)
    targets: list[str] = []
    seen: set[str] = set()
    for group_key in (
        "err_codes",
        "headers",
        "dotted_keys",
        "snake_keys",
        "camel_terms",
        "acronyms",
        "numbers",
        "endpoints",
    ):
        for item in anchors[group_key]:
            low = item.lower()
            if low not in seen:
                seen.add(low)
                targets.append(item)

    for sym in extract_symbols(query):
        if sym in anchors["services"]:
            continue
        low = sym.lower()
        if low not in seen:
            seen.add(low)
            targets.append(sym)

    blob_low = "\n".join(candidate_texts).lower()
    return [tok for tok in targets if tok.lower() not in blob_low]


def _chunk_passage_overlap(chunk: Chunk, passage: PassageSpan) -> int:
    if chunk.doc_id != passage.doc_id:
        return 0
    return max(
        0,
        min(chunk.end_char, passage.end_char) - max(chunk.start_char, passage.start_char),
    )


def _trace_summary(trace: RetrievalTrace, eval_res: QueryEvalResult) -> str:
    if trace.abstained:
        return (
            f"Abstained (conf={trace.top_confidence:.2f}): "
            f"{_excerpt(trace.abstention_reason or 'low confidence', 120)}"
        )
    if not trace.hits:
        return "No hits returned."
    top = trace.hits[0]
    if eval_res.expected_abstention:
        return (
            f"Did not abstain (conf={trace.top_confidence:.2f}); "
            f"top hit {top.doc_id} ({top.service}, score={top.scores.final_score:.4f})"
        )
    return (
        f"Recall@5={eval_res.recall_at_5:.2f}, Faithfulness={eval_res.faithfulness:.2f}; "
        f"top hit {top.doc_id} {top.source_passage_ids} (score={top.scores.final_score:.4f})"
    )


def classify_failure(
    *,
    query: GoldenQuery,
    engine_id: EngineId,
    trace: RetrievalTrace,
    eval_result: QueryEvalResult,
    documents_by_id: dict[str, Document],
    passages_by_id: dict[str, PassageSpan],
    stage1_passage_ids: list[str] | None = None,
    stage1_texts: list[str] | None = None,
    chunks_by_id: dict[str, Chunk] | None = None,
    superseded_doc_ids: set[str] | None = None,
) -> tuple[FailureClass, str, list[AutopsyEvidence]]:
    """Classify a failed (engine_id, query) evaluation into the 7-class FailureClass taxonomy."""
    stage1_pids = set(stage1_passage_ids or [])
    superseded = superseded_doc_ids or {
        d.supersedes_doc_id for d in documents_by_id.values() if d.supersedes_doc_id
    }

    # 1. Unanswerable query where engine failed to abstain -> unsupported citation
    if query.expected_abstention and not trace.abstained:
        evidence: list[AutopsyEvidence] = []
        for hit in trace.hits[:2]:
            evidence.append(
                AutopsyEvidence(
                    doc_id=hit.doc_id,
                    passage_id=hit.source_passage_ids[0] if hit.source_passage_ids else None,
                    chunk_id=hit.chunk_id,
                    excerpt=_excerpt(hit.text),
                    detail=(
                        f"Rank-{hit.rank} distractor from {hit.doc_id} ({hit.service}) cited "
                        f"without abstention (top_confidence={trace.top_confidence:.2f})."
                    ),
                )
            )
        if not evidence:
            evidence.append(
                AutopsyEvidence(
                    excerpt=query.text,
                    detail="Engine failed to trigger abstention on unanswerable query.",
                )
            )
        return (
            FailureClass.UNSUPPORTED_CITATION,
            (
                f"{engine_id.value} failed to abstain on unanswerable query {query.query_id} "
                f"and emitted distractor citations ({query.failure_trap})."
            ),
            evidence,
        )

    gt_pids = list(dict.fromkeys(query.ground_truth_passage_ids))
    gt_passages = [passages_by_id[pid] for pid in gt_pids if pid in passages_by_id]
    gt_doc_ids = {p.doc_id for p in gt_passages}
    gt_services = {
        documents_by_id[did].service for did in gt_doc_ids if did in documents_by_id
    }

    # 2. False-abstention handling (answerable query where engine abstained)
    if not query.expected_abstention and trace.abstained:
        if any(pid in stage1_pids for pid in gt_pids):
            matched_pids = [pid for pid in gt_pids if pid in stage1_pids]
            p_obj = passages_by_id.get(matched_pids[0])
            return (
                FailureClass.RERANK_DROP,
                (
                    f"{engine_id.value} retrieved ground-truth passage {matched_pids[0]} in "
                    f"Stage-1 candidates, but CRAG confidence calibration falsely abstained "
                    f"(conf={trace.top_confidence:.2f})."
                ),
                [
                    AutopsyEvidence(
                        doc_id=p_obj.doc_id if p_obj else None,
                        passage_id=matched_pids[0],
                        excerpt=_excerpt(p_obj.text if p_obj else query.text),
                        detail=(
                            "Ground-truth passage was present in Stage-1 candidate pool before "
                            f"false abstention ({trace.abstention_reason or 'low confidence'})."
                        ),
                    )
                ],
            )

        cand_texts = stage1_texts if stage1_texts is not None else [h.text for h in trace.hits]
        missing_lex = _missing_lexical_tokens(query.text, cand_texts)
        if missing_lex:
            p_obj = gt_passages[0] if gt_passages else None
            return (
                FailureClass.LEXICAL_ACRONYM_MISS,
                (
                    f"{engine_id.value} missed exact symbol/acronym {missing_lex[:3]} in Stage-1 "
                    "candidates and triggered false abstention."
                ),
                [
                    AutopsyEvidence(
                        doc_id=p_obj.doc_id if p_obj else None,
                        passage_id=p_obj.passage_id if p_obj else None,
                        excerpt=_excerpt(p_obj.text if p_obj else query.text),
                        detail=(
                            f"Missing lexical anchors {missing_lex[:4]} in candidate chunks "
                            "led to false abstention."
                        ),
                    )
                ],
            )

        p_obj = gt_passages[0] if gt_passages else None
        return (
            FailureClass.SEMANTIC_DRIFT,
            (
                f"{engine_id.value} drifted away from target concept/service and falsely "
                f"abstained (conf={trace.top_confidence:.2f})."
            ),
            [
                AutopsyEvidence(
                    doc_id=p_obj.doc_id if p_obj else None,
                    passage_id=p_obj.passage_id if p_obj else None,
                    excerpt=_excerpt(p_obj.text if p_obj else query.text),
                    detail=(
                        f"Semantic alignment failed before CRAG gate "
                        f"({trace.abstention_reason or 'low confidence'})."
                    ),
                )
            ],
        )

    top5 = trace.hits[:5]
    top10 = trace.hits[:10]
    matched5 = set(eval_result.matched_gt_in_top5)
    missing_gt_pids = [pid for pid in gt_pids if pid not in matched5]

    # Determine first rank of any matched GT passage in top-5
    first_gt_rank = 999
    for hit in top5:
        if any(hit_matches_passage(hit, pid, query, passages_by_id) for pid in gt_pids):
            first_gt_rank = min(first_gt_rank, hit.rank)

    # 3. Stale-version conflict
    if query.target_version == "v2" or query.category == QueryCategory.VERSION_CONFLICT:
        stale_hits: list[RankedHit] = []
        for hit in top5:
            is_stale = (
                hit.status == DocStatus.DEPRECATED
                or hit.doc_id in superseded
                or hit.version.lower().startswith("v1")
            )
            if (
                is_stale
                and (not gt_services or hit.service in gt_services)
                and hit.rank < first_gt_rank
            ):
                stale_hits.append(hit)
        if stale_hits:
            stale = stale_hits[0]
            target_p = gt_passages[0] if gt_passages else None
            ev = [
                AutopsyEvidence(
                    doc_id=stale.doc_id,
                    passage_id=stale.source_passage_ids[0] if stale.source_passage_ids else None,
                    chunk_id=stale.chunk_id,
                    excerpt=_excerpt(stale.text),
                    detail=(
                        f"Stale {stale.version} ({stale.status.value}) chunk from {stale.doc_id} "
                        f"ranked at #{stale.rank} ahead of active v2 target."
                    ),
                )
            ]
            if target_p is not None:
                ev.append(
                    AutopsyEvidence(
                        doc_id=target_p.doc_id,
                        passage_id=target_p.passage_id,
                        excerpt=_excerpt(target_p.text),
                        detail=(
                            f"Expected active v2 passage {target_p.passage_id} "
                            f"({query.required_facts})."
                        ),
                    )
                )
            return (
                FailureClass.STALE_VERSION_CONFLICT,
                (
                    f"{engine_id.value} ranked stale {stale.version} doc {stale.doc_id} at "
                    f"rank #{stale.rank}, displacing active v2 target {gt_pids[0]}."
                ),
                ev,
            )

    # 4. Multi-hop gap (1 of 2 passages retrieved, 2nd hop missing)
    if (
        query.category == QueryCategory.MULTI_HOP_REASONING
        and len(gt_pids) == 2
        and len(matched5) == 1
    ):
        found_pid = next(iter(matched5))
        missing_pid = [pid for pid in gt_pids if pid != found_pid][0]
        found_hit = next(
            (h for h in top5 if hit_matches_passage(h, found_pid, query, passages_by_id)),
            top5[0] if top5 else None,
        )
        missing_p = passages_by_id.get(missing_pid)
        ev = []
        if found_hit is not None:
            ev.append(
                AutopsyEvidence(
                    doc_id=found_hit.doc_id,
                    passage_id=found_pid,
                    chunk_id=found_hit.chunk_id,
                    excerpt=_excerpt(found_hit.text),
                    detail=f"Hop-1 passage {found_pid} retrieved at rank #{found_hit.rank}.",
                )
            )
        if missing_p is not None:
            ev.append(
                AutopsyEvidence(
                    doc_id=missing_p.doc_id,
                    passage_id=missing_p.passage_id,
                    excerpt=_excerpt(missing_p.text),
                    detail=(
                        f"Missed Hop-2 passage {missing_pid} via bridge "
                        f"{' -> '.join(query.hop_chain) if query.hop_chain else 'entity link'}."
                    ),
                )
            )
        return (
            FailureClass.MULTI_HOP_GAP,
            (
                f"{engine_id.value} retrieved Hop-1 {found_pid} in top-5 but failed to "
                f"traverse to Hop-2 passage {missing_pid}."
            ),
            ev,
        )

    # 5. Chunk-boundary split
    split_hits: list[tuple[RankedHit, PassageSpan, int]] = []
    for hit in top5:
        if hit.doc_id not in gt_doc_ids:
            continue
        chunk_obj = chunks_by_id.get(hit.chunk_id) if chunks_by_id else None
        for pid in gt_pids:
            p_obj = passages_by_id.get(pid)
            if p_obj is None or p_obj.doc_id != hit.doc_id:
                continue
            overlap = _chunk_passage_overlap(chunk_obj, p_obj) if chunk_obj is not None else 0
            in_source = pid in hit.source_passage_ids
            intact = hit_matches_passage(hit, pid, query, passages_by_id)
            if (in_source and not intact) or (
                overlap > 0 and (pid in missing_gt_pids or eval_result.faithfulness < 0.5)
            ):
                split_hits.append((hit, p_obj, overlap))
    if split_hits:
        hit, p_obj, overlap = split_hits[0]
        return (
            FailureClass.CHUNK_BOUNDARY_SPLIT,
            (
                f"{engine_id.value} chunk {hit.chunk_id} split target passage {p_obj.passage_id} "
                f"across chunk boundaries (overlap={overlap} chars), severing intact facts."
            ),
            [
                AutopsyEvidence(
                    doc_id=hit.doc_id,
                    passage_id=p_obj.passage_id,
                    chunk_id=hit.chunk_id,
                    excerpt=_excerpt(hit.text),
                    detail=(
                        f"Chunk at rank #{hit.rank} partially overlapped {p_obj.passage_id} "
                        f"({overlap} chars) without keeping required facts intact."
                    ),
                ),
                AutopsyEvidence(
                    doc_id=p_obj.doc_id,
                    passage_id=p_obj.passage_id,
                    excerpt=_excerpt(p_obj.text),
                    detail=(
                        f"Full canonical passage {p_obj.passage_id} "
                        f"containing {query.required_facts}."
                    ),
                ),
            ],
        )

    # 6. Rerank drop (GT passage in Stage-1 top-20 or ranks 6..10, dropped from top-5)
    stage1_dropped = [pid for pid in missing_gt_pids if pid in stage1_pids]
    rank6_10_hits = [
        (h, pid)
        for h in top10[5:]
        for pid in missing_gt_pids
        if hit_matches_passage(h, pid, query, passages_by_id)
    ]
    if stage1_dropped or rank6_10_hits:
        dropped_pid = rank6_10_hits[0][1] if rank6_10_hits else stage1_dropped[0]
        p_obj = passages_by_id.get(dropped_pid)
        ev = []
        if rank6_10_hits:
            h_drop = rank6_10_hits[0][0]
            ev.append(
                AutopsyEvidence(
                    doc_id=h_drop.doc_id,
                    passage_id=dropped_pid,
                    chunk_id=h_drop.chunk_id,
                    excerpt=_excerpt(h_drop.text),
                    detail=(
                        f"Target passage {dropped_pid} appeared at rank #{h_drop.rank} "
                        "(outside top-5 cutoff) after scoring."
                    ),
                )
            )
        elif p_obj is not None:
            ev.append(
                AutopsyEvidence(
                    doc_id=p_obj.doc_id,
                    passage_id=dropped_pid,
                    excerpt=_excerpt(p_obj.text),
                    detail=(
                        f"Target passage {dropped_pid} was present in Stage-1 top-20 pool "
                        "but pushed out of top-5."
                    ),
                )
            )
        if top5:
            ev.append(
                AutopsyEvidence(
                    doc_id=top5[0].doc_id,
                    passage_id=(
                        top5[0].source_passage_ids[0]
                        if top5[0].source_passage_ids
                        else None
                    ),
                    chunk_id=top5[0].chunk_id,
                    excerpt=_excerpt(top5[0].text),
                    detail=(
                        f"Displaced by rank #1 hit {top5[0].doc_id} "
                        f"(score={top5[0].scores.final_score:.4f})."
                    ),
                )
            )
        return (
            FailureClass.RERANK_DROP,
            (
                f"{engine_id.value} found {dropped_pid} in Stage-1 candidates but dropped it "
                "below the top-5 cutoff during final ranking."
            ),
            ev,
        )

    # 7. Lexical / acronym miss
    top5_texts = [h.text for h in top5]
    missing_lex = _missing_lexical_tokens(query.text, top5_texts)
    if missing_lex and missing_gt_pids:
        target_p = passages_by_id.get(missing_gt_pids[0])
        ev = []
        if top5:
            ev.append(
                AutopsyEvidence(
                    doc_id=top5[0].doc_id,
                    passage_id=(
                        top5[0].source_passage_ids[0]
                        if top5[0].source_passage_ids
                        else None
                    ),
                    chunk_id=top5[0].chunk_id,
                    excerpt=_excerpt(top5[0].text),
                    detail=(
                        f"Top-5 hits missed exact lexical token(s) {missing_lex[:4]} "
                        f"(rank #1 hit was {top5[0].doc_id})."
                    ),
                )
            )
        if target_p is not None:
            ev.append(
                AutopsyEvidence(
                    doc_id=target_p.doc_id,
                    passage_id=target_p.passage_id,
                    excerpt=_excerpt(target_p.text),
                    detail=f"Target passage {target_p.passage_id} in corpus holds exact symbol(s).",
                )
            )
        return (
            FailureClass.LEXICAL_ACRONYM_MISS,
            (
                f"{engine_id.value} missed exact symbol/acronym/numeric token(s) "
                f"{missing_lex[:3]} in top-5 results."
            ),
            ev,
        )

    # 8. Answerable unsupported citation vs semantic drift fallback
    if (
        len(matched5) == 0
        and eval_result.faithfulness < 0.5
        and query.category != QueryCategory.PARAPHRASE_CONCEPTUAL
        and trace.hits
        and any(h.doc_id in gt_doc_ids or h.service in gt_services for h in top5[:3])
        and trace.supported_claims > 0
    ):
        top1 = top5[0]
        return (
            FailureClass.UNSUPPORTED_CITATION,
            (
                f"{engine_id.value} retrieved same-service distractor {top1.doc_id} with zero "
                "ground-truth passage match and emitted ungrounded claims "
                f"(faith={eval_result.faithfulness:.2f})."
            ),
            [
                AutopsyEvidence(
                    doc_id=top1.doc_id,
                    passage_id=top1.source_passage_ids[0] if top1.source_passage_ids else None,
                    chunk_id=top1.chunk_id,
                    excerpt=_excerpt(top1.text),
                    detail=(
                        f"Rank #1 hit {top1.doc_id} emitted claims lacking "
                        f"required facts {query.required_facts}."
                    ),
                )
            ],
        )

    # Semantic drift fallback
    target_p = gt_passages[0] if gt_passages else None
    ev = []
    if top5:
        ev.append(
            AutopsyEvidence(
                doc_id=top5[0].doc_id,
                passage_id=top5[0].source_passage_ids[0] if top5[0].source_passage_ids else None,
                chunk_id=top5[0].chunk_id,
                excerpt=_excerpt(top5[0].text),
                detail=(
                    f"Top-5 drifted onto {top5[0].doc_id} ({top5[0].service}) "
                    "with zero ground-truth passage overlap."
                ),
            )
        )
    if target_p is not None:
        ev.append(
            AutopsyEvidence(
                doc_id=target_p.doc_id,
                passage_id=target_p.passage_id,
                excerpt=_excerpt(target_p.text),
                detail=(
                    f"Expected passage {target_p.passage_id} "
                    f"({documents_by_id[target_p.doc_id].service})."
                ),
            )
        )
    return (
        FailureClass.SEMANTIC_DRIFT,
        (
            f"{engine_id.value} drifted onto topically adjacent documents "
            f"({top5[0].service if top5 else 'none'}) instead of {sorted(gt_services)}."
        ),
        ev,
    )


def _select_showcase_query_id(
    queries: list[GoldenQuery],
    eval_by_engine: dict[EngineId, dict[str, QueryEvalResult]],
) -> str:
    """Select default_showcase_query_id where naive_dense failed & rerank/graph recovered."""
    preferred_categories = (
        QueryCategory.VERSION_CONFLICT,
        QueryCategory.EXACT_SYMBOL_LOOKUP,
        QueryCategory.MULTI_HOP_REASONING,
        QueryCategory.TABLE_NUMERIC,
        QueryCategory.PARAPHRASE_CONCEPTUAL,
    )
    candidates_by_priority: list[tuple[int, str]] = []
    for q in queries:
        qid = q.query_id
        naive_passed = eval_by_engine[EngineId.NAIVE_DENSE][qid].passed
        rerank_passed = eval_by_engine[EngineId.RERANK_CORRECTIVE][qid].passed
        graph_passed = eval_by_engine[EngineId.GRAPH_HYBRID][qid].passed
        if not naive_passed and (rerank_passed or graph_passed):
            cat_rank = (
                preferred_categories.index(q.category)
                if q.category in preferred_categories
                else 99
            )
            both_bonus = 0 if (rerank_passed and graph_passed) else 1
            candidates_by_priority.append((both_bonus * 10 + cat_rank, qid))

    if candidates_by_priority:
        candidates_by_priority.sort(key=lambda item: (item[0], item[1]))
        return candidates_by_priority[0][1]

    # Fallback if somehow no naive failure was recovered
    for q in queries:
        qid = q.query_id
        if any(eval_by_engine[eid][qid].passed for eid in EngineId):
            return qid
    return queries[0].query_id


def run_autopsy(
    *,
    documents: list[Document],
    queries: list[GoldenQuery],
    traces_by_engine: dict[EngineId, dict[str, RetrievalTrace]],
    eval_by_engine: dict[EngineId, dict[str, QueryEvalResult]],
    stage1_passages_by_engine: dict[EngineId, dict[str, list[str]]] | None = None,
    stage1_texts_by_engine: dict[EngineId, dict[str, list[str]]] | None = None,
    chunks_by_engine: dict[EngineId, dict[str, Chunk]] | None = None,
) -> AutopsySummary:
    """Build complete AutopsySummary across all 5 engines x 300 queries."""
    documents_by_id = {d.doc_id: d for d in documents}
    passages_by_id = {p.passage_id: p for d in documents for p in d.passages}
    superseded_doc_ids = {d.supersedes_doc_id for d in documents if d.supersedes_doc_id}

    failure_counts_by_class: dict[FailureClass, int] = {fc: 0 for fc in FailureClass}
    failure_counts_by_engine: dict[EngineId, dict[FailureClass, int]] = {
        eid: {fc: 0 for fc in FailureClass} for eid in EngineId
    }

    records_by_key: dict[tuple[str, EngineId], FailureAutopsyRecord] = {}
    failed_records: list[FailureAutopsyRecord] = []

    recovered_count = 0
    all_engine_fail_count = 0

    for query in queries:
        qid = query.query_id
        recovered_by = [
            eid for eid in EngineId if eval_by_engine[eid][qid].passed
        ]
        all_failed = len(recovered_by) == 0
        any_failed = len(recovered_by) < len(EngineId)
        if all_failed:
            all_engine_fail_count += 1
        elif any_failed:
            recovered_count += 1

        naive_trace = traces_by_engine[EngineId.NAIVE_DENSE][qid]
        naive_eval = eval_by_engine[EngineId.NAIVE_DENSE][qid]
        naive_summary = _trace_summary(naive_trace, naive_eval)

        winning_summary: str | None = None
        for pref_eid in (
            EngineId.RERANK_CORRECTIVE,
            EngineId.GRAPH_HYBRID,
            EngineId.CONTEXTUAL_RETRIEVAL,
            EngineId.HYBRID_RRF,
            EngineId.NAIVE_DENSE,
        ):
            if pref_eid in recovered_by:
                winning_summary = (
                    f"{pref_eid.value}: "
                    + _trace_summary(
                        traces_by_engine[pref_eid][qid],
                        eval_by_engine[pref_eid][qid],
                    )
                )
                break

        for eid in EngineId:
            eval_res = eval_by_engine[eid][qid]
            trace = traces_by_engine[eid][qid]
            if eval_res.passed:
                pass_ev: list[AutopsyEvidence] = []
                if trace.abstained:
                    pass_ev.append(
                        AutopsyEvidence(
                            excerpt=_excerpt(trace.abstention_reason or "Abstained cleanly"),
                            detail="Engine correctly abstained on unanswerable query.",
                        )
                    )
                elif trace.hits:
                    top_hit = trace.hits[0]
                    pass_ev.append(
                        AutopsyEvidence(
                            doc_id=top_hit.doc_id,
                            passage_id=(
                                top_hit.source_passage_ids[0]
                                if top_hit.source_passage_ids
                                else None
                            ),
                            chunk_id=top_hit.chunk_id,
                            excerpt=_excerpt(top_hit.text),
                            detail=(
                                f"Passed with Recall@5={eval_res.recall_at_5:.2f}, "
                                f"Faithfulness={eval_res.faithfulness:.2f}."
                            ),
                        )
                    )
                rec = FailureAutopsyRecord(
                    autopsy_id=f"aut-{qid}-{eid.value}",
                    query_id=qid,
                    query_text=query.text,
                    category=query.category,
                    engine_id=eid,
                    passed=True,
                    failure_class=None,
                    root_cause_summary=(
                        f"{eid.value} passed {qid} "
                        f"(Recall@5={eval_res.recall_at_5:.2f}, Faith={eval_res.faithfulness:.2f})."
                    ),
                    evidence=pass_ev,
                    recovered_by=recovered_by,
                    all_engines_failed=False,
                    naive_trace_summary=naive_summary,
                    winning_trace_summary=winning_summary,
                )
                records_by_key[(qid, eid)] = rec
                continue

            stage1_pids = (
                stage1_passages_by_engine.get(eid, {}).get(qid)
                if stage1_passages_by_engine
                else None
            )
            stage1_texts = (
                stage1_texts_by_engine.get(eid, {}).get(qid)
                if stage1_texts_by_engine
                else None
            )
            chunks_map = chunks_by_engine.get(eid) if chunks_by_engine else None

            f_class, summary, evidence = classify_failure(
                query=query,
                engine_id=eid,
                trace=trace,
                eval_result=eval_res,
                documents_by_id=documents_by_id,
                passages_by_id=passages_by_id,
                stage1_passage_ids=stage1_pids,
                stage1_texts=stage1_texts,
                chunks_by_id=chunks_map,
                superseded_doc_ids=superseded_doc_ids,
            )
            failure_counts_by_class[f_class] += 1
            failure_counts_by_engine[eid][f_class] += 1

            rec = FailureAutopsyRecord(
                autopsy_id=f"aut-{qid}-{eid.value}",
                query_id=qid,
                query_text=query.text,
                category=query.category,
                engine_id=eid,
                passed=False,
                failure_class=f_class,
                root_cause_summary=summary,
                evidence=evidence,
                recovered_by=recovered_by,
                all_engines_failed=all_failed,
                naive_trace_summary=naive_summary,
                winning_trace_summary=winning_summary,
            )
            records_by_key[(qid, eid)] = rec
            failed_records.append(rec)

    showcase_qid = _select_showcase_query_id(queries, eval_by_engine)
    showcase_records = [records_by_key[(showcase_qid, eid)] for eid in EngineId]

    return AutopsySummary(
        total_queries=len(queries),
        total_evaluations=len(queries) * len(EngineId),
        failure_counts_by_class=failure_counts_by_class,
        failure_counts_by_engine=failure_counts_by_engine,
        recovered_count=recovered_count,
        all_engine_fail_count=all_engine_fail_count,
        default_showcase_query_id=showcase_qid,
        showcase_records=showcase_records,
        records=failed_records,
    )
