"""Rerank + Corrective RAG engine: Contextual RRF -> Cross-Feature Rerank -> CRAG Gate."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from packages.contracts.schemas import (
    Chunk,
    DocFormat,
    DocStatus,
    Document,
    EngineId,
    EngineTuningConfig,
    RankedHit,
    RetrievalTrace,
    RuntimeMode,
    ScoreBreakdown,
)
from packages.engines.contextual_retrieval import ContextualRetrievalEngine
from packages.engines.hybrid_rrf import CandidateScore
from packages.engines.text_utils import (
    STOPWORDS,
    build_extractive_answer_and_faithfulness,
    conceptual_term_coverage,
    expand_conceptual_text,
    extract_hard_anchors,
    extract_symbols,
    min_token_proximity,
    rewrite_query_deterministic,
    stem_token,
    tokenize_text,
)

_LEGACY_QUERY_RE = re.compile(
    r"\b(?:v1|v1\.0|legacy|deprecated|old\s+version|prior\s+version)\b", re.I
)
_V2_QUERY_RE = re.compile(r"\b(?:v2|v2\.0|active|current|latest|new\s+version)\b", re.I)
_MULTI_HOP_HINT_RE = re.compile(
    r"\b(?:mitigat|resolv|remediat|depend|downstream|upstream|runbook|causes)\b", re.I
)


@dataclass(slots=True)
class RerankedCandidate:
    base: CandidateScore
    exact_symbol_match: float
    version_freshness: float
    heading_overlap: float
    proximity_score: float
    rerank_score: float
    version_boost: float
    final_score: float


class RerankCorrectiveEngine(ContextualRetrievalEngine):
    """Contextual Hybrid RRF + Cross-Feature Reranker + CRAG Rewrite & Abstention."""

    engine_id = EngineId.RERANK_CORRECTIVE
    display_name = "Rerank + Corrective RAG"

    def __init__(self) -> None:
        super().__init__()
        self._superseded_doc_ids: set[str] = set()
        self._api_migration_v2_services: set[str] = set()

    def build_index(self, documents: list[Document], config: EngineTuningConfig) -> None:
        super().build_index(documents, config)
        self._superseded_doc_ids = {
            doc.supersedes_doc_id for doc in documents if doc.supersedes_doc_id
        }
        self._api_migration_v2_services = {
            doc.service
            for doc in documents
            if doc.doc_format == DocFormat.API_MIGRATION
            and doc.status == DocStatus.ACTIVE
            and doc.version.lower().startswith("v2")
        }

    def _compute_features_and_rerank(
        self,
        query: str,
        candidates: list[CandidateScore],
    ) -> list[RerankedCandidate]:
        if not candidates or self.config is None:
            return []

        max_rrf = max((c.rrf_score for c in candidates), default=1.0)
        if max_rrf <= 0.0:
            max_rrf = 1.0

        anchors = extract_hard_anchors(query)
        q_symbols = [
            s
            for s in extract_symbols(query)
            if s not in anchors["services"]
        ]
        q_numbers = anchors["numbers"]
        q_acronyms = anchors["acronyms"]
        q_tokens = [
            t
            for t in tokenize_text(query, include_subtokens=True)
            if t not in STOPWORDS and len(t) >= 2
        ]
        expanded_q_tokens = [
            t
            for t in tokenize_text(expand_conceptual_text(query), include_subtokens=True)
            if t not in STOPWORDS and len(t) >= 2
        ]
        q_token_set = set(expanded_q_tokens)

        requests_legacy = bool(_LEGACY_QUERY_RE.search(query))
        requests_v2 = bool(_V2_QUERY_RE.search(query))

        stale_services_in_stage1: set[str] = set()
        for cand in candidates[:8]:
            ch = self.chunks[cand.chunk_idx]
            doc = self.documents_by_id[ch.doc_id]
            ver_l = ch.version.lower()
            if (
                ch.status == DocStatus.DEPRECATED
                or ch.doc_id in self._superseded_doc_ids
                or (
                    doc.doc_format == DocFormat.API_MIGRATION
                    and ver_l.startswith("v1")
                    and ch.service in self._api_migration_v2_services
                )
            ):
                stale_services_in_stage1.add(ch.service)

        top6_doc_ids = {self.chunks[c.chunk_idx].doc_id for c in candidates[:8]}
        reranked: list[RerankedCandidate] = []
        for cand in candidates:
            chunk = self.chunks[cand.chunk_idx]
            doc = self.documents_by_id[chunk.doc_id]
            body_low = chunk.text.lower()

            # 1. Exact symbol match (strict code/error/config/header symbols, not service names)
            sym_targets = list(dict.fromkeys(q_symbols + q_numbers + q_acronyms))
            if sym_targets:
                sym_hits = 0.0
                for sym in sym_targets:
                    s_low = sym.lower()
                    if sym in chunk.text or s_low in body_low:
                        sym_hits += 1.0
                exact_symbol_match = min(1.0, sym_hits / len(sym_targets))
            else:
                exact_symbol_match = 0.0

            # 2. Version freshness
            ver_low = chunk.version.lower()
            is_stale_v1 = (
                chunk.status == DocStatus.DEPRECATED
                or chunk.doc_id in self._superseded_doc_ids
                or (
                    doc.doc_format == DocFormat.API_MIGRATION
                    and ver_low.startswith("v1")
                    and chunk.service in self._api_migration_v2_services
                )
            )
            if requests_legacy:
                if is_stale_v1 or ver_low.startswith("v1"):
                    version_freshness = 0.9
                elif ver_low.startswith("v2"):
                    version_freshness = -0.5
                else:
                    version_freshness = 0.0
            else:
                if is_stale_v1:
                    version_freshness = -0.8
                elif chunk.status == DocStatus.ACTIVE and ver_low.startswith("v2"):
                    if requests_v2:
                        version_freshness = 1.0
                    elif chunk.service in stale_services_in_stage1 or (
                        doc.supersedes_doc_id is not None
                        and doc.supersedes_doc_id in top6_doc_ids
                    ):
                        version_freshness = 0.45
                    else:
                        version_freshness = 0.25
                elif chunk.status == DocStatus.ACTIVE:
                    version_freshness = 0.25
                else:
                    version_freshness = -0.2

            # 3. Heading & service overlap (using conceptual expansion when exact symbols absent)
            heading_text = f"{doc.title} {chunk.section_title} {chunk.service}"
            h_tokens = {
                t
                for t in tokenize_text(heading_text, include_subtokens=True)
                if t not in STOPWORDS and len(t) >= 2
            }
            if q_token_set and h_tokens:
                heading_overlap = len(q_token_set & h_tokens) / max(1, len(set(q_tokens)))
                heading_overlap = min(1.0, heading_overlap)
            else:
                heading_overlap = 0.0

            # 4. Proximity score (conceptual tokens help when exact symbols are absent)
            doc_tokens = tokenize_text(chunk.text, include_subtokens=True)
            prox_terms = q_tokens if sym_targets else expanded_q_tokens
            proximity_score = min_token_proximity(prox_terms, doc_tokens)

            rrf_norm = cand.rrf_score / max_rrf
            rerank_score = (
                self.config.rerank_symbol_weight * exact_symbol_match
                + self.config.rerank_heading_weight * heading_overlap
                + self.config.rerank_proximity_weight * proximity_score
            )
            relevance_gate = min(1.0, 0.25 + 0.75 * rrf_norm)
            version_boost = self.config.rerank_version_weight * version_freshness * relevance_gate
            final_score = rrf_norm + rerank_score + version_boost

            reranked.append(
                RerankedCandidate(
                    base=cand,
                    exact_symbol_match=exact_symbol_match,
                    version_freshness=version_freshness,
                    heading_overlap=heading_overlap,
                    proximity_score=proximity_score,
                    rerank_score=rerank_score,
                    version_boost=version_boost,
                    final_score=final_score,
                )
            )

        reranked.sort(key=lambda r: (r.final_score, r.base.rrf_score), reverse=True)
        return reranked

    def _has_meaningful_content(self, query: str) -> bool:
        if not query or not query.strip():
            return False
        if extract_symbols(query):
            return True
        anchors = extract_hard_anchors(query)
        if anchors["numbers"] or anchors["versions"]:
            return True
        meaningful_tokens = [
            t
            for t in tokenize_text(query, include_subtokens=False)
            if t not in STOPWORDS and len(t) >= 2
        ]
        return len(meaningful_tokens) > 0

    def _calibrate_confidence(
        self,
        original_query: str,
        ranked: list[RerankedCandidate],
    ) -> float:
        if not ranked or not self._has_meaningful_content(original_query):
            return 0.0

        top3 = ranked[:3]
        top3_chunks: list[Chunk] = [self.chunks[r.base.chunk_idx] for r in top3]
        top3_body = " ".join(c.text for c in top3_chunks).lower()
        top3_full = " ".join(
            f"{self.documents_by_id[c.doc_id].title} {c.service} {c.version} "
            f"{c.section_title} {c.text}"
            for c in top3_chunks
        ).lower()

        anchors = extract_hard_anchors(original_query)
        strict_body_items = (
            anchors["err_codes"]
            + anchors["headers"]
            + anchors["dotted_keys"]
            + anchors["snake_keys"]
            + anchors["endpoints"]
            + anchors["numbers"]
        )
        strict_meta_items = anchors["services"] + anchors["versions"] + anchors["doc_refs"]
        tech_terms = list(dict.fromkeys(anchors["camel_terms"] + anchors["acronyms"]))

        missing_strict = 0
        for item in strict_body_items:
            if item.lower() not in top3_body:
                missing_strict += 1
        for item in strict_meta_items:
            if item.lower() not in top3_full:
                missing_strict += 1

        missing_tech = 0
        oov_tech = 0
        for term in tech_terms:
            t_low = term.lower()
            if t_low not in top3_full:
                missing_tech += 1
                if t_low not in self.corpus_vocab and stem_token(t_low) not in self.corpus_stems:
                    oov_tech += 1

        # Cross-service mashup check: when query explicitly names a service AND
        # strict symbols/tech terms, verify they co-occur in at least one hit's doc/chunk
        cross_service_mismatch = False
        if (
            anchors["services"]
            and (strict_body_items or tech_terms)
            and not _MULTI_HOP_HINT_RE.search(original_query)
        ):
            svc_targets = [s.lower() for s in anchors["services"]]
            topic_targets = [t.lower() for t in (strict_body_items + tech_terms)]
            cooccur = False
            for c in top3_chunks:
                doc = self.documents_by_id[c.doc_id]
                c_all = (
                    f"{doc.title} {c.service} {c.version} {c.section_title} {c.text}"
                ).lower()
                has_svc = any(s in c_all for s in svc_targets)
                has_topic = any(t in c_all for t in topic_targets)
                if has_svc and has_topic:
                    cooccur = True
                    break
            if not cooccur:
                cross_service_mismatch = True

        # Conceptual / semantic coverage over top-3 chunks
        sem_cov = conceptual_term_coverage(
            original_query,
            [
                f"{self.documents_by_id[c.doc_id].title} {c.service} {c.section_title} {c.text}"
                for c in top3_chunks
            ],
        )

        top = ranked[0]
        bm25_norm = min(1.0, top.base.bm25_score / 8.0)
        dense_norm = min(1.0, max(0.0, top.base.dense_score))
        base_conf = (
            0.44 * sem_cov
            + 0.24 * dense_norm
            + 0.18 * bm25_norm
            + 0.14 * min(1.0, top.heading_overlap + 0.30)
        )
        # Boost clean conceptual / service-grounded matches where no hard anchors failed
        if (
            missing_strict == 0
            and missing_tech == 0
            and oov_tech == 0
            and not cross_service_mismatch
        ):
            if sem_cov >= 0.40:
                base_conf = min(1.0, base_conf + 0.22 * max(sem_cov, 0.65))
            if top.exact_symbol_match >= 0.8 or anchors["services"]:
                base_conf = min(1.0, base_conf + 0.12)

        if missing_strict > 0:
            return round(min(base_conf, 0.30) * (0.60**missing_strict), 4)
        if oov_tech > 0:
            return round(min(base_conf, 0.26) * (0.60**oov_tech), 4)
        if missing_tech > 0 and (missing_tech == len(tech_terms) or sem_cov < 0.6):
            return round(min(base_conf, 0.32) * (0.65**missing_tech), 4)
        if cross_service_mismatch:
            return round(min(base_conf, 0.32), 4)

        return round(max(0.0, min(1.0, base_conf)), 4)

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RuntimeMode = RuntimeMode.REPLAY,
    ) -> RetrievalTrace:
        t0 = time.perf_counter()
        if not self.chunks or self.config is None or not self._has_meaningful_content(query):
            reason = (
                "Insufficient grounded corpus support: empty index."
                if not self.chunks or self.config is None
                else (
                    "Insufficient grounded corpus support: top confidence 0.00 below "
                    f"threshold {self.config.abstention_threshold:.2f} "
                    "(query contains no meaningful terms or entities)"
                )
            )
            return RetrievalTrace(
                trace_id=self._make_trace_id(),
                query_text=query,
                engine_id=self.engine_id,
                hits=[],
                abstained=True,
                abstention_reason=reason,
                top_confidence=0.0,
                answer_summary=reason,
                faithfulness_score=1.0,
                supported_claims=0,
                total_claims=0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                mode=mode,
            )

        # Stage 1: Contextual Hybrid RRF (top-20)
        stage1 = self._rank_rrf_candidates(query=query, pool_n=25, candidate_limit=20)
        self.last_stage1_chunk_ids = [self.chunks[c.chunk_idx].chunk_id for c in stage1]
        self.last_stage1_passage_ids = list(
            dict.fromkeys(
                pid for c in stage1 for pid in self.chunks[c.chunk_idx].source_passage_ids
            )
        )

        # Stage 2: Cross-Feature Rerank
        reranked = self._compute_features_and_rerank(query=query, candidates=stage1)
        top_conf = self._calibrate_confidence(original_query=query, ranked=reranked)
        rewritten_query: str | None = None

        # Stage 3: Corrective RAG Rewrite if initial confidence is below trigger
        if top_conf < self.config.rewrite_trigger_threshold:
            candidate_rewrite = rewrite_query_deterministic(query)
            if candidate_rewrite.lower() != query.lower():
                rewritten_query = candidate_rewrite
                stage1_rw = self._rank_rrf_candidates(
                    query=candidate_rewrite, pool_n=25, candidate_limit=20
                )
                reranked_rw = self._compute_features_and_rerank(
                    query=candidate_rewrite, candidates=stage1_rw
                )
                conf_rw = self._calibrate_confidence(
                    original_query=query, ranked=reranked_rw
                )
                if conf_rw >= top_conf:
                    reranked = reranked_rw
                    top_conf = conf_rw

        # Abstention Gate
        if top_conf < self.config.abstention_threshold:
            reason = (
                f"Insufficient grounded corpus support: top confidence {top_conf:.2f} "
                f"below threshold {self.config.abstention_threshold:.2f} "
                "(missing key entity/fact alignment)"
            )
            summary, faithfulness, sup_claims, tot_claims = (
                build_extractive_answer_and_faithfulness(
                    query=query,
                    hits=[],
                    abstained=True,
                    abstention_reason=reason,
                    corpus_vocab=self.corpus_vocab,
                )
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RetrievalTrace(
                trace_id=self._make_trace_id(),
                query_text=query,
                rewritten_query=rewritten_query,
                engine_id=self.engine_id,
                hits=[],
                abstained=True,
                abstention_reason=reason,
                top_confidence=top_conf,
                answer_summary=summary,
                faithfulness_score=faithfulness,
                supported_claims=sup_claims,
                total_claims=tot_claims,
                latency_ms=round(elapsed, 3),
                mode=mode,
            )

        selected = reranked[:top_k]
        hits: list[RankedHit] = []
        for rank_idx, cand in enumerate(selected, start=1):
            breakdown = ScoreBreakdown(
                dense_score=round(cand.base.dense_score, 6),
                bm25_score=round(cand.base.bm25_score, 6),
                rrf_score=round(cand.base.rrf_score, 6),
                rerank_score=round(cand.rerank_score, 6),
                version_boost=round(cand.version_boost, 6),
                final_score=round(cand.final_score, 6),
            )
            hits.append(
                self._build_ranked_hit(
                    rank=rank_idx,
                    chunk=self.chunks[cand.base.chunk_idx],
                    scores=breakdown,
                    query=query,
                )
            )

        summary, faithfulness, sup_claims, tot_claims = build_extractive_answer_and_faithfulness(
            query=query,
            hits=hits,
            abstained=False,
            corpus_vocab=self.corpus_vocab,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        return RetrievalTrace(
            trace_id=self._make_trace_id(),
            query_text=query,
            rewritten_query=rewritten_query,
            engine_id=self.engine_id,
            hits=hits,
            abstained=False,
            top_confidence=top_conf,
            answer_summary=summary,
            faithfulness_score=faithfulness,
            supported_claims=sup_claims,
            total_claims=tot_claims,
            latency_ms=round(elapsed, 3),
            mode=mode,
        )
