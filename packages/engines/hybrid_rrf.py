"""Hybrid RRF retrieval engine: structure-aware chunking + BM25 + SVD dense fusion."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from packages.contracts.schemas import (
    Document,
    EngineId,
    EngineTuningConfig,
    RankedHit,
    RetrievalTrace,
    RuntimeMode,
    ScoreBreakdown,
)
from packages.engines.base import BaseRetrievalEngine, DenseSVDIndex
from packages.engines.text_utils import (
    build_extractive_answer_and_faithfulness,
    chunk_document_structure_aware,
    expand_conceptual_text,
    tokenize_text,
)


@dataclass(slots=True)
class CandidateScore:
    chunk_idx: int
    dense_score: float
    bm25_score: float
    rrf_score: float


class HybridRRFEngine(BaseRetrievalEngine):
    """Structure-aware chunker + BM25Okapi + SVD dense fused with RRF."""

    engine_id = EngineId.HYBRID_RRF
    display_name = "Hybrid RRF (Structure-Aware + BM25)"

    def __init__(self) -> None:
        super().__init__()
        self._dense_index = DenseSVDIndex(n_components=128, max_features=10000)
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus_tokens: list[list[str]] = []

    def _chunk_documents(
        self, documents: list[Document], config: EngineTuningConfig
    ) -> list:
        chunks = []
        for doc in documents:
            chunks.extend(
                chunk_document_structure_aware(
                    doc=doc,
                    engine_id=self.engine_id,
                    max_chunk_chars=700,
                    include_contextual_header=False,
                )
            )
        return chunks

    def _index_texts(self, config: EngineTuningConfig) -> list[str]:
        return [c.text for c in self.chunks]

    def build_index(self, documents: list[Document], config: EngineTuningConfig) -> None:
        self._register_corpus(documents, config)
        self.chunks = self._chunk_documents(documents, config)
        texts = self._index_texts(config)

        self._bm25_corpus_tokens = [
            tokenize_text(t, include_subtokens=True) for t in texts
        ]
        if self._bm25_corpus_tokens:
            self._bm25 = BM25Okapi(self._bm25_corpus_tokens)
        else:
            self._bm25 = None

        self._dense_index = DenseSVDIndex(n_components=128, max_features=10000)
        self._dense_index.fit_transform(
            texts,
            tokenizer=lambda s: tokenize_text(s, include_subtokens=True),
        )

    def _rank_rrf_candidates(
        self,
        query: str,
        pool_n: int = 25,
        candidate_limit: int = 25,
    ) -> list[CandidateScore]:
        if not self.chunks or self.config is None or self._bm25 is None:
            return []

        expanded_q = expand_conceptual_text(query)
        dense_scores = self._dense_index.score_query(expanded_q)
        q_tokens = tokenize_text(query, include_subtokens=True)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)

        n_chunks = len(self.chunks)
        n_pool = min(n_chunks, max(pool_n, candidate_limit))
        dense_order = np.argsort(-dense_scores, kind="mergesort")[:n_pool]
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")[:n_pool]

        rrf_k = self.config.rrf_k
        w_dense = self.config.dense_weight
        w_bm25 = self.config.bm25_weight

        dense_ranks: dict[int, int] = {}
        for r, idx in enumerate(dense_order, start=1):
            if float(dense_scores[int(idx)]) > 0.01:
                dense_ranks[int(idx)] = r

        bm25_ranks: dict[int, int] = {}
        for r, idx in enumerate(bm25_order, start=1):
            if float(bm25_scores[int(idx)]) > 0.0:
                bm25_ranks[int(idx)] = r

        union_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        if not union_ids:
            union_ids = {int(i) for i in dense_order[:candidate_limit]}

        scored: list[CandidateScore] = []
        for idx in union_ids:
            r_d = dense_ranks.get(idx)
            r_b = bm25_ranks.get(idx)
            rrf_val = 0.0
            if r_d is not None:
                rrf_val += w_dense / (rrf_k + r_d)
            if r_b is not None:
                rrf_val += w_bm25 / (rrf_k + r_b)
            scored.append(
                CandidateScore(
                    chunk_idx=idx,
                    dense_score=float(dense_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                    rrf_score=rrf_val,
                )
            )

        scored.sort(
            key=lambda c: (c.rrf_score, c.bm25_score, c.dense_score),
            reverse=True,
        )
        return scored[:candidate_limit]

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RuntimeMode = RuntimeMode.REPLAY,
    ) -> RetrievalTrace:
        t0 = time.perf_counter()
        if not self.chunks:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RetrievalTrace(
                trace_id=self._make_trace_id(),
                query_text=query,
                engine_id=self.engine_id,
                hits=[],
                abstained=False,
                top_confidence=0.0,
                answer_summary="No documents indexed.",
                faithfulness_score=0.0,
                supported_claims=0,
                total_claims=1,
                latency_ms=round(elapsed, 3),
                mode=mode,
            )

        candidates = self._rank_rrf_candidates(
            query=query,
            pool_n=max(25, top_k * 5),
            candidate_limit=max(top_k, 20),
        )
        self.last_stage1_chunk_ids = [self.chunks[c.chunk_idx].chunk_id for c in candidates]
        self.last_stage1_passage_ids = list(
            dict.fromkeys(
                pid for c in candidates for pid in self.chunks[c.chunk_idx].source_passage_ids
            )
        )

        selected = candidates[:top_k]
        max_possible_rrf = (
            (self.config.dense_weight + self.config.bm25_weight) / (self.config.rrf_k + 1)
            if self.config
            else 1.0
        )

        hits: list[RankedHit] = []
        for rank_idx, cand in enumerate(selected, start=1):
            breakdown = ScoreBreakdown(
                dense_score=round(cand.dense_score, 6),
                bm25_score=round(cand.bm25_score, 6),
                rrf_score=round(cand.rrf_score, 6),
                final_score=round(cand.rrf_score, 6),
            )
            hits.append(
                self._build_ranked_hit(
                    rank=rank_idx,
                    chunk=self.chunks[cand.chunk_idx],
                    scores=breakdown,
                    query=query,
                )
            )

        top_conf = (
            min(1.0, selected[0].rrf_score / max(1e-6, max_possible_rrf))
            if selected
            else 0.0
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
            engine_id=self.engine_id,
            hits=hits,
            abstained=False,
            top_confidence=round(top_conf, 4),
            answer_summary=summary,
            faithfulness_score=faithfulness,
            supported_claims=sup_claims,
            total_claims=tot_claims,
            latency_ms=round(elapsed, 3),
            mode=mode,
        )
