"""Naive Dense retrieval engine: fixed-window chunking + TF-IDF SVD cosine."""

from __future__ import annotations

import time

import numpy as np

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
    chunk_document_fixed_window,
    tokenize_text,
)


class NaiveDenseEngine(BaseRetrievalEngine):
    """Baseline RAG: fixed sliding-window chunker + TruncatedSVD cosine similarity."""

    engine_id = EngineId.NAIVE_DENSE
    display_name = "Naive Dense (Fixed-Window + SVD)"

    def __init__(self) -> None:
        super().__init__()
        self._dense_index = DenseSVDIndex(n_components=128, max_features=8000)

    def build_index(self, documents: list[Document], config: EngineTuningConfig) -> None:
        self._register_corpus(documents, config)
        chunks = []
        for doc in documents:
            chunks.extend(
                chunk_document_fixed_window(
                    doc=doc,
                    engine_id=self.engine_id,
                    chunk_chars=config.naive_chunk_chars,
                    overlap_chars=config.naive_overlap_chars,
                )
            )
        self.chunks = chunks
        self._dense_index = DenseSVDIndex(n_components=128, max_features=8000)
        self._dense_index.fit_transform(
            [c.text for c in chunks],
            tokenizer=lambda s: tokenize_text(s, include_subtokens=False),
        )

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

        sims = self._dense_index.score_query(query)
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-sims, kind="mergesort")[:k]

        self.last_stage1_chunk_ids = [self.chunks[int(i)].chunk_id for i in top_indices]
        self.last_stage1_passage_ids = [
            pid for i in top_indices for pid in self.chunks[int(i)].source_passage_ids
        ]

        hits: list[RankedHit] = []
        for rank_idx, chunk_idx in enumerate(top_indices, start=1):
            idx = int(chunk_idx)
            score_val = float(sims[idx])
            breakdown = ScoreBreakdown(
                dense_score=round(score_val, 6),
                final_score=round(score_val, 6),
            )
            hits.append(
                self._build_ranked_hit(
                    rank=rank_idx,
                    chunk=self.chunks[idx],
                    scores=breakdown,
                    query=query,
                )
            )

        top_conf = float(max(0.0, min(1.0, sims[int(top_indices[0])]))) if hits else 0.0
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
