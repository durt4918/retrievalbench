"""Unified abstract base class and shared index helpers for RetrievalBench engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from uuid import uuid4

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from packages.contracts.schemas import (
    Chunk,
    Document,
    EngineId,
    EngineTuningConfig,
    RankedHit,
    RetrievalTrace,
    RuntimeMode,
    ScoreBreakdown,
)
from packages.engines.text_utils import (
    extract_citations_for_hit,
    l2_normalize_rows,
    stem_token,
    tokenize_text,
)


class DenseSVDIndex:
    """Lean float32 TF-IDF + TruncatedSVD cosine index."""

    def __init__(self, n_components: int = 128, max_features: int = 8000) -> None:
        self.n_components = n_components
        self.max_features = max_features
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.matrix: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def fit_transform(
        self,
        texts: list[str],
        tokenizer: Callable[[str], list[str]] | None = None,
    ) -> None:
        if not texts:
            self.matrix = np.zeros((0, 1), dtype=np.float32)
            return

        tok_fn = tokenizer or (lambda s: tokenize_text(s, include_subtokens=True))
        self.vectorizer = TfidfVectorizer(
            tokenizer=tok_fn,
            lowercase=False,
            token_pattern=None,
            sublinear_tf=True,
            ngram_range=(1, 2),
            max_features=self.max_features,
            dtype=np.float32,
        )
        tfidf = self.vectorizer.fit_transform(texts)
        n_samples, n_features = tfidf.shape
        max_k = min(self.n_components, n_samples - 1, n_features - 1)
        if max_k >= 2:
            self.svd = TruncatedSVD(n_components=max_k, random_state=42)
            projected = self.svd.fit_transform(tfidf)
            self.matrix = l2_normalize_rows(projected)
        else:
            self.svd = None
            self.matrix = l2_normalize_rows(tfidf.toarray())

    def score_query(self, query_text: str) -> np.ndarray:
        if self.vectorizer is None or len(self.matrix) == 0:
            return np.zeros(0, dtype=np.float32)
        q_tfidf = self.vectorizer.transform([query_text])
        q_proj = (
            self.svd.transform(q_tfidf)[0] if self.svd is not None else q_tfidf.toarray()[0]
        )
        q_vec = l2_normalize_rows(q_proj)
        sims = self.matrix @ q_vec
        return np.clip(sims, 0.0, 1.0).astype(np.float32)


class BaseRetrievalEngine(ABC):
    """Unified async interface implemented by all 5 offline retrieval engines."""

    engine_id: EngineId
    display_name: str

    def __init__(self) -> None:
        self.documents_by_id: dict[str, Document] = {}
        self.chunks: list[Chunk] = []
        self.config: EngineTuningConfig | None = None
        self.corpus_vocab: set[str] = set()
        self.corpus_stems: set[str] = set()
        self.last_stage1_chunk_ids: list[str] = []
        self.last_stage1_passage_ids: list[str] = []

    @abstractmethod
    def build_index(self, documents: list[Document], config: EngineTuningConfig) -> None:
        """Build offline engine index synchronously."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RuntimeMode = RuntimeMode.REPLAY,
    ) -> RetrievalTrace:
        """Execute retrieval asynchronously and return a complete RetrievalTrace."""

    def _register_corpus(self, documents: list[Document], config: EngineTuningConfig) -> None:
        self.documents_by_id = {doc.doc_id: doc for doc in documents}
        self.config = config
        vocab: set[str] = set()
        for doc in documents:
            vocab.update(tokenize_text(doc.title, include_subtokens=True))
            vocab.update(tokenize_text(doc.service, include_subtokens=True))
            vocab.update(tokenize_text(doc.version, include_subtokens=True))
            vocab.update(tokenize_text(doc.content, include_subtokens=True))
        self.corpus_vocab = vocab
        self.corpus_stems = {stem_token(t) for t in vocab}
        self.last_stage1_chunk_ids = []
        self.last_stage1_passage_ids = []

    def _make_trace_id(self) -> str:
        return f"{self.engine_id.value}-{uuid4().hex[:10]}"

    def _build_ranked_hit(
        self,
        rank: int,
        chunk: Chunk,
        scores: ScoreBreakdown,
        query: str,
        graph_entities: list[str] | None = None,
    ) -> RankedHit:
        doc = self.documents_by_id[chunk.doc_id]
        citations = extract_citations_for_hit(
            query=query,
            hit_text=chunk.text,
            graph_entities=graph_entities,
        )
        return RankedHit(
            rank=rank,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            doc_title=doc.title,
            version=chunk.version,
            status=chunk.status,
            service=chunk.service,
            section_title=chunk.section_title,
            text=chunk.text,
            source_passage_ids=list(chunk.source_passage_ids),
            scores=scores,
            citations=citations,
        )
