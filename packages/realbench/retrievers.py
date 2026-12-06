"""Standard retrieval baselines used on public data.

Every retriever takes a dataset and returns a "run": for each query, a dict of
doc_id -> score for its top-k docs. That is the format pytrec_eval scores.

Settings are fixed up front and never tuned on the test queries:
* BM25: bm25s defaults (k1=1.5, b=0.75), English stopwords, Snowball stemmer.
* Dense: BAAI/bge-small-en-v1.5 with its documented query instruction.
* Hybrid: Reciprocal Rank Fusion of BM25 + dense, k=60 (the value from the RRF paper).
* Rerank: cross-encoder/ms-marco-MiniLM-L-6-v2 over the hybrid top 100.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from packages.realbench.datasets import DATA_DIR, RetrievalDataset

Run = dict[str, dict[str, float]]

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
RERANK_DEPTH = 100


@dataclass
class TimedRun:
    run: Run
    index_seconds: float
    query_seconds: float  # total wall time for all queries


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def bm25(ds: RetrievalDataset, top_k: int = 1000) -> TimedRun:
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    doc_ids = list(ds.corpus)
    t0 = time.perf_counter()
    corpus_tokens = bm25s.tokenize(
        [ds.doc_text(d) for d in doc_ids], stopwords="en", stemmer=stemmer, show_progress=False
    )
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)
    t1 = time.perf_counter()

    qids = list(ds.queries)
    query_tokens = bm25s.tokenize(
        [ds.queries[q] for q in qids], stopwords="en", stemmer=stemmer, show_progress=False
    )
    k = min(top_k, len(doc_ids))
    results, scores = retriever.retrieve(query_tokens, k=k, show_progress=False)
    t2 = time.perf_counter()

    run: Run = {}
    for i, qid in enumerate(qids):
        run[qid] = {doc_ids[int(j)]: float(s) for j, s in zip(results[i], scores[i], strict=True)}
    return TimedRun(run, t1 - t0, t2 - t1)


def _embed_corpus(ds: RetrievalDataset, model) -> np.ndarray:
    """Embed the corpus once and cache it on disk, keyed by dataset + model."""
    cache = DATA_DIR / "embeddings" / f"{ds.name}__{DENSE_MODEL.replace('/', '_')}.npy"
    if cache.exists():
        return np.load(cache)
    texts = [ds.doc_text(d) for d in ds.corpus]
    emb = model.encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    return emb


def dense(ds: RetrievalDataset, top_k: int = 1000) -> TimedRun:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(DENSE_MODEL, device=_device())
    t0 = time.perf_counter()
    doc_emb = _embed_corpus(ds, model)
    t1 = time.perf_counter()

    doc_ids = list(ds.corpus)
    qids = list(ds.queries)
    q_emb = model.encode(
        [DENSE_QUERY_PREFIX + ds.queries[q] for q in qids],
        batch_size=64,
        normalize_embeddings=True,
    ).astype(np.float32)
    sims = q_emb @ doc_emb.T  # cosine similarity, since both sides are normalized
    k = min(top_k, len(doc_ids))
    top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    t2 = time.perf_counter()

    run: Run = {}
    for i, qid in enumerate(qids):
        run[qid] = {doc_ids[j]: float(sims[i, j]) for j in top[i]}
    return TimedRun(run, t1 - t0, t2 - t1)


def rrf(runs: list[Run], k: int = RRF_K, top_k: int = 1000) -> Run:
    """Reciprocal Rank Fusion: score(d) = sum over runs of 1 / (k + rank of d)."""
    fused: Run = {}
    for qid in runs[0]:
        scores: dict[str, float] = {}
        for run in runs:
            ranked = sorted(run.get(qid, {}).items(), key=lambda kv: -kv[1])
            for rank, (doc_id, _) in enumerate(ranked, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        best = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        fused[qid] = dict(best)
    return fused


def rerank(ds: RetrievalDataset, first_stage: Run, depth: int = RERANK_DEPTH) -> TimedRun:
    """Re-score the top `depth` candidates of a first-stage run with a cross-encoder.

    Docs below `depth` keep their first-stage order underneath the reranked block, so
    recall@1000 is unchanged and only the top of the list moves.
    """
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(RERANK_MODEL, device=_device(), max_length=512)
    t0 = time.perf_counter()
    run: Run = {}
    for qid, cands in first_stage.items():
        ranked = [d for d, _ in sorted(cands.items(), key=lambda kv: -kv[1])]
        head, tail = ranked[:depth], ranked[depth:]
        pairs = [(ds.queries[qid], ds.doc_text(d)) for d in head]
        scores = model.predict(pairs, batch_size=64, show_progress_bar=False)
        # Shift reranked scores above every tail score so the head stays on top.
        offset = float(len(tail)) + 1.0
        out = {d: float(s) + 1000.0 + offset for d, s in zip(head, scores, strict=True)}
        for i, d in enumerate(tail):
            out[d] = float(len(tail) - i)
        run[qid] = out
    return TimedRun(run, 0.0, time.perf_counter() - t0)


def save_run(run: Run, path: Path) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run))
