"""Score runs with pytrec_eval, the standard TREC evaluator (same one BEIR uses).

We do not hand-roll nDCG or recall here: using the reference implementation is what
makes the numbers comparable to published results.
"""

from __future__ import annotations

import pytrec_eval

from packages.realbench.datasets import RetrievalDataset
from packages.realbench.retrievers import Run

MEASURES = {"ndcg_cut.10", "recall.10", "recall.100", "recip_rank"}


def score_run(ds: RetrievalDataset, run: Run) -> dict[str, float]:
    """Mean metrics over all test queries. Queries missing from the run count as 0."""
    evaluator = pytrec_eval.RelevanceEvaluator(ds.qrels, MEASURES)
    full_run = {qid: run.get(qid, {}) for qid in ds.qrels}
    per_query = evaluator.evaluate(full_run)
    n = len(ds.qrels)

    def mean(key: str) -> float:
        return sum(per_query.get(q, {}).get(key, 0.0) for q in ds.qrels) / n

    out = {
        "ndcg@10": mean("ndcg_cut_10"),
        "recall@10": mean("recall_10"),
        "recall@100": mean("recall_100"),
        "mrr": mean("recip_rank"),
    }
    if ds.name == "hotpotqa":
        out["both_gold_in_top10"] = both_gold_at_k(ds, run, 10)
        out["both_gold_in_top2"] = both_gold_at_k(ds, run, 2)
    return out


def per_query_ndcg(ds: RetrievalDataset, run: Run) -> dict[str, float]:
    evaluator = pytrec_eval.RelevanceEvaluator(ds.qrels, {"ndcg_cut.10"})
    res = evaluator.evaluate({qid: run.get(qid, {}) for qid in ds.qrels})
    return {q: res.get(q, {}).get("ndcg_cut_10", 0.0) for q in ds.qrels}


def both_gold_at_k(ds: RetrievalDataset, run: Run, k: int) -> float:
    """Multi-hop success rate: share of questions with BOTH gold paragraphs in the top k.

    Plain recall gives half credit for finding one of two paragraphs. A multi-hop
    question is unanswerable with only one, so this is the stricter, more honest number.
    """
    hits = 0
    for qid, gold in ds.qrels.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda kv: -kv[1])[:k]
        top = {d for d, _ in ranked}
        hits += all(g in top for g in gold)
    return hits / len(ds.qrels)
