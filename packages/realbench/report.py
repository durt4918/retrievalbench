"""Render the public-data results as Markdown tables (pasted into the README).

    uv run python -m packages.realbench.report

Reads only evals/artifacts/real/*.json, so every number in the README traces back to an
artifact file. Needs no ML dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path

ART = Path(__file__).resolve().parents[2] / "evals" / "artifacts" / "real"
ORDER = ["scifact", "nfcorpus", "fiqa", "hotpotqa"]
LABEL = {
    "bm25": "BM25 (bm25s)",
    "dense_bge_small": "Dense (bge-small-en-v1.5)",
    "hybrid_rrf_bm25_dense": "Hybrid RRF (BM25 + dense)",
    "hybrid_then_crossencoder": "Hybrid → MiniLM cross-encoder",
    "repo:naive_dense": "repo `naive_dense`",
    "repo:hybrid_rrf": "repo `hybrid_rrf`",
    "repo:contextual_retrieval": "repo `contextual_retrieval`",
    "repo:rerank_corrective": "repo `rerank_corrective`",
    "repo:graph_hybrid": "repo `graph_hybrid`",
}


def _load() -> dict[str, dict]:
    paths = {n: ART / f"{n}.json" for n in ORDER}
    return {n: json.loads(p.read_text()) for n, p in paths.items() if p.exists()}


def ndcg_table(results: dict[str, dict]) -> str:
    names = list(results)
    head = "| System | " + " | ".join(f"{n} nDCG@10" for n in names) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in names) + " |"
    systems = [s["system"] for s in next(iter(results.values()))["systems"]]
    lines = [head, sep]
    for sysname in systems:
        cells = []
        for n in names:
            entry = next((s for s in results[n]["systems"] if s["system"] == sysname), None)
            if entry is None:
                cells.append("–")
                continue
            best = max(s["metrics"]["ndcg@10"] for s in results[n]["systems"])
            v = entry["metrics"]["ndcg@10"]
            txt = f"{v:.3f}"
            cells.append(f"**{txt}**" if v == best else txt)
        lines.append(f"| {LABEL.get(sysname, sysname)} | " + " | ".join(cells) + " |")
    ref = []
    for key, label in (("bm25_beir_paper", "Published BM25 (BEIR paper)"),
                       ("bge_small_model_card", "Published bge-small (model card)")):
        vals = [results[n]["published_reference_ndcg10"].get(key) for n in names]
        ref.append(f"| *{label}* | " + " | ".join(f"*{v:.3f}*" if v else "–" for v in vals) + " |")
    return "\n".join(lines + ref)


def detail_table(res: dict, extra: list[str] | None = None) -> str:
    cols = ["ndcg@10", "recall@10", "recall@100", "mrr"] + (extra or [])
    head = "| System | " + " | ".join(cols) + " | ms/query | abstained |"
    sep = "| :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |"
    lines = [head, sep]
    for s in res["systems"]:
        m = s["metrics"]
        cells = [f"{m[c]:.3f}" for c in cols]
        ab = s.get("abstained_queries")
        lines.append(
            f"| {LABEL.get(s['system'], s['system'])} | " + " | ".join(cells)
            + f" | {s['mean_query_ms']:.1f} | {ab if ab is not None else '–'} |"
        )
    return "\n".join(lines)


def qa_table() -> str:
    path = ART / "hotpotqa_qa.json"
    if not path.exists():
        return "_(QA results not generated yet)_"
    qa = json.loads(path.read_text())
    lines = [
        f"Reader: `{qa['reader_model']}` ({qa['reader_served_by']}), {qa['questions']} questions, "
        f"top {qa['top_k_passages']} passages, temperature 0.",
        "",
        "| Retrieval feeding the reader | Exact match | F1 | Answered \"unknown\" |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, r in qa["systems"].items():
        label = "Gold paragraphs (ceiling)" if name == "oracle_gold" else LABEL.get(name, name)
        em, f1, unk = r["exact_match"], r["f1"], r["answered_unknown"]
        lines.append(f"| {label} | {em:.3f} | {f1:.3f} | {unk} |")
    return "\n".join(lines)


def main() -> None:
    results = _load()
    print("### nDCG@10 across datasets\n")
    print(ndcg_table(results))
    for n, res in results.items():
        extra = ["both_gold_in_top2", "both_gold_in_top10"] if n == "hotpotqa" else None
        print(f"\n### {n} ({res['num_docs']:,} docs, {res['num_queries']} queries)\n")
        print(detail_table(res, extra))
    print("\n### HotpotQA end-to-end answers\n")
    print(qa_table())


if __name__ == "__main__":
    main()
