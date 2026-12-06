# DESIGN.md

How RetrievalBench fits together, module by module. The **Your notes** prompts are
deliberately left blank. Fill them in yourself, in your own words, once you can answer
them without looking anything up. If you can't answer one yet, that's the part to study.

---

## Two benchmarks, two purposes

| | Synthetic stress test (`packages/corpus`, `packages/evals`) | Public-data benchmark (`packages/realbench`) |
|---|---|---|
| Data | 120 generated docs, 300 generated queries (`seed=20261205`) | BEIR SciFact, NFCorpus, FiQA-2018; pooled HotpotQA sample |
| Relevance labels | Written by the same generator that wrote the docs | Human judgments shipped with the datasets |
| What it can show | Whether an engine handles a failure mode the generator was built to produce | Whether a technique helps on data nobody here wrote |
| What it can't show | Real-world quality: queries and docs share templates, and the engine config was tuned on these same queries (`v0 → v4`) | Domain-specific behaviour (versions, error codes) that public datasets don't contain |
| Runs in | Container, CI, live demo | Locally, opt-in (`uv sync --group realbench`) |

Your notes: *Why would an engine score 0.86 Recall@5 on the synthetic set and much lower on SciFact?
Name the specific mechanism, not just "overfitting".*

>

---

## `packages/realbench/` (public data)

### `datasets.py`
Downloads BEIR zips and the HotpotQA distractor dev parquet into `data/` (git-ignored) and
loads them into one shape: `corpus`, `queries`, `qrels` (`query_id -> {doc_id: grade}`).
Only queries that have relevance judgments in the test split are kept, the same rule BEIR uses.

HotpotQA is pooled: 1,000 questions sampled with a fixed seed, and all of their paragraphs
(2 gold + 8 distractors each) merged into one ~9.7k-paragraph corpus keyed by Wikipedia title.
That turns "pick 2 of 10" into "find 2 in ~9,700", which is closer to real RAG.

Your notes: *Why pool instead of using each question's own 10 paragraphs? What does pooling
make harder, and what does it still make easier than the full 5M-doc HotpotQA corpus?*

>

### `retrievers.py`
Four reference systems, all with settings fixed before looking at results:

1. **BM25** (`bm25s`, Snowball stemmer, English stopwords, k1=1.5, b=0.75).
2. **Dense** (`BAAI/bge-small-en-v1.5`, cosine similarity, the model's documented query
   prefix). Corpus embeddings are cached in `data/embeddings/`.
3. **Hybrid**: Reciprocal Rank Fusion of 1 + 2: `score(d) = Σ 1/(60 + rank)`. It uses
   ranks only, so you never have to calibrate BM25 scores against cosine scores.
4. **Hybrid + cross-encoder**: `ms-marco-MiniLM-L-6-v2` re-scores the hybrid top 100.

Your notes: *RRF throws away the actual scores and keeps only ranks. When is that a feature
and when does it lose information?*

>

Your notes: *The cross-encoder is a much stronger model than BM25 per pair, yet it lowers
nDCG@10 on SciFact. Look at a few queries where it hurt (`per_query_ndcg10` in the artifact)
and explain why. Hint: what was it trained on?*

>

### `repo_engines.py`
Wraps each public doc (title + text, the same string the baselines index) as a
single-passage `Document` with neutral metadata (`version="v1"`,
`status=active`, `service="public"`), builds the repo's own engines with the default v4
config, and maps chunk hits back to doc IDs (best rank wins). Sanity check: querying with the
first 200 characters of a doc retrieves that doc in the top 5 for 50/50 sampled SciFact docs,
so the adapter isn't what's losing points.

Your notes: *`rerank_corrective` abstains on some real queries. Is abstaining on a SciFact
claim ever correct? What does that tell you about where its threshold came from?*

>

### `scoring.py`
Uses `pytrec_eval` (the evaluator BEIR uses) for nDCG@10, Recall@10/100 and MRR. The one
custom metric is HotpotQA **both-gold@k**: the share of questions with both gold paragraphs
in the top k. Plain recall gives half credit for one paragraph, but a two-hop question can't be
answered from half the evidence.

Harness check: dense nDCG@10 = **0.7127 / 0.3430 / 0.4035** (SciFact / NFCorpus / FiQA)
vs **0.7128 / 0.3431 / 0.4034** on the bge-small model card.
BM25 differs from the BEIR paper (0.686 vs 0.665) because BEIR used Elasticsearch's
analyzer and multi-field scoring, and we use bm25s with a Snowball stemmer.

### `run.py`
CLI that runs everything for a dataset and writes `evals/artifacts/real/<dataset>.json`
with metrics, timings, library versions, the dataset checksum, the git SHA and per-query nDCG.

---

## `packages/engines/` (the 5 original engines)

| Engine | Idea | Where it lives |
|---|---|---|
| `naive_dense` | Fixed 360-char windows, TF-IDF → 128-d SVD (LSA), cosine | `naive_dense.py`, `base.py: DenseSVDIndex` |
| `hybrid_rrf` | Structure-aware chunks, BM25Okapi + SVD fused with RRF | `hybrid_rrf.py` |
| `contextual_retrieval` | Same, plus a metadata header prepended to each chunk before indexing | `contextual_retrieval.py` |
| `rerank_corrective` | Hand-weighted feature reranker (symbol match, version freshness, heading overlap, proximity) + abstention gate | `rerank_corrective.py` |
| `graph_hybrid` | Regex-extracted entity graph (services, error codes, configs), 2-hop BFS boost | `graph_hybrid.py` |

Your notes: *`naive_dense` finds a doc from its own text 50/50 times but scores ~0.09
nDCG@10 on SciFact. What does 128-d LSA fail to capture that bge-small does?*

>

Your notes: *`graph_hybrid` builds its graph from each document's `service` field and symbols
like `ERR_*`. What would you need to change for it to help on HotpotQA's Wikipedia paragraphs?*

>

---

## The "faithfulness" metric in the synthetic benchmark

`packages/evals/metrics.py` computes `faithfulness` as **the share of a query's required fact
strings that appear verbatim in the retrieved text**. No answer is generated and no claim is
checked against a source, so it's really *fact coverage of the retrieved context*. The README
labels it that way now.

Your notes: *How would you measure real faithfulness of a generated answer? What are the
failure modes of using an LLM as the judge?*

>
