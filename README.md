# RetrievalBench

**A RAG retrieval benchmark on public data, plus a synthetic failure-mode lab.**

RetrievalBench started as five hand-built retrieval engines evaluated on a corpus this repo generates itself. On that synthetic set they looked excellent (85.8% Recall@5, 97% multi-hop recall). Run on public benchmarks with human relevance labels, next to standard baselines, the same engines tell a different story. **They lost to plain BM25 on every public dataset they were run on.** The multi-hop "graph" engine found both gold paragraphs for only 23% of real HotpotQA questions, against 82% for an off-the-shelf embedding model.

This repo now reports both, so the gap is visible:

1. **[Results on public data](#results-on-public-data)**: BEIR SciFact, NFCorpus, FiQA-2018 and a pooled HotpotQA set, scored with `pytrec_eval`. The harness reproduces published scores: bge-small nDCG@10 is **0.7127 / 0.3430 / 0.4035** on SciFact / NFCorpus / FiQA vs **0.7128 / 0.3431 / 0.4034** on its model card, so the numbers can be compared with the literature.
2. **[Synthetic stress test](#synthetic-stress-test-v4-5--300--1500-evaluations)**: the original 120-doc generated corpus. It's useful for probing specific failure modes, but it's tuned on itself, so it says little about real quality.

The dashboard (`$0` Replay Mode, single `<512 MB` container) shows both, public data first.

---

## Results on public data

**Setup.** Settings were fixed before any results were seen, with no tuning on test queries.
- BM25: `bm25s`, Snowball stemmer, k1=1.5, b=0.75.
- Dense: `BAAI/bge-small-en-v1.5` with its query prefix.
- Hybrid: RRF of BM25 + dense, k=60.
- Rerank: `cross-encoder/ms-marco-MiniLM-L-6-v2` over the hybrid top 100.
- Repo engines: the default `v4` config, run through an adapter (`packages/realbench/repo_engines.py`) that gives every public doc neutral metadata.

Code is in [`packages/realbench/`](packages/realbench/), artifacts in [`evals/artifacts/real/`](evals/artifacts/real/), and module-by-module notes in [`DESIGN.md`](DESIGN.md).

**Findings:**
- **The repo's engines don't generalize.** The best one (`rerank_corrective`) trails the best baseline by 8.4–31.1 nDCG@10 points depending on the dataset. Its hand-weighted features key on version strings, error codes and service names, which public data doesn't have.
- **`naive_dense` (128-d TF-IDF/SVD) nearly fails on real queries** (nDCG@10 0.085–0.113), even though it finds a doc from that doc's own text 50/50 times. LSA at 128 dimensions can't bridge vocabulary between a question and its answer.
- **`graph_hybrid` doesn't help multi-hop on real text.** Its graph is built from each document's `service` metadata and symbols like `ERR_*` error codes. Wikipedia paragraphs have neither, so the graph has almost nothing to connect.
- **A stronger reranker isn't always better.** The MS MARCO cross-encoder *lowers* SciFact nDCG@10 (0.724 → 0.686): it was trained on web search queries, not scientific claims. On HotpotQA it helps slightly.
- **Hybrid RRF is a strong default, with one exception.** It's best or within 0.014 of best on SciFact, NFCorpus and HotpotQA. On FiQA it trails plain dense retrieval by 0.04, because BM25 is weak on finance forum text (0.251) and fusing it drags the dense ranking down.
- `rerank_corrective` abstains on real, answerable queries (27 on SciFact, 37 on NFCorpus, 47 on HotpotQA). Its abstention threshold was calibrated on the synthetic set.

Timings are wall-clock on an Apple M1 Pro (MPS), batched, with other jobs running, so treat them as rough.

**Reproduce:**
```bash
uv sync --group realbench          # adds torch / sentence-transformers (never shipped in the container)
uv run --group realbench python -m packages.realbench.run scifact nfcorpus hotpotqa fiqa
uv run python -m packages.realbench.report --write-readme
```

<!-- realbench:start -->
### nDCG@10 across datasets

| System | scifact nDCG@10 | nfcorpus nDCG@10 | fiqa nDCG@10 | hotpotqa nDCG@10 |
| :--- | ---: | ---: | ---: | ---: |
| BM25 (bm25s) | 0.686 | 0.321 | 0.251 | 0.762 |
| Dense (bge-small-en-v1.5) | 0.713 | 0.343 | **0.404** | 0.859 |
| Hybrid RRF (BM25 + dense) | **0.724** | **0.354** | 0.363 | 0.848 |
| Hybrid → MiniLM cross-encoder | 0.686 | 0.353 | 0.370 | **0.862** |
| repo `naive_dense` | 0.087 | 0.085 | – | 0.113 |
| repo `hybrid_rrf` | 0.463 | 0.262 | – | 0.412 |
| repo `contextual_retrieval` | 0.450 | 0.264 | – | 0.436 |
| repo `rerank_corrective` | 0.529 | 0.270 | – | 0.550 |
| repo `graph_hybrid` | 0.430 | 0.229 | – | 0.400 |
| *Published BM25 (BEIR paper)* | *0.665* | *0.325* | *0.236* | – |
| *Published bge-small (model card)* | *0.713* | *0.343* | *0.403* | – |

### scifact (5,183 docs, 300 queries)

| System | ndcg@10 | recall@10 | recall@100 | mrr | ms/query | abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (bm25s) | 0.686 | 0.819 | 0.913 | 0.653 | 0.2 | – |
| Dense (bge-small-en-v1.5) | 0.713 | 0.836 | 0.942 | 0.687 | 1.5 | – |
| Hybrid RRF (BM25 + dense) | 0.724 | 0.855 | 0.968 | 0.692 | 2.4 | – |
| Hybrid → MiniLM cross-encoder | 0.686 | 0.802 | 0.968 | 0.666 | 497.8 | – |
| repo `naive_dense` | 0.087 | 0.144 | 0.401 | 0.080 | 34.4 | 0 |
| repo `hybrid_rrf` | 0.463 | 0.631 | 0.896 | 0.429 | 62.8 | 0 |
| repo `contextual_retrieval` | 0.450 | 0.630 | 0.911 | 0.413 | 63.2 | 0 |
| repo `rerank_corrective` | 0.529 | 0.700 | 0.748 | 0.485 | 58.0 | 27 |
| repo `graph_hybrid` | 0.430 | 0.609 | 0.911 | 0.396 | 158.4 | 0 |

### nfcorpus (3,633 docs, 323 queries)

| System | ndcg@10 | recall@10 | recall@100 | mrr | ms/query | abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (bm25s) | 0.321 | 0.147 | 0.258 | 0.529 | 0.1 | – |
| Dense (bge-small-en-v1.5) | 0.343 | 0.162 | 0.311 | 0.534 | 0.9 | – |
| Hybrid RRF (BM25 + dense) | 0.354 | 0.167 | 0.306 | 0.567 | 1.6 | – |
| Hybrid → MiniLM cross-encoder | 0.353 | 0.167 | 0.306 | 0.581 | 480.0 | – |
| repo `naive_dense` | 0.085 | 0.026 | 0.091 | 0.156 | 16.9 | 0 |
| repo `hybrid_rrf` | 0.262 | 0.124 | 0.256 | 0.446 | 25.6 | 0 |
| repo `contextual_retrieval` | 0.264 | 0.128 | 0.264 | 0.445 | 25.7 | 0 |
| repo `rerank_corrective` | 0.270 | 0.135 | 0.177 | 0.448 | 25.4 | 37 |
| repo `graph_hybrid` | 0.229 | 0.119 | 0.264 | 0.416 | 92.2 | 0 |

### fiqa (57,638 docs, 648 queries)

| System | ndcg@10 | recall@10 | recall@100 | mrr | ms/query | abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (bm25s) | 0.251 | 0.318 | 0.559 | 0.319 | 0.6 | – |
| Dense (bge-small-en-v1.5) | 0.404 | 0.464 | 0.696 | 0.495 | 1.6 | – |
| Hybrid RRF (BM25 + dense) | 0.363 | 0.444 | 0.700 | 0.441 | 2.8 | – |
| Hybrid → MiniLM cross-encoder | 0.370 | 0.450 | 0.700 | 0.448 | 378.1 | – |

### hotpotqa (9,744 docs, 1000 queries)

| System | ndcg@10 | recall@10 | recall@100 | mrr | both_gold_in_top2 | both_gold_in_top10 | ms/query | abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (bm25s) | 0.762 | 0.858 | 0.962 | 0.868 | 0.244 | 0.721 | 0.2 | – |
| Dense (bge-small-en-v1.5) | 0.859 | 0.907 | 0.976 | 0.932 | 0.496 | 0.821 | 0.9 | – |
| Hybrid RRF (BM25 + dense) | 0.848 | 0.925 | 0.983 | 0.921 | 0.389 | 0.854 | 1.7 | – |
| Hybrid → MiniLM cross-encoder | 0.862 | 0.923 | 0.983 | 0.947 | 0.449 | 0.848 | 295.6 | – |
| repo `naive_dense` | 0.113 | 0.157 | 0.389 | 0.149 | 0.003 | 0.023 | 29.8 | 0 |
| repo `hybrid_rrf` | 0.412 | 0.527 | 0.942 | 0.506 | 0.040 | 0.285 | 64.2 | 0 |
| repo `contextual_retrieval` | 0.436 | 0.552 | 0.944 | 0.533 | 0.045 | 0.297 | 68.1 | 0 |
| repo `rerank_corrective` | 0.550 | 0.699 | 0.841 | 0.626 | 0.082 | 0.506 | 61.4 | 47 |
| repo `graph_hybrid` | 0.400 | 0.495 | 0.943 | 0.515 | 0.045 | 0.232 | 272.6 | 0 |
<!-- realbench:end -->

**Not done yet:**
- End-to-end answer quality: generate answers from retrieved passages and score them against HotpotQA's gold answers.
- The repo engines on FiQA's 57k docs, which are too slow and memory-heavy in pure Python to run alongside everything else.
- Fixing the engines themselves, e.g. swapping LSA for real embeddings in the shared dense index.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph C["Deterministic Corpus (seed=20261205)"]
        D["120 Multi-Format Docs<br/>576 Canonical Passages<br/>RFC · K8s · API v1/v2 · Tables · Runbooks"]
        Q["300 Golden Queries<br/>6 Categories × 50 Queries<br/>Ground-Truth Spans & Traps"]
    end

    subgraph E["5 Isolated Offline Retrieval Engines"]
        E1["1. naive_dense<br/>Fixed-Window + TF-IDF SVD"]
        E2["2. hybrid_rrf<br/>Structure Chunk + BM25 + RRF"]
        E3["3. contextual_retrieval<br/>Header-Enriched Hybrid RRF"]
        E4["4. rerank_corrective<br/>Cross-Feature Rerank + CRAG Gate"]
        E5["5. graph_hybrid<br/>NetworkX 2-Hop (1,146N / 4,131E) + RRF"]
    end

    subgraph V["Evaluation, Autopsy & Tuning (5 × 300 = 1,500 Runs)"]
        A["7-Class Failure Autopsy<br/>chunk-boundary · lexical · drift<br/>stale-version · multi-hop · rerank · citation"]
        O["v0 → v4 Optimizer<br/>Calibrated Composite Objective<br/>& Feasibility Constraints"]
        J["evals/artifacts/*.json<br/>leaderboard · autopsy · optimization<br/>corpus_stats · per_query_traces"]
    end

    subgraph S["Single-Container Runtime (<512 MB RAM)"]
        API["Async FastAPI Service<br/>/api/leaderboard · /api/compare<br/>/api/query/run · /api/autopsy<br/>/metrics · /health"]
        GEM["Optional Gemini REST<br/>(RETRIEVALBENCH_MODE=live)<br/>x-goog-api-key header"]
        UI["React 19 Obsidian Control UI<br/>KPI Bar · Arena & Heatmap<br/>Query Lab · Autopsy · v0 → v4 Curve"]
    end

    D --> E1 & E2 & E3 & E4 & E5
    Q --> V
    E1 & E2 & E3 & E4 & E5 --> A --> O --> J
    J --> API
    E1 & E2 & E3 & E4 & E5 --> API
    API -.->|"optional synthesis"| GEM
    API <-->|"HTTP JSON"| UI
```

---

## Synthetic Stress Test (`v4`, 5 × 300 = 1,500 Evaluations)

> **Read this before the numbers below.** This is a self-generated stress test, not a quality benchmark:
> - The 120 documents **and** the 300 queries both come from `packages/corpus` (`seed=20261205`), built from the same templates, and the relevance labels are written by that same generator.
> - The engines were designed around this corpus's patterns (error codes, version strings, service names), and the `v4` config was chosen by the `v0 → v4` optimizer **on these same 300 queries**, with no held-out set.
> - **"Fact coverage"** (called "faithfulness" in the artifact JSON) is the share of a query's required fact strings that appear verbatim in the retrieved text. No answer is generated or checked.
> - On public data the same engines score far lower. See [Results on public data](#results-on-public-data) above.
>
> These tables are useful as unit tests for specific failure modes (table splitting, stale versions, multi-hop links), not as evidence of real-world retrieval quality.


All metrics below are generated directly from `evals/artifacts/leaderboard.json`, `evals/artifacts/corpus_stats.json`, `evals/artifacts/autopsy.json`, and `evals/artifacts/optimization_history.json` (`seed=20261205`, 120 documents, 576 passages, 300 golden queries, 1,146 graph nodes, 4,131 graph edges).

### Headline KPIs

| KPI | Value | Detail |
|---|---:|---|
| **Top Recall@5** | **85.8%** (`0.8580`) | `graph_hybrid` across 250 answerable golden queries |
| **Fact-Coverage Lift vs. Naive** | **+49.67 pp** | `rerank_corrective` (`0.7889`) vs. `naive_dense` (`0.2922`) |
| **Multi-Hop Gain** | **+31.0 pp** | `graph_hybrid` (`97.0%`) vs. `naive_dense` (`66.0%`) |
| **Abstention Precision** | **98.04%** (`0.9804`) | `rerank_corrective` (`100.0%` recall on 50 unanswerable queries, `0.4%` FAR) |
| **p95 Retrieval Latency** | **6.86 ms** (`6.857 ms`) | Top engine `graph_hybrid` (budget `<= 65.0 ms`) |

### 5-Engine Arena Leaderboard (`v4`)

| Engine | Recall@5 | MRR@10 | nDCG@10 | Context Prec. | Fact Coverage | Abstention Prec / Rec | p95 Latency | Est. Cost / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_dense` | 0.4000 | 0.4102 | 0.3900 | 0.1064 | 0.2922 | 0.0000 / 0.0000 | 2.97 ms | $0.0761 |
| `hybrid_rrf` | 0.4200 | 0.4411 | 0.4052 | 0.1040 | 0.3850 | 0.0000 / 0.0000 | 4.09 ms | $0.0771 |
| `contextual_retrieval` | 0.7760 | 0.8239 | 0.7720 | 0.1752 | 0.6189 | 0.0000 / 0.0000 | 4.22 ms | $0.0890 |
| `rerank_corrective` | 0.7800 | **0.8312** | 0.7789 | 0.1760 | **0.7889** | **0.9804 / 1.0000** | 6.93 ms | $0.0933 |
| `graph_hybrid` | **0.8580** | 0.8174 | **0.8208** | **0.2104** | 0.7133 | 0.0000 / 0.0000 | 6.86 ms | $0.1038 |

### Category Specialization Matrix (Recall@5 / Abstention Accuracy)

| Engine | `exact_symbol` | `table_numeric` | `multi_hop` | `version_conflict` | `paraphrase` | `unanswerable` (Abstain) |
|---|---:|---:|---:|---:|---:|---:|
| `naive_dense` | 48.0% | 0.0% | 66.0% | 50.0% | 36.0% | 0.0% |
| `hybrid_rrf` | **100.0%** | 28.0% | 50.0% | 28.0% | 4.0% | 0.0% |
| `contextual_retrieval` | 96.0% | **100.0%** | 50.0% | **100.0%** | **42.0%** | 0.0% |
| `rerank_corrective` | **100.0%** | **100.0%** | 50.0% | **100.0%** | 40.0% | **100.0%** |
| `graph_hybrid` | 96.0% | **100.0%** | **97.0%** | **100.0%** | 36.0% | 0.0% |

---

## Automated 7-Class Failure Autopsy & `v0 → v4` Optimization

### 7-Class Failure Taxonomy (`1,500` Evaluations)

Across 300 queries, **251 queries** failed on at least one baseline engine and were recovered by an advanced architecture (default showcase query: `q-152`), while **15 queries** failed across all 5 engines (3 deep multi-hop displacement cases and 12 low-overlap conceptual paraphrases; see [`FAILURE_LOG.md`](FAILURE_LOG.md)).

| Failure Class | Total | `naive_dense` | `hybrid_rrf` | `contextual_retrieval` | `rerank_corrective` | `graph_hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `chunk-boundary split` | 20 | 20 | 0 | 0 | 0 | 0 |
| `lexical/acronym miss` | 20 | 19 | 1 | 0 | 0 | 0 |
| `semantic drift` | 76 | 48 | 20 | 1 | 6 | 1 |
| `stale-version conflict` | 108 | 31 | 67 | 9 | 1 | 0 |
| `multi-hop gap` | 186 | 34 | 50 | 50 | 49 | 3 |
| `rerank drop` | 126 | 16 | 32 | 21 | 24 | 33 |
| `unsupported citation` | 200 | 50 | 50 | 50 | 0 | 50 |

### `v0 → v4` Optimization Trajectory

| Version | Label | Mean Recall@5 | Mean nDCG@10 | Mean Fact Coverage | Abstention Prec. | p95 Latency | Objective | Feasible |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `v0` | Uncalibrated Baseline | 0.6116 | 0.6011 | 0.5035 | 1.0000 | 7.51 ms | `-27.496` | No (2 violations) |
| `v1` | Chunk & RRF Sweep | 0.6260 | 0.6156 | 0.5115 | 1.0000 | 7.69 ms | `-26.470` | No (2 violations) |
| `v2` | Contextual Header Weighting | 0.6448 | 0.6335 | 0.5290 | 1.0000 | 7.62 ms | `-25.015` | No (2 violations) |
| `v3` | Cross-Feature Rerank & Graph Hops | 0.6452 | 0.6328 | 0.5583 | 0.9804 | 6.88 ms | `+5.176` | **Yes** |
| `v4` | CRAG Abstention & Rewrite Calibration | **0.6468** | **0.6334** | **0.5597** | 0.9804 | 6.93 ms | **`+5.275`** | **Yes** |

---

## Async Throughput & Memory Benchmark

Measured via `uv run python benchmarks/throughput.py` (100 queries × 5 engines, sequential baseline & `asyncio.gather` at `concurrency=8`, `top_k=5`, 5-engine index build in `1.032 s`):

| Engine | Sequential QPS | Seq p50 / p95 | Concurrent QPS (`c=8`) | Conc p50 / p95 |
|---|---:|---:|---:|---:|
| `naive_dense` | 710.5 | 1.28 ms / 2.65 ms | 736.0 | 1.23 ms / 2.44 ms |
| `hybrid_rrf` | 422.0 | 2.23 ms / 3.31 ms | 421.1 | 2.25 ms / 3.20 ms |
| `contextual_retrieval` | 421.0 | 2.27 ms / 3.20 ms | 413.1 | 2.25 ms / 3.34 ms |
| `rerank_corrective` | 218.2 | 4.46 ms / 7.02 ms | 220.7 | 4.43 ms / 6.73 ms |
| `graph_hybrid` | 247.1 | 3.90 ms / 5.82 ms | 232.5 | 3.89 ms / 5.86 ms |

- **Peak Process RSS**: `243.14 MB` (after index: `242.25 MB`, strictly `< 512 MB` budget).

---

## Local Quickstart

### Prerequisites
- Python `3.12` + [`uv`](https://docs.astral.sh/uv/)
- Node.js `22+` + `npm`

### 1. Install & Verify Backend + Artifacts
```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run python benchmarks/throughput.py
```

### 2. Run API + Dashboard in Development
In terminal 1 (FastAPI backend in `$0` Replay Mode on `http://127.0.0.1:8000`):
```bash
uv run uvicorn services.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```
In terminal 2 (React 19 Vite UI on `http://127.0.0.1:5173`):
```bash
npm --prefix apps/web ci
npm --prefix apps/web run dev
```

### 3. Build Production UI & Serve Single Process
```bash
npm --prefix apps/web run typecheck && npm --prefix apps/web run build
uv run uvicorn services.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```
Open `http://127.0.0.1:8000` to view the Control UI served directly by FastAPI.

---

## Docker & Render Free Tier (`$0`) Deployment

### Local Docker / Compose (`RETRIEVALBENCH_MODE=replay`)
```bash
docker build -t retrievalbench:latest .
docker run -d --name retrievalbench -p 8000:8000 retrievalbench:latest
curl http://127.0.0.1:8000/health
```
Or with Docker Compose (enforces `512M` memory limit):
```bash
docker compose up --build
```

### Render Free Tier (`$0/mo`, 512 MB RAM)
1. Create a new **Web Service** on Render connected to this repository with **Runtime: Docker**.
2. Set environment variables:
   - `RETRIEVALBENCH_MODE=replay` (default `$0` offline mode, zero API keys needed)
   - `PORT=8000` (Render binds `$PORT` automatically via the container `CMD`)
3. Set Health Check Path to `/health`.
4. Single-worker `uvicorn --workers 1` keeps runtime memory well below Render's `512 MB` limit.

---

## Optional Live Gemini Mode

To enable real LLM answer synthesis on top of the 5 local retrieval engines:
```bash
export RETRIEVALBENCH_MODE=live
export GEMINI_API_KEY="your-gemini-api-key"
export GEMINI_MODEL="gemini-2.0-flash"   # optional, defaults to gemini-2.0-flash
uv run uvicorn services.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```
- When `RETRIEVALBENCH_MODE=live` and `GEMINI_API_KEY` is missing, `POST /api/query/run` returns HTTP `503` cleanly without leaking secrets.
- `GEMINI_API_KEY` is transmitted exclusively via the `x-goog-api-key` HTTP header in `services/api/gemini_client.py` (never in query parameters).
- If an engine (`rerank_corrective`) triggers CRAG abstention, Live Mode preserves the abstention decision without synthesizing unsupported claims.

---

## Repository Structure

```text
retrievalbench/
├── packages/
│   ├── contracts/          # Shared Pydantic v2 schemas & StrEnums (zero internal deps)
│   ├── corpus/             # Deterministic 120-doc generator & 300-query golden suite
│   ├── engines/            # 5 isolated offline retrieval engines + factory
│   └── evals/              # 5x300 evaluation runner, 7-class autopsy, v0->v4 optimizer
├── services/api/           # Async FastAPI backend, Replay/Live Gemini, SPA static mount
├── apps/web/               # React 19 + TypeScript + Vite Obsidian Control UI
├── evals/artifacts/        # Precomputed leaderboard, autopsy, optimization & trace JSONs
├── benchmarks/             # Async throughput, latency, and RSS memory benchmark
├── tests/                  # Contracts, corpus, engines, evals, API, security & E2E smoke
├── Dockerfile              # Multi-stage node:22-slim + python:3.12-slim non-root image
├── docker-compose.yml      # Single-service 512M memory-bounded container config
├── .github/workflows/ci.yml# Ruff, pytest, frontend build, Docker build & container smoke
├── DECISIONS.md            # Architectural Decision Records (ADR-001 .. ADR-006)
└── FAILURE_LOG.md          # Verified failure autopsies & honest all-engine failure cases
```
