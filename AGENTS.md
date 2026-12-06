# RetrievalBench — Repository Governance (`AGENTS.md`)

## Directory Boundaries
- `packages/contracts/`: Shared Pydantic v2 schemas and `StrEnum` types only. **Zero** internal package dependencies.
- `packages/corpus/`: Deterministic 120-document technical corpus and 300-query golden suite (`seed=20261205`). Depends **only** on `packages.contracts`.
- `packages/engines/`: Five isolated offline retrieval engines (`naive_dense`, `hybrid_rrf`, `contextual_retrieval`, `rerank_corrective`, `graph_hybrid`). Depends on `packages.contracts` and `packages.corpus` types. **Zero** network or LLM API calls.
- `packages/realbench/`: **Opt-in** public-data benchmark (BEIR SciFact / NFCorpus / FiQA, pooled HotpotQA). Installed only with `uv sync --group realbench`; may use `sentence-transformers`/`torch` and download datasets. Never imported by runtime code, never shipped in the container.
- `packages/evals/`: Automated 5x300 evaluation runner, 7-class failure autopsy engine, `v0 -> v4` optimizer, and artifact generator (`evals/artifacts/`). Depends on `contracts`, `corpus`, and `engines`.
- `services/api/`: Async FastAPI backend (`Replay` and optional `Live` Gemini modes) and static SPA serving (`apps/web/dist`). Depends on `packages/*`.
- `apps/web/`: React 19 + TypeScript + Vite dashboard. Communicates **exclusively** via FastAPI HTTP JSON endpoints.

## Non-Negotiable Invariants
1. **Demo Integrity**: All retrieval, corpus generation, evaluation, autopsy, and optimization code must be original to this repository. Never copy external open-source core logic or delegate execution to external tools.
2. **Offline & Lean Footprint**: All 5 engines, tests, CI, and the demo container run 100% offline with zero API keys. Runtime RAM must stay `<512MB` in a single container (`--workers 1`).
3. **Forbidden ML Packages (runtime)**: Outside the opt-in `realbench` dependency group, never add `torch`, `tensorflow`, `keras`, `sentence-transformers`, `transformers`, `jax`, `llama-index`, or `langchain`.
4. **Replay-First & Secret Safety**: Default `RETRIEVALBENCH_MODE=replay` requires zero secrets. Optional `RETRIEVALBENCH_MODE=live` gates cleanly on `GEMINI_API_KEY` (passed only via `x-goog-api-key` HTTP header, never URL params). Never commit secrets or `.env` files.
5. **UI Truthfulness & Visual Craft**: Zero hardcoded metrics in `apps/web/`—every KPI, heatmap cell, chart, and autopsy trace loads from live API endpoints backed by `evals/artifacts/`. Cap percentage Y-axes at `100%`, prevent label overlap and desktop horizontal overflow, and use non-breaking `→` (`v0\u00A0→\u00A0v4`) on version transitions.

6. **No tuning on test queries**: Public-data results use fixed, documented settings. Never tune engine configs against BEIR/HotpotQA test queries.

## Verification Commands
```bash
uv sync
uv run ruff check .
uv run pytest -v
npm --prefix apps/web run typecheck && npm --prefix apps/web run build
```
