"""Run the public-data benchmark and write results to evals/artifacts/real/.

Usage:
    uv sync --group realbench
    uv run --group realbench python -m packages.realbench.run scifact nfcorpus fiqa hotpotqa
    uv run --group realbench python -m packages.realbench.run scifact --skip-repo-engines

Each dataset produces one JSON file holding the metrics for every system, timings,
library versions, the dataset checksum, and per-query nDCG@10 (for failure analysis).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from packages.contracts import EngineId
from packages.realbench import retrievers as R
from packages.realbench.datasets import load_dataset
from packages.realbench.repo_engines import run_repo_engine
from packages.realbench.scoring import per_query_ndcg, score_run

OUT_DIR = Path(__file__).resolve().parents[2] / "evals" / "artifacts" / "real"

PUBLISHED_REFERENCE = {
    # nDCG@10 reported elsewhere, used only to check that our harness reproduces them.
    "bm25_beir_paper": {"scifact": 0.665, "nfcorpus": 0.325, "fiqa": 0.236, "hotpotqa": None},
    "bge_small_model_card": {
        "scifact": 0.71275,
        "nfcorpus": 0.34305,
        "fiqa": 0.40343,
        "hotpotqa": None,  # model card scores full BEIR HotpotQA, not our pooled sample
    },
}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


RUNS_DIR = Path(__file__).resolve().parents[2] / "data" / "runs"


def _system_entry(name: str, kind: str, ds, timed: R.TimedRun, **extra) -> dict:
    n = len(ds.queries)
    _save_top(ds.name, name, timed.run)
    return {
        "system": name,
        "kind": kind,
        "metrics": {k: round(v, 4) for k, v in score_run(ds, timed.run).items()},
        "index_seconds": round(timed.index_seconds, 2),
        "mean_query_ms": round(1000 * timed.query_seconds / n, 2),
        "per_query_ndcg10": {q: round(v, 4) for q, v in per_query_ndcg(ds, timed.run).items()},
        **extra,
    }


def _save_top(dataset: str, system: str, run: R.Run, k: int = 20) -> None:
    """Keep each system's top-k per query under data/runs/ (git-ignored) for qa.py."""
    path = RUNS_DIR / f"{dataset}_runs.json"
    runs = json.loads(path.read_text()) if path.exists() else {}
    runs[system] = {
        qid: dict(sorted(docs.items(), key=lambda kv: -kv[1])[:k]) for qid, docs in run.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs))


def run_dataset(name: str, skip_repo_engines: bool, skip_baselines: bool = False) -> dict:
    ds = load_dataset(name)
    print(f"\n== {name}: {len(ds.corpus)} docs, {len(ds.queries)} queries", flush=True)
    if skip_baselines:
        previous = json.loads((OUT_DIR / f"{name}.json").read_text())
        systems = [s for s in previous["systems"] if s["kind"] == "baseline"]
        return _finish(ds, name, systems, skip_repo_engines)
    systems: list[dict] = []

    b = R.bm25(ds)
    systems.append(_system_entry("bm25", "baseline", ds, b))
    d = R.dense(ds)
    systems.append(_system_entry("dense_bge_small", "baseline", ds, d))

    t0 = time.perf_counter()
    h_run = R.rrf([b.run, d.run])
    fuse_s = time.perf_counter() - t0
    hybrid = R.TimedRun(h_run, b.index_seconds + d.index_seconds,
                        b.query_seconds + d.query_seconds + fuse_s)
    systems.append(_system_entry("hybrid_rrf_bm25_dense", "baseline", ds, hybrid))

    rr = R.rerank(ds, h_run)
    rr.query_seconds += hybrid.query_seconds
    systems.append(_system_entry("hybrid_then_crossencoder", "baseline", ds, rr))
    for s in systems:
        print(f"  {s['system']:28s} nDCG@10={s['metrics']['ndcg@10']:.4f}", flush=True)
    return _finish(ds, name, systems, skip_repo_engines)


def _finish(ds, name: str, systems: list[dict], skip_repo_engines: bool) -> dict:
    if not skip_repo_engines:
        for engine_id in EngineId:
            timed, abstained = run_repo_engine(ds, engine_id)
            entry = _system_entry(
                f"repo:{engine_id.value}", "repo_engine", ds, timed, abstained_queries=abstained
            )
            systems.append(entry)
            print(f"  {entry['system']:28s} nDCG@10={entry['metrics']['ndcg@10']:.4f}"
                  f"  (abstained on {abstained})", flush=True)

    return {
        "dataset": name,
        "num_docs": len(ds.corpus),
        "num_queries": len(ds.queries),
        "source_sha256": ds.source_sha256,
        "published_reference_ndcg10": {k: v[name] for k, v in PUBLISHED_REFERENCE.items()},
        "systems": systems,
        "environment": {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": _git_sha(),
            "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
            "python": platform.python_version(),
            "libraries": {
                p: version(p)
                for p in ("sentence-transformers", "torch", "bm25s", "pytrec-eval-terrier")
            },
            "models": {"dense": R.DENSE_MODEL, "rerank": R.RERANK_MODEL},
            "settings": {"rrf_k": R.RRF_K, "rerank_depth": R.RERANK_DEPTH},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=["scifact", "nfcorpus", "fiqa", "hotpotqa"])
    parser.add_argument("--skip-repo-engines", action="store_true")
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="reuse baseline entries from the existing artifact; rerun only repo engines",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        result = run_dataset(name, args.skip_repo_engines, args.skip_baselines)
        path = OUT_DIR / f"{name}.json"
        path.write_text(json.dumps(result, indent=1))
        print(f"  wrote {path.relative_to(OUT_DIR.parents[2])}")


if __name__ == "__main__":
    main()
