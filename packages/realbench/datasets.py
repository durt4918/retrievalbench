"""Download and load public retrieval datasets.

Two sources:

* BEIR (Thakur et al., 2021): SciFact, NFCorpus, FiQA-2018. Each has a corpus, a set of
  test queries, and human relevance judgments ("qrels"). These are the same files every
  BEIR paper evaluates on, so our numbers are directly comparable to published ones.
* HotpotQA distractor dev set (Yang et al., 2018). Every question needs two specific
  Wikipedia paragraphs to answer. We pool the paragraphs of a fixed sample of questions
  into one shared corpus, so each question has to find its 2 gold paragraphs among
  thousands, not just among its own 10 candidates.

Raw data is downloaded into ``data/`` (git-ignored). Only results are committed.
"""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlretrieve

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
BEIR_DATASETS = ("scifact", "nfcorpus", "fiqa")

HOTPOT_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/"
    "distractor/validation-00000-of-00001.parquet"
)
HOTPOT_SAMPLE_SIZE = 1000
HOTPOT_SAMPLE_SEED = 13  # fixed before any results were looked at


@dataclass
class RetrievalDataset:
    """A corpus, queries, and relevance judgments in the standard BEIR shape."""

    name: str
    corpus: dict[str, dict[str, str]]  # doc_id -> {"title": ..., "text": ...}
    queries: dict[str, str]  # query_id -> query text
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: relevance grade}
    answers: dict[str, str] = field(default_factory=dict)  # only for QA datasets
    source_sha256: str = ""

    def doc_text(self, doc_id: str) -> str:
        doc = self.corpus[doc_id]
        title = doc.get("title", "").strip()
        return f"{title}\n{doc['text']}" if title else doc["text"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urlretrieve(url, dest)
    return dest


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_beir(name: str, split: str = "test") -> RetrievalDataset:
    """Load a BEIR dataset, downloading it on first use."""
    if name not in BEIR_DATASETS:
        raise ValueError(f"unknown BEIR dataset {name!r}; choose from {BEIR_DATASETS}")
    zip_path = _download(BEIR_URL.format(name=name), DATA_DIR / f"{name}.zip")
    folder = DATA_DIR / name
    if not folder.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_DIR)

    corpus = {
        row["_id"]: {"title": row.get("title", ""), "text": row["text"]}
        for row in _read_jsonl(folder / "corpus.jsonl")
    }

    qrels: dict[str, dict[str, int]] = {}
    with (folder / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        next(f)  # header: query-id corpus-id score
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)

    all_queries = {row["_id"]: row["text"] for row in _read_jsonl(folder / "queries.jsonl")}
    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}

    return RetrievalDataset(
        name=name,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        source_sha256=_sha256(zip_path),
    )


def load_hotpotqa(
    sample_size: int = HOTPOT_SAMPLE_SIZE, seed: int = HOTPOT_SAMPLE_SEED
) -> RetrievalDataset:
    """Build a pooled multi-hop retrieval set from the HotpotQA distractor dev split.

    Each sampled question contributes its 10 paragraphs (2 gold + 8 distractors) to a
    shared corpus. Paragraphs are keyed by Wikipedia title, so a paragraph shared by
    several questions appears once. A question is relevant to exactly its 2 gold titles.
    """
    import pyarrow.parquet as pq  # only needed for this dataset

    path = _download(HOTPOT_URL, DATA_DIR / "hotpotqa_distractor_validation.parquet")
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(seed)
    sample = rng.sample(rows, sample_size)

    corpus: dict[str, dict[str, str]] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    answers: dict[str, str] = {}
    for row in sample:
        ctx = row["context"]
        for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True):
            corpus.setdefault(title, {"title": title, "text": "".join(sentences).strip()})
        gold_titles = set(row["supporting_facts"]["title"])
        qid = row["id"]
        queries[qid] = row["question"]
        qrels[qid] = {t: 1 for t in gold_titles}
        answers[qid] = row["answer"]

    return RetrievalDataset(
        name="hotpotqa",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        answers=answers,
        source_sha256=_sha256(path),
    )


def load_dataset(name: str) -> RetrievalDataset:
    return load_hotpotqa() if name == "hotpotqa" else load_beir(name)
