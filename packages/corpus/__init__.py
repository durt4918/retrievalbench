"""Deterministic 120-doc corpus and 300-query golden suite for RetrievalBench."""

from __future__ import annotations

from packages.contracts import Document, GoldenQuery
from packages.corpus.generator import CORPUS_SEED, generate_corpus
from packages.corpus.queries import generate_golden_queries
from packages.corpus.templates import MULTI_HOP_CHAINS, PAIRED_SERVICES, SERVICES


def load_dataset(seed: int = CORPUS_SEED) -> tuple[list[Document], list[GoldenQuery]]:
    """Generate and return the deterministic (documents, golden_queries) dataset."""
    documents = generate_corpus(seed=seed)
    queries = generate_golden_queries(documents=documents, seed=seed)
    return documents, queries


__all__ = [
    "CORPUS_SEED",
    "SERVICES",
    "PAIRED_SERVICES",
    "MULTI_HOP_CHAINS",
    "generate_corpus",
    "generate_golden_queries",
    "load_dataset",
]
