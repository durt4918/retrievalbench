"""Comprehensive verification suite for Milestone M2 corpus and golden queries."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from packages.contracts import DocFormat, DocStatus, QueryCategory
from packages.corpus import (
    CORPUS_SEED,
    MULTI_HOP_CHAINS,
    generate_corpus,
    generate_golden_queries,
    load_dataset,
)


def test_corpus_counts_and_formats() -> None:
    docs = generate_corpus(seed=CORPUS_SEED)
    assert len(docs) == 120

    format_counts = Counter(doc.doc_format for doc in docs)
    for fmt in DocFormat:
        assert format_counts[fmt] == 24

    status_counts = Counter(doc.status for doc in docs)
    assert status_counts[DocStatus.ACTIVE] > 0
    assert status_counts[DocStatus.DEPRECATED] >= 12
    assert status_counts[DocStatus.DRAFT] >= 1


def test_determinism_across_calls() -> None:
    docs_a, queries_a = load_dataset(seed=CORPUS_SEED)
    docs_b, queries_b = load_dataset(seed=CORPUS_SEED)

    assert [d.model_dump() for d in docs_a] == [d.model_dump() for d in docs_b]
    assert [q.model_dump() for q in queries_a] == [q.model_dump() for q in queries_b]


def test_no_duplicate_ids_or_query_texts() -> None:
    docs, queries = load_dataset(seed=CORPUS_SEED)

    doc_ids = [d.doc_id for d in docs]
    assert len(doc_ids) == len(set(doc_ids)) == 120

    passage_ids = [p.passage_id for d in docs for p in d.passages]
    assert len(passage_ids) == len(set(passage_ids))

    query_ids = [q.query_id for q in queries]
    assert len(query_ids) == len(set(query_ids)) == 300
    assert query_ids == [f"q-{i:03d}" for i in range(1, 301)]

    query_texts = [q.text for q in queries]
    assert len(query_texts) == len(set(query_texts)) == 300


def test_passage_spans_exact_slices_and_counts() -> None:
    docs = generate_corpus(seed=CORPUS_SEED)
    for doc in docs:
        assert 4 <= len(doc.passages) <= 6
        for passage in doc.passages:
            assert passage.doc_id == doc.doc_id
            assert doc.content[passage.start_char : passage.end_char] == passage.text


def test_markdown_realism_and_contextual_table_omission() -> None:
    docs = generate_corpus(seed=CORPUS_SEED)
    all_content = "\n".join(d.content for d in docs)

    assert "# " in all_content
    assert "## " in all_content
    assert "### " in all_content
    assert "```yaml" in all_content
    assert "```bash" in all_content
    assert "```python" in all_content
    assert "```json" in all_content
    assert "> DEPRECATED in v2.0" in all_content

    # 12 paired v1 (deprecated) vs v2 (active) api_migration docs
    api_docs = [d for d in docs if d.doc_format == DocFormat.API_MIGRATION]
    v1_docs = {d.service: d for d in api_docs if d.version == "v1"}
    v2_docs = {d.service: d for d in api_docs if d.version == "v2"}
    assert len(v1_docs) == 12
    assert len(v2_docs) == 12
    for svc, v2 in v2_docs.items():
        assert v2.status == DocStatus.ACTIVE
        assert v1_docs[svc].status == DocStatus.DEPRECATED
        assert v2.supersedes_doc_id == v1_docs[svc].doc_id

    # Critical realism: error_code_table inner table passages omit title, service, version
    err_tables = [d for d in docs if d.doc_format == DocFormat.ERROR_CODE_TABLE]
    for doc in err_tables:
        sla_passage = doc.passages[2]
        assert sla_passage.is_table is True
        assert doc.service not in sla_passage.text
        assert doc.title not in sla_passage.text
        assert doc.version not in sla_passage.text


def test_golden_queries_categories_and_facts() -> None:
    docs, queries = load_dataset(seed=CORPUS_SEED)
    assert len(queries) == 300

    cat_counts = Counter(q.category for q in queries)
    for cat in QueryCategory:
        assert cat_counts[cat] == 50

    passages_by_id = {p.passage_id: p for d in docs for p in d.passages}
    docs_by_id = {d.doc_id: d for d in docs}

    for q in queries:
        if q.category == QueryCategory.UNANSWERABLE_ABSTENTION:
            assert q.expected_abstention is True
            assert q.ground_truth_passage_ids == []
            assert q.required_facts == []
        else:
            assert q.expected_abstention is False
            assert len(q.ground_truth_passage_ids) >= 1
            for pid in q.ground_truth_passage_ids:
                assert pid in passages_by_id
            concat_text = "\n".join(
                passages_by_id[pid].text for pid in q.ground_truth_passage_ids
            )
            assert len(q.required_facts) >= 1
            for fact in q.required_facts:
                assert fact in concat_text, (
                    f"Missing required fact {fact!r} for {q.query_id}"
                )

    # Multi-hop validation
    assert len(MULTI_HOP_CHAINS) >= 25
    mh_queries = [q for q in queries if q.category == QueryCategory.MULTI_HOP_REASONING]
    assert len(mh_queries) == 50
    for q in mh_queries:
        assert len(q.ground_truth_passage_ids) == 2
        assert len(q.hop_chain) >= 3
        hop1_p = passages_by_id[q.ground_truth_passage_ids[0]]
        hop2_p = passages_by_id[q.ground_truth_passage_ids[1]]
        assert hop1_p.doc_id != hop2_p.doc_id
        hop1_doc = docs_by_id[hop1_p.doc_id]
        hop2_doc = docs_by_id[hop2_p.doc_id]
        assert hop1_doc.service != hop2_doc.service
        # Hop-2 omits source service name so naive_dense misses without graph traversal
        assert hop1_doc.service not in hop2_p.text

    # Version conflict validation: v2 facts must not appear in paired v1 docs
    vc_queries = [q for q in queries if q.category == QueryCategory.VERSION_CONFLICT]
    assert len(vc_queries) == 50
    api_v1_by_svc = {
        d.service: d
        for d in docs
        if d.doc_format == DocFormat.API_MIGRATION and d.version == "v1"
    }
    for q in vc_queries:
        assert q.target_version == "v2"
        gt_doc = docs_by_id[passages_by_id[q.ground_truth_passage_ids[0]].doc_id]
        assert gt_doc.version == "v2"
        assert gt_doc.status == DocStatus.ACTIVE
        v1_doc = api_v1_by_svc[gt_doc.service]
        for fact in q.required_facts:
            assert fact not in v1_doc.content

    # Unanswerable validation: fabricated tokens must not exist in corpus
    corpus_blob = "\n".join(d.content for d in docs)
    for forbidden_tok in ("v3", "v4", "ERR_QNT_", "GraphQL", "WebAssembly", "CUDA"):
        assert forbidden_tok not in corpus_blob


def test_corpus_package_import_boundaries() -> None:
    corpus_dir = Path(__file__).resolve().parents[1] / "packages" / "corpus"
    for py_file in corpus_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("packages.engines", "packages.evals", "services")
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("packages.engines", "packages.evals", "services")
                )


def test_generate_golden_queries_standalone() -> None:
    queries = generate_golden_queries()
    assert len(queries) == 300
