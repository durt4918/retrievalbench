"""Run RetrievalBench's own 5 engines on public data.

The engines were designed against the synthetic corpus in ``packages/corpus`` (RFCs,
postmortems, versioned API docs). Public datasets have none of that metadata, so the
adapter fills the fields neutrally: every doc is one passage, version "v1", status
active, service "public". Engines that lean on version or service signals therefore get
no help from them here, which is the point: this measures how the engines generalize.

Each doc's content is ``title + "\n" + text``, exactly what the baselines index, so no
engine is missing the title. An engine returns chunks; a chunk maps back to its source
doc. A doc's score is the best rank any of its chunks reached. The engines run with the
same default v4 config the synthetic benchmark uses, with no tuning on the public test
queries.
"""

from __future__ import annotations

import asyncio
import time

from packages.contracts import DocFormat, DocStatus, Document, EngineId, PassageSpan
from packages.engines.factory import build_engine
from packages.realbench.datasets import RetrievalDataset
from packages.realbench.retrievers import Run, TimedRun


def to_documents(ds: RetrievalDataset) -> list[Document]:
    docs: list[Document] = []
    for doc_id, doc in ds.corpus.items():
        # Same text the baselines index (title + body), so the comparison is like for like.
        text = ds.doc_text(doc_id).strip() or "(empty)"
        title = doc.get("title", "").strip() or doc_id
        passage = PassageSpan(
            passage_id=f"{doc_id}#p1",
            doc_id=doc_id,
            section_title=title,
            start_char=0,
            end_char=len(text),
            text=text,
        )
        docs.append(
            Document(
                doc_id=doc_id,
                title=title,
                doc_format=DocFormat.RFC,  # required field; no public-data equivalent
                service="public",
                version="v1",
                status=DocStatus.ACTIVE,
                effective_date="2021-01-01",
                content=text,
                passages=[passage],
            )
        )
    return docs


def run_repo_engine(
    ds: RetrievalDataset, engine_id: EngineId, top_k: int = 100
) -> tuple[TimedRun, int]:
    """Return the run and how many queries the engine abstained on."""
    t0 = time.perf_counter()
    engine = build_engine(engine_id, to_documents(ds))
    t1 = time.perf_counter()

    async def _all() -> tuple[Run, int]:
        run: Run = {}
        abstained = 0
        for qid, text in ds.queries.items():
            trace = await engine.retrieve(text, top_k=top_k)
            abstained += trace.abstained
            scores: dict[str, float] = {}
            for hit in trace.hits:
                # Higher is better for pytrec_eval; keep each doc's best (lowest) rank.
                scores.setdefault(hit.doc_id, float(top_k - hit.rank + 1))
            run[qid] = scores
        return run, abstained

    run, abstained = asyncio.run(_all())
    return TimedRun(run, t1 - t0, time.perf_counter() - t1), abstained
