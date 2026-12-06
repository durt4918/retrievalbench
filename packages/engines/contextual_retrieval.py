"""Contextual Retrieval engine: Anthropic-style header enrichment + Hybrid RRF."""

from __future__ import annotations

from packages.contracts.schemas import Chunk, Document, EngineId, EngineTuningConfig
from packages.engines.hybrid_rrf import HybridRRFEngine
from packages.engines.text_utils import build_contextual_header, chunk_document_structure_aware


class ContextualRetrievalEngine(HybridRRFEngine):
    """Structure-aware chunks prepended with Doc/Service/Version/Section headers + RRF."""

    engine_id = EngineId.CONTEXTUAL_RETRIEVAL
    display_name = "Contextual Retrieval (Header-Enriched RRF)"

    def _chunk_documents(
        self, documents: list[Document], config: EngineTuningConfig
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(
                chunk_document_structure_aware(
                    doc=doc,
                    engine_id=self.engine_id,
                    max_chunk_chars=700,
                    include_contextual_header=True,
                )
            )
        return chunks

    def _index_texts(self, config: EngineTuningConfig) -> list[str]:
        weight = config.contextual_header_weight
        if weight <= 0.0:
            return [c.text for c in self.chunks]
        repeats = max(1, int(round(weight)))
        indexed: list[str] = []
        for chunk in self.chunks:
            doc = self.documents_by_id[chunk.doc_id]
            header = build_contextual_header(doc, chunk.section_title)
            header_block = "\n".join([header] * repeats)
            indexed.append(f"{header_block}\n{chunk.text}")
        return indexed
