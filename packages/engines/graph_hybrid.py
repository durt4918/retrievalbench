"""Graph Hybrid retrieval engine: NetworkX 2-hop entity/error-code graph + Contextual RRF."""

from __future__ import annotations

import re
import time
from collections import deque

import networkx as nx

from packages.contracts.schemas import (
    DocFormat,
    DocStatus,
    Document,
    EngineId,
    EngineTuningConfig,
    GraphHop,
    RankedHit,
    RetrievalTrace,
    RuntimeMode,
    ScoreBreakdown,
)
from packages.engines.contextual_retrieval import ContextualRetrievalEngine
from packages.engines.text_utils import (
    build_extractive_answer_and_faithfulness,
    extract_hard_anchors,
    extract_symbols,
)

_LEGACY_QUERY_RE = re.compile(
    r"\b(?:v1|v1\.0|legacy|deprecated|old\s+version|prior\s+version)\b", re.I
)
_MITIGATION_CUE_RE = re.compile(
    r"\b(?:mitigat|remediat|resolv|fix|set|enable|configure|runbook|restart|increase|decrease)\b",
    re.I,
)


class GraphHybridEngine(ContextualRetrievalEngine):
    """NetworkX entity/service/error-code knowledge graph + Contextual Hybrid RRF."""

    engine_id = EngineId.GRAPH_HYBRID
    display_name = "Graph Hybrid (NetworkX 2-Hop + RRF)"

    def __init__(self) -> None:
        super().__init__()
        self.graph: nx.DiGraph = nx.DiGraph()
        self._known_services: set[str] = set()
        self._superseded_doc_ids: set[str] = set()
        self._api_migration_v2_services: set[str] = set()
        self._passage_to_chunk_indices: dict[str, list[int]] = {}
        self._doc_to_chunk_indices: dict[str, list[int]] = {}

    def build_index(self, documents: list[Document], config: EngineTuningConfig) -> None:
        super().build_index(documents, config)
        self._known_services = {doc.service for doc in documents}
        self._superseded_doc_ids = {
            doc.supersedes_doc_id for doc in documents if doc.supersedes_doc_id
        }
        self._api_migration_v2_services = {
            doc.service
            for doc in documents
            if doc.doc_format == DocFormat.API_MIGRATION
            and doc.status == DocStatus.ACTIVE
            and doc.version.lower().startswith("v2")
        }

        self._passage_to_chunk_indices = {}
        self._doc_to_chunk_indices = {}
        for idx, chunk in enumerate(self.chunks):
            self._doc_to_chunk_indices.setdefault(chunk.doc_id, []).append(idx)
            for pid in chunk.source_passage_ids:
                self._passage_to_chunk_indices.setdefault(pid, []).append(idx)

        self._build_knowledge_graph(documents)

    def _build_knowledge_graph(self, documents: list[Document]) -> None:
        g = nx.DiGraph()
        doc_by_id = {d.doc_id: d for d in documents}

        for doc in documents:
            doc_node = f"doc:{doc.doc_id}"
            svc_node = f"svc:{doc.service}"
            g.add_node(
                doc_node,
                kind="doc",
                doc_id=doc.doc_id,
                status=doc.status.value,
                version=doc.version,
            )
            g.add_node(svc_node, kind="service", name=doc.service)
            g.add_edge(
                svc_node,
                doc_node,
                relation="MENTIONED_IN",
                doc_id=doc.doc_id,
                passage_id=None,
            )

            if doc.supersedes_doc_id and doc.supersedes_doc_id in doc_by_id:
                old_doc_node = f"doc:{doc.supersedes_doc_id}"
                g.add_node(old_doc_node, kind="doc", doc_id=doc.supersedes_doc_id)
                g.add_edge(
                    doc_node,
                    old_doc_node,
                    relation="SUPERSEDES",
                    doc_id=doc.doc_id,
                    passage_id=None,
                )

            for passage in doc.passages:
                p_node = f"passage:{passage.passage_id}"
                g.add_node(
                    p_node,
                    kind="passage",
                    doc_id=doc.doc_id,
                    passage_id=passage.passage_id,
                    service=doc.service,
                    version=doc.version,
                    status=doc.status.value,
                    doc_format=doc.doc_format.value,
                )
                g.add_edge(
                    svc_node,
                    p_node,
                    relation="MENTIONED_IN",
                    doc_id=doc.doc_id,
                    passage_id=passage.passage_id,
                )
                g.add_edge(
                    doc_node,
                    p_node,
                    relation="MENTIONED_IN",
                    doc_id=doc.doc_id,
                    passage_id=passage.passage_id,
                )

                anchors = extract_hard_anchors(passage.text)
                all_syms = set(passage.symbols) | set(extract_symbols(passage.text))
                err_codes = set(anchors["err_codes"]) | {
                    s for s in all_syms if s.startswith("ERR_")
                }
                cfg_keys = (set(anchors["dotted_keys"]) | set(anchors["snake_keys"])) - err_codes
                endpoints = set(anchors["endpoints"])
                ref_docs = set(anchors["doc_refs"])
                mentioned_svcs = set(anchors["services"]) | {
                    svc for svc in self._known_services if svc in passage.text
                }

                is_mitigation_passage = (
                    doc.doc_format in (DocFormat.ERROR_CODE_TABLE, DocFormat.SECURITY_RUNBOOK)
                    or bool(_MITIGATION_CUE_RE.search(passage.text))
                )

                for err in err_codes:
                    if err.endswith("_NONE"):
                        continue
                    err_node = f"err:{err}"
                    g.add_node(err_node, kind="error", name=err)
                    g.add_edge(
                        svc_node,
                        err_node,
                        relation="EMITS_ERROR",
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )
                    g.add_edge(
                        p_node,
                        err_node,
                        relation="EMITS_ERROR",
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )
                    rel = "MITIGATED_BY" if is_mitigation_passage else "MENTIONED_IN"
                    g.add_edge(
                        err_node,
                        p_node,
                        relation=rel,
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )

                for cfg in cfg_keys:
                    cfg_node = f"cfg:{cfg}"
                    g.add_node(cfg_node, kind="config", name=cfg)
                    g.add_edge(
                        p_node,
                        cfg_node,
                        relation="CONFIGURES",
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )
                    g.add_edge(
                        cfg_node,
                        p_node,
                        relation="CONFIGURES",
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )
                    for err in err_codes:
                        if err.endswith("_NONE"):
                            continue
                        g.add_edge(
                            f"err:{err}",
                            cfg_node,
                            relation="CONFIGURES",
                            doc_id=doc.doc_id,
                            passage_id=passage.passage_id,
                        )

                for ep in endpoints:
                    ep_node = f"ep:{ep}"
                    g.add_node(ep_node, kind="endpoint", name=ep)
                    g.add_edge(
                        p_node,
                        ep_node,
                        relation="MENTIONED_IN",
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )
                    g.add_edge(
                        ep_node,
                        p_node,
                        relation="MENTIONED_IN",
                        doc_id=doc.doc_id,
                        passage_id=passage.passage_id,
                    )

                for other_svc in mentioned_svcs:
                    if other_svc != doc.service:
                        other_node = f"svc:{other_svc}"
                        g.add_node(other_node, kind="service", name=other_svc)
                        g.add_edge(
                            svc_node,
                            other_node,
                            relation="DEPENDS_ON",
                            doc_id=doc.doc_id,
                            passage_id=passage.passage_id,
                        )
                        g.add_edge(
                            p_node,
                            other_node,
                            relation="DEPENDS_ON",
                            doc_id=doc.doc_id,
                            passage_id=passage.passage_id,
                        )
                        g.add_edge(
                            other_node,
                            p_node,
                            relation="MENTIONED_IN",
                            doc_id=doc.doc_id,
                            passage_id=passage.passage_id,
                        )

                for ref_doc in ref_docs:
                    if ref_doc != doc.doc_id and ref_doc in doc_by_id:
                        ref_node = f"doc:{ref_doc}"
                        g.add_edge(
                            p_node,
                            ref_node,
                            relation="MITIGATED_BY",
                            doc_id=ref_doc,
                            passage_id=None,
                        )

        self.graph = g

    def _extract_seed_entities(
        self, query: str, seed_texts: list[str], seed_passages: list[str], seed_services: list[str]
    ) -> list[tuple[str, float]]:
        seeds: dict[str, float] = {}

        def add_if_exists(node_id: str, weight: float) -> None:
            if node_id in self.graph:
                prev = seeds.get(node_id, 0.0)
                if weight > prev:
                    seeds[node_id] = weight

        # Query and Rank-1 chunk specific entities get highest priority
        ordered_sources = [(query, 4.0)] + [
            (txt, 3.5 if i == 0 else 1.8) for i, txt in enumerate(seed_texts)
        ]
        for text, base_w in ordered_sources:
            anchors = extract_hard_anchors(text)
            for err in anchors["err_codes"]:
                add_if_exists(f"err:{err}", base_w + 1.5)
            for cfg in anchors["dotted_keys"] + anchors["snake_keys"]:
                add_if_exists(f"cfg:{cfg}", base_w + 1.0)
            for ep in anchors["endpoints"]:
                add_if_exists(f"ep:{ep}", base_w + 0.8)
            for dref in anchors["doc_refs"]:
                add_if_exists(f"doc:{dref}", base_w + 0.8)
            for svc in anchors["services"]:
                add_if_exists(f"svc:{svc}", base_w * 0.35)
            for svc in self._known_services:
                if svc in text:
                    add_if_exists(f"svc:{svc}", base_w * 0.35)

        for i, pid in enumerate(seed_passages):
            add_if_exists(f"passage:{pid}", 3.0 if i == 0 else 1.5)
        for i, svc in enumerate(seed_services):
            add_if_exists(f"svc:{svc}", 0.8 if i == 0 else 0.4)

        return sorted(seeds.items(), key=lambda kv: kv[1], reverse=True)

    def _traverse_2hop(
        self,
        seeds: list[tuple[str, float]],
        excluded_doc_ids: set[str],
        max_hops: int,
        requests_legacy: bool,
    ) -> dict[str, tuple[float, list[GraphHop]]]:
        """BFS up to max_hops collecting linked distinct-doc passages and GraphHops."""
        if not seeds or self.graph.number_of_nodes() == 0:
            return {}

        relation_weight = {
            "MITIGATED_BY": 3.0,
            "CONFIGURES": 2.6,
            "EMITS_ERROR": 2.4,
            "DEPENDS_ON": 2.0,
            "SUPERSEDES": 1.2,
            "MENTIONED_IN": 1.0,
        }

        passage_hits: dict[str, tuple[float, list[GraphHop]]] = {}
        # BFS state: (node, depth, score_acc, path_hops)
        queue: deque[tuple[str, int, float, list[GraphHop]]] = deque()
        best_score_at_node: dict[str, float] = {}
        for s_node, s_weight in seeds:
            queue.append((s_node, 0, s_weight, []))
            best_score_at_node[s_node] = s_weight

        while queue:
            curr, depth, acc_score, path = queue.popleft()
            if depth >= max_hops:
                continue

            for _, nbr, edata in self.graph.out_edges(curr, data=True):
                rel = str(edata.get("relation", "MENTIONED_IN"))
                edge_doc = str(edata.get("doc_id", ""))
                edge_pid = edata.get("passage_id")

                hop = GraphHop(
                    source_entity=curr,
                    relation=rel,
                    target_entity=nbr,
                    doc_id=edge_doc or self.graph.nodes[nbr].get("doc_id", ""),
                    passage_id=(
                        edge_pid
                        if edge_pid is not None
                        else self.graph.nodes[nbr].get("passage_id")
                    ),
                )
                new_path = [*path, hop]
                step_w = relation_weight.get(rel, 1.0)
                new_score = acc_score + step_w

                nbr_data = self.graph.nodes[nbr]
                if nbr_data.get("kind") == "passage":
                    p_doc_id = str(nbr_data.get("doc_id", ""))
                    p_id = str(nbr_data.get("passage_id", ""))
                    p_svc = str(nbr_data.get("service", ""))
                    p_ver = str(nbr_data.get("version", ""))
                    p_status = str(nbr_data.get("status", ""))

                    is_stale_v1 = (
                        not requests_legacy
                        and (
                            p_status == DocStatus.DEPRECATED.value
                            or p_doc_id in self._superseded_doc_ids
                            or (
                                nbr_data.get("doc_format") == DocFormat.API_MIGRATION.value
                                and p_ver.lower().startswith("v1")
                                and p_svc in self._api_migration_v2_services
                            )
                        )
                    )
                    if p_doc_id not in excluded_doc_ids and not is_stale_v1 and p_id:
                        deg_bonus = min(1.0, 0.1 * self.graph.degree(nbr))
                        fmt_bonus = (
                            1.2
                            if nbr_data.get("doc_format")
                            in (DocFormat.ERROR_CODE_TABLE.value, DocFormat.SECURITY_RUNBOOK.value)
                            else 0.0
                        )
                        total = new_score + deg_bonus + fmt_bonus
                        prev = passage_hits.get(p_id)
                        if prev is None or total > prev[0]:
                            passage_hits[p_id] = (total, new_path)

                next_depth = depth + 1
                if next_depth < max_hops and new_score > best_score_at_node.get(nbr, -1.0):
                    best_score_at_node[nbr] = new_score
                    queue.append((nbr, next_depth, new_score, new_path))

        return passage_hits

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RuntimeMode = RuntimeMode.REPLAY,
    ) -> RetrievalTrace:
        t0 = time.perf_counter()
        if not self.chunks or self.config is None:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RetrievalTrace(
                trace_id=self._make_trace_id(),
                query_text=query,
                engine_id=self.engine_id,
                hits=[],
                graph_hops=[],
                abstained=False,
                top_confidence=0.0,
                answer_summary="No documents indexed.",
                faithfulness_score=0.0,
                supported_claims=0,
                total_claims=1,
                latency_ms=round(elapsed, 3),
                mode=mode,
            )

        # Stage 1: Contextual Hybrid RRF (top-15)
        stage1 = self._rank_rrf_candidates(
            query=query, pool_n=25, candidate_limit=max(15, top_k * 3)
        )
        self.last_stage1_chunk_ids = [self.chunks[c.chunk_idx].chunk_id for c in stage1]
        self.last_stage1_passage_ids = list(
            dict.fromkeys(
                pid for c in stage1 for pid in self.chunks[c.chunk_idx].source_passage_ids
            )
        )

        requests_legacy = bool(_LEGACY_QUERY_RE.search(query))

        # Version-aware scoring on Stage 1: only boost v2 when competing with a stale v1
        # chunk for the same service (or explicitly requested), never penalizing active v1 docs.
        stale_services_in_stage1: set[str] = set()
        for c in stage1:
            ch = self.chunks[c.chunk_idx]
            doc = self.documents_by_id[ch.doc_id]
            if (
                ch.status == DocStatus.DEPRECATED
                or ch.doc_id in self._superseded_doc_ids
                or (
                    doc.doc_format == DocFormat.API_MIGRATION
                    and ch.version.lower().startswith("v1")
                    and ch.service in self._api_migration_v2_services
                )
            ):
                stale_services_in_stage1.add(ch.service)

        stage1_map: dict[int, tuple[float, float, float, float]] = {}
        for c in stage1:
            ch = self.chunks[c.chunk_idx]
            doc = self.documents_by_id[ch.doc_id]
            ver_adj = 0.0
            is_stale_v1 = (
                ch.status == DocStatus.DEPRECATED
                or ch.doc_id in self._superseded_doc_ids
                or (
                    doc.doc_format == DocFormat.API_MIGRATION
                    and ch.version.lower().startswith("v1")
                    and ch.service in self._api_migration_v2_services
                )
            )
            if not requests_legacy:
                if is_stale_v1:
                    ver_adj = -0.015
                elif (
                    ch.status == DocStatus.ACTIVE
                    and ch.version.lower().startswith("v2")
                    and ch.service in stale_services_in_stage1
                ):
                    ver_adj = 0.008
            stage1_map[c.chunk_idx] = (
                c.dense_score,
                c.bm25_score,
                c.rrf_score,
                max(0.0, c.rrf_score + ver_adj),
            )

        stage1_sorted = sorted(
            stage1_map.items(),
            key=lambda kv: kv[1][3],
            reverse=True,
        )

        # Top-2 seed hits (anchored so Hop-2 never displaces rank 1 or rank 2)
        top2_items = stage1_sorted[:2]
        top2_chunk_indices = {idx for idx, _ in top2_items}
        top2_doc_ids = {self.chunks[idx].doc_id for idx in top2_chunk_indices}

        seed_texts = [self.chunks[idx].text for idx, _ in top2_items]
        seed_passages = [
            pid for idx, _ in top2_items for pid in self.chunks[idx].source_passage_ids
        ]
        seed_services = [self.chunks[idx].service for idx, _ in top2_items]
        seeds = self._extract_seed_entities(
            query=query,
            seed_texts=seed_texts,
            seed_passages=seed_passages,
            seed_services=seed_services,
        )

        # Stage 2: BFS 2-hop traversal
        hop_candidates = self._traverse_2hop(
            seeds=seeds,
            excluded_doc_ids=top2_doc_ids,
            max_hops=self.config.graph_max_hops,
            requests_legacy=requests_legacy,
        )

        # Select up to 2 highest-scoring distinct-doc Hop-2 chunks
        ranked_passages = sorted(
            hop_candidates.items(),
            key=lambda kv: kv[1][0],
            reverse=True,
        )
        promoted_chunks: dict[int, tuple[float, list[GraphHop]]] = {}
        promoted_docs: set[str] = set()
        collected_hops: list[GraphHop] = []

        for pid, (hop_score, hops_path) in ranked_passages:
            c_indices = self._passage_to_chunk_indices.get(pid, [])
            if not c_indices:
                continue
            chosen_idx = c_indices[0]
            chosen_doc = self.chunks[chosen_idx].doc_id
            if chosen_idx in top2_chunk_indices or chosen_doc in promoted_docs:
                continue
            promoted_docs.add(chosen_doc)
            promoted_chunks[chosen_idx] = (hop_score, hops_path)
            for h in hops_path:
                if h not in collected_hops:
                    collected_hops.append(h)
            if len(promoted_chunks) >= 2:
                break

        # Combine Stage-1 scores + Hop-2 boost with Rank-1/Rank-2 preservation guard
        floor_top2 = (
            min(vals[3] for _, vals in top2_items) if len(top2_items) >= 2 else float("inf")
        )
        combined: list[tuple[int, ScoreBreakdown]] = []
        seen_chunks: set[int] = set()

        for hop_order, (idx, (_hop_score, _)) in enumerate(
            sorted(promoted_chunks.items(), key=lambda kv: kv[1][0], reverse=True)
        ):
            seen_chunks.add(idx)
            d_s, b_s, r_s, base_final = stage1_map.get(idx, (0.0, 0.0, 0.0, 0.0))
            g_boost = self.config.graph_hop_boost
            if g_boost > 0.0:
                boosted = base_final + g_boost
                if floor_top2 < float("inf"):
                    boosted = min(boosted, max(0.0, floor_top2 - 1e-4 * (hop_order + 1)))
            else:
                boosted = base_final
            combined.append(
                (
                    idx,
                    ScoreBreakdown(
                        dense_score=round(d_s, 6),
                        bm25_score=round(b_s, 6),
                        rrf_score=round(r_s, 6),
                        graph_boost=round(g_boost, 6),
                        final_score=round(boosted, 6),
                    ),
                )
            )

        for idx, (d_s, b_s, r_s, base_final) in stage1_sorted:
            if idx in seen_chunks:
                continue
            seen_chunks.add(idx)
            combined.append(
                (
                    idx,
                    ScoreBreakdown(
                        dense_score=round(d_s, 6),
                        bm25_score=round(b_s, 6),
                        rrf_score=round(r_s, 6),
                        graph_boost=0.0,
                        final_score=round(base_final, 6),
                    ),
                )
            )

        combined.sort(key=lambda item: item[1].final_score, reverse=True)
        selected = combined[:top_k]

        graph_entity_names = [
            h.target_entity for h in collected_hops
        ] + [h.source_entity for h in collected_hops]

        hits: list[RankedHit] = []
        for rank_idx, (c_idx, scores) in enumerate(selected, start=1):
            hits.append(
                self._build_ranked_hit(
                    rank=rank_idx,
                    chunk=self.chunks[c_idx],
                    scores=scores,
                    query=query,
                    graph_entities=graph_entity_names,
                )
            )

        max_possible_rrf = (
            (self.config.dense_weight + self.config.bm25_weight) / (self.config.rrf_k + 1)
        )
        top_rrf = selected[0][1].rrf_score if selected else 0.0
        top_conf = min(1.0, top_rrf / max(1e-6, max_possible_rrf))
        summary, faithfulness, sup_claims, tot_claims = build_extractive_answer_and_faithfulness(
            query=query,
            hits=hits,
            abstained=False,
            corpus_vocab=self.corpus_vocab,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        return RetrievalTrace(
            trace_id=self._make_trace_id(),
            query_text=query,
            engine_id=self.engine_id,
            hits=hits,
            graph_hops=collected_hops[:6],
            abstained=False,
            top_confidence=round(top_conf, 4),
            answer_summary=summary,
            faithfulness_score=faithfulness,
            supported_claims=sup_claims,
            total_claims=tot_claims,
            latency_ms=round(elapsed, 3),
            mode=mode,
        )
