"""Pure-Python Chunk-Graph construction, bridge retrieval, selective windowing, and Stage-1 scoring.

Designed to run in zero-GPU environments (standard CPU servers, serverless workers, Cloudflare
Durable Objects, or edge runtimes) with zero MLX, PyTorch, or native runtime dependencies.
"""

from __future__ import annotations

import math
import posixpath
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..cross_encoder import CrossEncoderModel
from .chunk_window import (
    extract_head_and_query_window,
    extract_query_centered_window,
    select_best_section_index,
    tokenize_terms,
)
from .rerank_metadata import rerank_candidate_metadata

_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)")
_MD_LINK_RE = re.compile(r"\]\(([^)#\s]+)")
_CODE_FILE_RE = re.compile(r"`([a-zA-Z0-9_./-]{3,160}\.(?:md|markdown|txt|py|ts|tsx|js|json|ya?ml|toml|sh|pdf|rst))`")

_EDGE_PRIORITY = {
    "adjacent": 5,
    "explicit_ref": 4,
    "same_doc_section": 3,
    "shared_entity": 2,
    "same_dir_sibling": 1,
}


@dataclass(frozen=True)
class ChunkNode:
    """One indexed document chunk/section in a :class:`ChunkGraph`."""

    chunk_id: str
    document_id: str
    chunk_index: int
    heading: str
    text: str
    parent_dir: str = ""
    chunk_type: str = "body"


@dataclass(frozen=True)
class ChunkEdge:
    """Typed directed/undirected relationship between two chunk nodes."""

    target_id: str
    edge_type: str
    weight: float


def _normalize_doc_path(raw: str) -> str:
    norm = (raw or "").strip().replace("\\", "/")
    if not norm:
        return ""
    if "://" in norm:
        return ""
    return norm.lstrip("./")


def extract_explicit_references(text: str) -> set[str]:
    """Extract normalized filename/path stems referenced via wikilinks, markdown links, or code spans."""
    if not text:
        return set()
    refs: set[str] = set()
    for pattern in (_WIKILINK_RE, _MD_LINK_RE, _CODE_FILE_RE):
        for match in pattern.finditer(text):
            raw = (match.group(1) or "").strip()
            norm = _normalize_doc_path(raw).lower()
            if not norm or norm.startswith("#") or norm.startswith("mailto:"):
                continue
            refs.add(norm)
            base = posixpath.basename(norm)
            if base:
                refs.add(base)
            stem, _ = posixpath.splitext(base)
            if len(stem) >= 4:
                refs.add(stem)
    return refs


def _extract_frontmatter_anchor(node: ChunkNode) -> str:
    """Return a compact front-matter metadata summary when ``node`` holds YAML/TOML front matter."""
    raw = (node.text or "").strip()
    if not raw:
        return ""
    if node.chunk_type == "frontmatter":
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and ln.strip() not in ("---", "...", "+++")]
        return " ".join(lines)[:400]
    if node.chunk_index == 0 and (raw.startswith("---\n") or raw.startswith("---\r\n") or raw.startswith("+++\n")):
        first_fence = raw.splitlines()[0].strip()
        close_tokens = ("---", "...") if first_fence == "---" else ("+++",)
        collected: list[str] = []
        for ln in raw.splitlines()[1:]:
            s = ln.strip()
            if s in close_tokens:
                return " ".join(collected)[:400] if collected else ""
            if s:
                collected.append(s)
    return ""


class ChunkGraph:
    """In-memory sparse graph over document chunks supporting 1-hop bridge lookup and selective expansion."""

    def __init__(
        self,
        *,
        nodes_by_id: dict[str, ChunkNode],
        doc_sections: dict[str, list[ChunkNode]],
        chunk_tokens: dict[str, frozenset[str]],
        doc_tokens: dict[str, frozenset[str]],
        idf_weights: dict[str, float],
        edges: dict[str, list[ChunkEdge]],
        doc_neighbors: dict[str, dict[str, tuple[str, float]]],
        dir_docs: dict[str, list[str]],
        doc_frontmatter: dict[str, str] | None = None,
    ) -> None:
        self.nodes_by_id = nodes_by_id
        self.doc_sections = doc_sections
        self.chunk_tokens = chunk_tokens
        self.doc_tokens = doc_tokens
        self.idf_weights = idf_weights
        self.edges = edges
        self.doc_neighbors = doc_neighbors
        self.dir_docs = dir_docs
        self.doc_frontmatter = dict(doc_frontmatter or {})

    def stats(self) -> dict[str, int]:
        """Return aggregate graph size metrics (safe for logs/reports, zero content leakage)."""
        edge_counts: Counter[str] = Counter()
        for edge_list in self.edges.values():
            for edge in edge_list:
                edge_counts[edge.edge_type] += 1
        doc_edge_counts: Counter[str] = Counter()
        for nbrs in self.doc_neighbors.values():
            for edge_type, _ in nbrs.values():
                doc_edge_counts[edge_type] += 1
        return {
            "num_chunks": len(self.nodes_by_id),
            "num_docs": len(self.doc_sections),
            "adjacent_edges": edge_counts["adjacent"] // 2,
            "explicit_ref_doc_edges": doc_edge_counts["explicit_ref"] // 2,
            "shared_entity_doc_edges": doc_edge_counts["shared_entity"] // 2,
        }

    def select_complementary_section(
        self,
        doc_id: str,
        primary_idx: int,
        query_terms: set[str],
        *,
        seen_keys: set[tuple[str, int]] | None = None,
        neighbor_char_cap: int = 600,
        locality_bonus: float = 1.15,
    ) -> tuple[int, str, str] | None:
        """Pick the highest-value unseen section in ``doc_id`` covering missing query terms."""
        sections = self.doc_sections.get(doc_id)
        if not sections or neighbor_char_cap <= 0 or not query_terms:
            return None
        if primary_idx < 0 or primary_idx >= len(sections):
            return None

        blocked = set(seen_keys or ())
        primary_node = sections[primary_idx]
        primary_toks = self.chunk_tokens.get(primary_node.chunk_id, frozenset())
        missing_terms = query_terms - primary_toks

        best_key: tuple[int, float, float, int, int] | None = None
        best_sec: ChunkNode | None = None
        best_pos = -1

        for pos, node in enumerate(sections):
            if pos == primary_idx or (doc_id, pos) in blocked:
                continue
            raw = node.text.strip()
            if not raw:
                continue
            toks = self.chunk_tokens.get(node.chunk_id, frozenset())
            total_overlap = toks & query_terms
            if not total_overlap:
                continue

            is_adj = 1 if abs(pos - primary_idx) == 1 else 0
            mult = locality_bonus if is_adj else 1.0
            missing_score = sum(self.idf_weights.get(t, 1.0) for t in (toks & missing_terms)) * mult
            total_score = sum(self.idf_weights.get(t, 1.0) for t in total_overlap) * mult
            adj_pref = 2 if pos == primary_idx + 1 else (1 if pos == primary_idx - 1 else 0)
            cand_key = (is_adj, missing_score, total_score, adj_pref, -pos)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_sec = node
                best_pos = pos

        if best_sec is None:
            return None

        sec_toks = self.chunk_tokens.get(best_sec.chunk_id, frozenset())
        target_terms = (missing_terms & sec_toks) or query_terms
        snippet = extract_query_centered_window(
            best_sec.text,
            set(target_terms),
            anchor_terms=query_terms,
            idf_weights=self.idf_weights,
            max_chars=neighbor_char_cap,
        )
        if not snippet:
            return None
        edge_label = "Adjacent chunk" if abs(best_pos - primary_idx) == 1 else "Sibling section"
        return best_pos, edge_label, snippet

    def _candidate_neighbors_for_seeds(
        self,
        seed_doc_ids: Sequence[str],
        *,
        include_same_dir: bool,
    ) -> dict[str, tuple[str, float, str]]:
        """Collect 1-hop target_doc -> (edge_type, weight, via_seed_doc) keeping strongest edge."""
        seed_set = set(seed_doc_ids)
        targets: dict[str, tuple[str, float, str]] = {}

        for rank_idx, seed_doc in enumerate(seed_doc_ids):
            if not seed_doc:
                continue
            seed_decay = max(0.45, 1.0 - 0.04 * rank_idx)
            for tgt_doc, (etype, weight) in self.doc_neighbors.get(seed_doc, {}).items():
                if tgt_doc in seed_set:
                    continue
                eff_w = weight * seed_decay
                prev = targets.get(tgt_doc)
                cur_prio = (_EDGE_PRIORITY.get(etype, 0), eff_w)
                if prev is None or cur_prio > (_EDGE_PRIORITY.get(prev[0], 0), prev[1]):
                    targets[tgt_doc] = (etype, eff_w, seed_doc)

            if include_same_dir:
                parent = posixpath.dirname(seed_doc)
                if parent and parent != ".":
                    for sib_doc in self.dir_docs.get(parent, ()):
                        if sib_doc in seed_set or sib_doc == seed_doc:
                            continue
                        eff_w = 0.35 * seed_decay
                        prev = targets.get(sib_doc)
                        if prev is None:
                            targets[sib_doc] = ("same_dir_sibling", eff_w, seed_doc)

        return targets

    def find_graph_bridge_chunks(
        self,
        seed_doc_ids: Sequence[str],
        excluded_doc_ids: set[str],
        query_terms: set[str],
        covered_terms: set[str],
        *,
        max_results: int = 3,
        min_query_overlap: int = 2,
        min_idf_score: float = 4.5,
        include_same_dir: bool = False,
    ) -> list[tuple[ChunkNode, str, float]]:
        """Find top 1-hop graph-linked chunks outside ``excluded_doc_ids`` passing strict IDF gates."""
        if max_results <= 0 or not seed_doc_ids or not query_terms:
            return []

        uncovered = query_terms - covered_terms
        targets = self._candidate_neighbors_for_seeds(seed_doc_ids, include_same_dir=include_same_dir)
        scored: list[tuple[float, ChunkNode, str]] = []

        for tgt_doc, (etype, edge_weight, _via_seed) in targets.items():
            if tgt_doc in excluded_doc_ids:
                continue
            secs = self.doc_sections.get(tgt_doc)
            if not secs:
                continue

            sec_pairs = [(node.heading, node.text) for node in secs]
            best_pos = select_best_section_index(
                query_terms,
                set(uncovered) if uncovered else query_terms,
                sec_pairs,
                idf_weights=self.idf_weights,
            )
            best_node = secs[best_pos]
            node_toks = self.chunk_tokens.get(best_node.chunk_id, frozenset())
            overlap = node_toks & query_terms
            if len(overlap) < min_query_overlap:
                continue

            total_idf = sum(self.idf_weights.get(t, 1.0) for t in overlap)
            if total_idf < min_idf_score:
                continue

            uncovered_idf = sum(self.idf_weights.get(t, 1.0) for t in (overlap & uncovered))
            if etype == "same_dir_sibling" and uncovered_idf < min_idf_score:
                continue

            bridge_score = edge_weight * ((2.0 * uncovered_idf) + total_idf)
            scored.append((bridge_score, best_node, etype))

        scored.sort(key=lambda item: (item[0], item[1].chunk_id), reverse=True)
        return [(node, etype, score) for score, node, etype in scored[:max_results]]

    def expand_funnel_with_graph(
        self,
        query: str,
        ordered_indices: Sequence[int],
        stage1_scores: Sequence[float],
        cand_doc_ids: Sequence[str | None],
        core_slice: Sequence[int],
        *,
        max_pool_rescue: int = 3,
        max_external_inject: int = 3,
        seed_top_n: int = 12,
        min_query_overlap: int = 2,
        min_idf_score: float = 4.5,
        include_same_dir: bool = True,
    ) -> tuple[list[int], list[tuple[ChunkNode, str, float]]]:
        """Rescue pool tail candidates and 1-hop external chunks via graph edges from top funnel seeds."""
        q_terms = set(tokenize_terms(query))
        if not q_terms or not core_slice:
            return [], []

        chosen_set = set(core_slice)
        core_docs: list[str] = []
        covered_terms: set[str] = set()
        for idx in core_slice:
            doc_id = cand_doc_ids[idx]
            if doc_id and doc_id not in core_docs:
                core_docs.append(doc_id)
                covered_terms |= self.doc_tokens.get(doc_id, frozenset())

        seed_docs = core_docs[: max(1, seed_top_n)]
        targets = self._candidate_neighbors_for_seeds(seed_docs, include_same_dir=include_same_dir)

        rescued_pool_indices: list[int] = []
        if max_pool_rescue > 0 and targets:
            uncovered = q_terms - covered_terms
            seen_rescue_docs = set(core_docs)
            pool_cands: list[tuple[float, int, str]] = []
            for idx in ordered_indices:
                if idx in chosen_set:
                    continue
                doc_id = cand_doc_ids[idx]
                if not doc_id or doc_id in seen_rescue_docs:
                    continue
                edge_info = targets.get(doc_id)
                if edge_info is None:
                    continue
                etype, edge_w, _ = edge_info
                dtoks = self.doc_tokens.get(doc_id, frozenset())
                overlap = dtoks & q_terms
                if not overlap:
                    continue
                total_idf = sum(self.idf_weights.get(t, 1.0) for t in overlap)
                uncov_idf = sum(self.idf_weights.get(t, 1.0) for t in (overlap & uncovered))
                if etype == "same_dir_sibling" and len(overlap) < min_query_overlap:
                    continue
                s1 = max(0.0, float(stage1_scores[idx])) if 0 <= idx < len(stage1_scores) else 0.0
                rank_score = edge_w * ((2.0 * uncov_idf) + total_idf + (1.5 * s1))
                pool_cands.append((rank_score, idx, doc_id))

            pool_cands.sort(key=lambda item: (item[0], -item[1]), reverse=True)
            for _sc, idx, doc_id in pool_cands:
                if doc_id in seen_rescue_docs:
                    continue
                seen_rescue_docs.add(doc_id)
                rescued_pool_indices.append(idx)
                covered_terms |= self.doc_tokens.get(doc_id, frozenset())
                if len(rescued_pool_indices) >= max_pool_rescue:
                    break

        excluded_docs = set(core_docs)
        for idx in rescued_pool_indices:
            doc_id = cand_doc_ids[idx]
            if doc_id:
                excluded_docs.add(doc_id)

        injected = self.find_graph_bridge_chunks(
            seed_docs,
            excluded_docs,
            q_terms,
            covered_terms,
            max_results=max_external_inject,
            min_query_overlap=min_query_overlap,
            min_idf_score=min_idf_score,
            include_same_dir=False,
        )
        return rescued_pool_indices, injected

    def build_selective_window_excerpt(
        self,
        primary_text: str,
        doc_id: str,
        primary_idx: int,
        query_terms: set[str],
        fact_terms: set[str],
        *,
        seed_doc_ids_in_funnel: set[str] | None = None,
        head_chars: int = 160,
        base_chars: int = 500,
        extra_edge_chars: int = 260,
        allow_expand: bool = True,
        min_unresolved_idf: float = 2.0,
    ) -> str:
        """Keep a strict ``base_chars`` floor and selectively append unresolved graph context."""
        base_span = extract_head_and_query_window(
            primary_text,
            query_terms,
            anchor_terms=fact_terms,
            idf_weights=self.idf_weights,
            head_chars=head_chars,
            max_chars=base_chars,
        )
        if not allow_expand or extra_edge_chars <= 80 or not query_terms:
            return base_span

        base_toks = set(tokenize_terms(base_span))
        unresolved = {t for t in (query_terms - base_toks) if self.idf_weights.get(t, 1.0) >= min_unresolved_idf}
        if not unresolved:
            return base_span

        # First look inside the same document (adjacent or complementary section).
        comp = self.select_complementary_section(
            doc_id,
            primary_idx,
            unresolved | query_terms,
            neighbor_char_cap=extra_edge_chars,
        )
        if comp is not None:
            comp_idx, _label, comp_snip = comp
            comp_node = self.doc_sections[doc_id][comp_idx]
            comp_toks = self.chunk_tokens.get(comp_node.chunk_id, frozenset())
            if comp_toks & unresolved:
                return f"{base_span}\n[Graph context]\n{comp_snip}"

        # Second check 1-hop explicit_ref neighbors whose doc is NOT already dominating the funnel.
        excluded = set(seed_doc_ids_in_funnel or ())
        excluded.add(doc_id)
        best_ext_score = 0.0
        best_ext_node: ChunkNode | None = None
        for tgt_doc, (etype, weight) in self.doc_neighbors.get(doc_id, {}).items():
            if etype != "explicit_ref" or tgt_doc in excluded:
                continue
            secs = self.doc_sections.get(tgt_doc)
            if not secs:
                continue
            sec_pairs = [(n.heading, n.text) for n in secs]
            pos = select_best_section_index(unresolved, query_terms, sec_pairs, idf_weights=self.idf_weights)
            node = secs[pos]
            ntoks = self.chunk_tokens.get(node.chunk_id, frozenset())
            hit_unres = ntoks & unresolved
            if not hit_unres:
                continue
            score = weight * sum(self.idf_weights.get(t, 1.0) for t in hit_unres)
            if score > best_ext_score:
                best_ext_score = score
                best_ext_node = node

        if best_ext_node is not None and best_ext_score >= min_unresolved_idf:
            ext_snip = extract_query_centered_window(
                best_ext_node.text,
                unresolved,
                anchor_terms=query_terms,
                idf_weights=self.idf_weights,
                max_chars=extra_edge_chars,
            )
            if ext_snip:
                return f"{base_span}\n[Ref: {best_ext_node.document_id}]\n{ext_snip}"

        return base_span


def build_chunk_graph(
    nodes: Sequence[ChunkNode],
    *,
    max_entity_df: int = 20,
    min_shared_entities: int = 2,
    max_entity_neighbors: int = 8,
) -> ChunkGraph:
    """Build an in-memory typed :class:`ChunkGraph` over document chunks in O(N) time."""
    nodes_by_id: dict[str, ChunkNode] = {}
    doc_sections: dict[str, list[ChunkNode]] = defaultdict(list)
    chunk_tokens: dict[str, frozenset[str]] = {}
    doc_tokens_mut: dict[str, set[str]] = defaultdict(set)
    doc_df: Counter[str] = Counter()
    sec_df: Counter[str] = Counter()
    doc_by_ref_key: dict[str, list[str]] = defaultdict(list)
    dir_docs: dict[str, list[str]] = defaultdict(list)

    for node in nodes:
        nodes_by_id[node.chunk_id] = node
        doc_sections[node.document_id].append(node)
        toks = frozenset(tokenize_terms(f"{node.heading}\n{node.text}"))
        chunk_tokens[node.chunk_id] = toks
        doc_tokens_mut[node.document_id].update(toks)
        for tok in toks:
            sec_df[tok] += 1

    total_secs = max(1, len(nodes_by_id))
    idf_weights = {tok: math.log((total_secs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in sec_df.items()}

    doc_frontmatter: dict[str, str] = {}
    doc_tokens: dict[str, frozenset[str]] = {}
    for doc_id, secs in doc_sections.items():
        secs.sort(key=lambda n: (n.chunk_index, n.chunk_id))
        fm_summary = _extract_frontmatter_anchor(secs[0]) if secs else ""
        if fm_summary:
            doc_frontmatter[doc_id] = fm_summary
        dtoks = frozenset(doc_tokens_mut[doc_id])
        doc_tokens[doc_id] = dtoks
        for tok in dtoks:
            doc_df[tok] += 1

        norm = _normalize_doc_path(doc_id).lower()
        base = posixpath.basename(norm)
        stem, _ = posixpath.splitext(base)
        for key in (norm, base, stem if len(stem) >= 4 else ""):
            if key and doc_id not in doc_by_ref_key[key]:
                doc_by_ref_key[key].append(doc_id)

        parent = posixpath.dirname(doc_id.replace("\\", "/"))
        if parent and parent != ".":
            dir_docs[parent].append(doc_id)

    edges: dict[str, list[ChunkEdge]] = defaultdict(list)
    doc_neighbors: dict[str, dict[str, tuple[str, float]]] = defaultdict(dict)

    def _record_doc_edge(src_doc: str, tgt_doc: str, edge_type: str, weight: float) -> None:
        if src_doc == tgt_doc:
            return
        for a, b in ((src_doc, tgt_doc), (tgt_doc, src_doc)):
            prev = doc_neighbors[a].get(b)
            if prev is None or (_EDGE_PRIORITY.get(edge_type, 0), weight) > (
                _EDGE_PRIORITY.get(prev[0], 0),
                prev[1],
            ):
                doc_neighbors[a][b] = (edge_type, weight)

    # 1. Adjacent sequential chunk edges + 2. Explicit cross-doc links
    for doc_id, secs in doc_sections.items():
        for i in range(len(secs) - 1):
            a_id = secs[i].chunk_id
            b_id = secs[i + 1].chunk_id
            edges[a_id].append(ChunkEdge(target_id=b_id, edge_type="adjacent", weight=1.0))
            edges[b_id].append(ChunkEdge(target_id=a_id, edge_type="adjacent", weight=1.0))

        full_text = "\n".join(f"{s.heading}\n{s.text}" for s in secs)
        for ref in extract_explicit_references(full_text):
            for tgt_doc in doc_by_ref_key.get(ref, ()):
                if tgt_doc != doc_id:
                    _record_doc_edge(doc_id, tgt_doc, "explicit_ref", 0.95)

    # 3. Bounded shared rare-entity doc edges via inverted index
    rare_vocab = {t for t, freq in doc_df.items() if 2 <= freq <= max_entity_df and len(t) >= 3}
    term_to_docs: dict[str, list[str]] = defaultdict(list)
    for doc_id, dtoks in doc_tokens.items():
        for tok in dtoks & rare_vocab:
            term_to_docs[tok].append(doc_id)

    for doc_id, dtoks in doc_tokens.items():
        shared_counts: Counter[str] = Counter()
        shared_idf: Counter[str] = Counter()
        for tok in dtoks & rare_vocab:
            w = idf_weights.get(tok, 1.0)
            for other_doc in term_to_docs[tok]:
                if other_doc != doc_id:
                    shared_counts[other_doc] += 1
                    shared_idf[other_doc] += w

        qualified = [(shared_idf[other], other) for other, cnt in shared_counts.items() if cnt >= min_shared_entities]
        qualified.sort(reverse=True)
        for sc, other_doc in qualified[:max_entity_neighbors]:
            norm_w = min(0.85, 0.45 + 0.04 * sc)
            _record_doc_edge(doc_id, other_doc, "shared_entity", norm_w)

    return ChunkGraph(
        nodes_by_id=nodes_by_id,
        doc_sections=dict(doc_sections),
        chunk_tokens=chunk_tokens,
        doc_tokens=doc_tokens,
        idf_weights=idf_weights,
        edges=dict(edges),
        doc_neighbors=dict(doc_neighbors),
        dir_docs=dict(dir_docs),
        doc_frontmatter=doc_frontmatter,
    )


class LexicalGraphStage1CrossEncoder(CrossEncoderModel):
    """Zero-GPU Stage-1 scorer blending BM25/IDF overlap, RRF/multi-arm provenance, and ChunkGraph boost.

    Runs in pure Python (<30ms per 300 candidates) with zero MLX, ONNX, or local model files,
    making it suitable for CPU-only servers, serverless workers, and Cloudflare Durable Objects.
    """

    def __init__(
        self,
        *,
        chunk_graph: ChunkGraph | None = None,
        candidate_text_fn: Callable[[int, str], str] | None = None,
        candidate_doc_fn: Callable[[int], str | None] | None = None,
        bm25_weight: float = 0.55,
        rrf_weight: float = 0.30,
        channel_weight: float = 0.15,
        graph_boost: float = 0.22,
    ) -> None:
        self._chunk_graph = chunk_graph
        self._candidate_text_fn = candidate_text_fn
        self._candidate_doc_fn = candidate_doc_fn
        self._bm25_weight = float(bm25_weight)
        self._rrf_weight = float(rrf_weight)
        self._channel_weight = float(channel_weight)
        self._graph_boost = float(graph_boost)

    @property
    def provider_name(self) -> str:
        return "lexical-graph"

    def set_chunk_graph(self, chunk_graph: ChunkGraph | None) -> None:
        """Attach or refresh the :class:`ChunkGraph` used for 1-hop Stage-1 score propagation."""
        self._chunk_graph = chunk_graph

    async def initialize(self) -> None:
        return None

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []

        groups: dict[str, list[int]] = {}
        for pos, (query, _doc) in enumerate(pairs):
            groups.setdefault(query, []).append(pos)

        all_metas = rerank_candidate_metadata.get()
        metas_aligned = all_metas is not None and len(all_metas) == len(pairs)
        scores_out = [0.0] * len(pairs)

        for query, group_indices in groups.items():
            n = len(group_indices)
            q_terms = list(dict.fromkeys(tokenize_terms(query)))
            q_set = set(q_terms)

            docs_text: list[str] = []
            doc_ids: list[str | None] = []
            cand_tok_sets: list[set[str]] = []
            cand_tok_lens: list[int] = []
            df: Counter[str] = Counter()

            for local_i, slot in enumerate(group_indices):
                raw_doc = pairs[slot][1]
                text = self._candidate_text_fn(local_i, raw_doc) if self._candidate_text_fn else raw_doc
                meta = all_metas[slot] if metas_aligned else None
                doc_id = (
                    self._candidate_doc_fn(local_i)
                    if self._candidate_doc_fn is not None
                    else (meta.normalized_doc or meta.document_id if meta is not None else None)
                )
                doc_ids.append(doc_id)
                fm_anchor = self._chunk_graph.doc_frontmatter.get(doc_id, "") if (self._chunk_graph and doc_id) else ""
                if fm_anchor and fm_anchor not in text:
                    full_str = f"{doc_id or ''} {fm_anchor} {text}"
                else:
                    full_str = f"{doc_id or ''} {text}"
                docs_text.append(full_str)
                toks_list = tokenize_terms(full_str)
                cand_tok_lens.append(len(toks_list))
                tset = set(toks_list)
                cand_tok_sets.append(tset)
                for tok in tset & q_set:
                    df[tok] += 1

            avg_dl = max(1.0, sum(cand_tok_lens) / max(1, n))
            pool_idf = {tok: math.log((n - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0) for tok in q_set}
            k1 = 1.4
            b = 0.6

            raw_bm25: list[float] = []
            for local_i in range(n):
                tset = cand_tok_sets[local_i]
                dl = cand_tok_lens[local_i]
                norm_len = k1 * (1.0 - b + b * (dl / avg_dl))
                bm25 = 0.0
                if q_set:
                    tf_counts = Counter(tokenize_terms(docs_text[local_i]))
                    for tok in q_set & tset:
                        tf = tf_counts[tok]
                        idf = pool_idf.get(tok, 1.0)
                        if self._chunk_graph is not None:
                            idf = 0.5 * idf + 0.5 * self._chunk_graph.idf_weights.get(tok, idf)
                        bm25 += idf * ((tf * (k1 + 1.0)) / (tf + norm_len))
                raw_bm25.append(bm25)

            max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
            base_scores: list[float] = []
            denom = max(1, n - 1)
            for local_i, slot in enumerate(group_indices):
                bm25_norm = (raw_bm25[local_i] / max_bm25) if max_bm25 > 1e-9 else 0.0
                meta = all_metas[slot] if metas_aligned else None
                raw_rrf = meta.rrf_rank if (meta is not None and meta.rrf_rank and meta.rrf_rank > 0) else (local_i + 1)
                rrf_norm = max(0.0, min(1.0, 1.0 - ((raw_rrf - 1) / denom)))
                ch_count = len(meta.channels) if meta is not None else 1
                ch_norm = min(1.0, ch_count / 3.0)
                score = (
                    (self._bm25_weight * bm25_norm) + (self._rrf_weight * rrf_norm) + (self._channel_weight * ch_norm)
                )
                base_scores.append(score)

            # Optional 1-hop ChunkGraph propagation boost from top-12 lexical+RRF seeds.
            if self._chunk_graph is not None and self._graph_boost > 0.0 and q_set:
                top_order = sorted(range(n), key=lambda idx: base_scores[idx], reverse=True)
                seed_docs: list[str] = []
                for idx in top_order:
                    d_id = doc_ids[idx]
                    if d_id and d_id not in seed_docs:
                        seed_docs.append(d_id)
                        if len(seed_docs) >= 12:
                            break
                targets = self._chunk_graph._candidate_neighbors_for_seeds(seed_docs, include_same_dir=False)
                for local_i in range(n):
                    d_id = doc_ids[local_i]
                    if not d_id:
                        continue
                    edge = targets.get(d_id)
                    if edge is None:
                        continue
                    _etype, edge_w, _via = edge
                    dtoks = self._chunk_graph.doc_tokens.get(d_id, frozenset()) | cand_tok_sets[local_i]
                    if len(dtoks & q_set) >= 1:
                        base_scores[local_i] += self._graph_boost * edge_w

            max_final = max(base_scores) if base_scores else 1.0
            norm_div = max_final if max_final > 1.0 else 1.0
            for local_i, slot in enumerate(group_indices):
                scores_out[slot] = max(0.0, min(1.0, base_scores[local_i] / norm_div))

        return scores_out
