"""Pure-strategy helpers and two-speed cascading wrapper for listwise reranking (Phases 2–4)."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Literal

from ..cross_encoder import CrossEncoderModel
from .chunk_window import tokenize_terms
from .rerank_metadata import RerankCandidateMeta, rerank_candidate_metadata

logger = logging.getLogger(__name__)

_FULL_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:why\s+did|how\s+did|why\s+was|how\s+was|history|timeline|previous(?:ly)?|"
    r"before|used\s+to|migrated\s+from|when\s+did|what\s+changed|compare|evolution|"
    r"chronolog\w*|originally|root\s+cause)\b"
    r"|почему|истори\w*|раньше|когда\s+перешл\w*|что\s+изменил\w*|сравни\w*"
    r")",
    re.IGNORECASE,
)

_HEAD_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:current(?:ly)?|active|status|latest|right\s+now|default|what\s+do\s+i\s+use|"
    r"prefer(?:red|ence)?|nowadays|now\s+use)\b"
    r"|сейчас|текущ\w*|статус\w*|актуальн\w*"
    r")",
    re.IGNORECASE,
)

_DEEP_STAGE2_RE = re.compile(
    r"(?:"
    r"\b(?:before|after|yesterday|last\s+\w+|why|not|except|compare|current(?:ly)?|status|latest)\b"
    r"|почему|сейчас|статус\w*"
    r")",
    re.IGNORECASE,
)


def classify_query_intent(query: str) -> Literal["head", "full"]:
    """Classify recall intent as current-state ('head') or historical/causal ('full').

    Checks causal/historical cues first and defaults to 'full' when ambiguous so
    evolution or timeline evidence is never pruned aggressively.
    """
    text = (query or "").strip()
    if not text:
        return "full"
    if _FULL_INTENT_RE.search(text):
        return "full"
    if _HEAD_INTENT_RE.search(text):
        return "head"
    return "full"


def resolve_query_intent(query: str, intent_mode: str) -> Literal["head", "full"] | None:
    """Resolve configured intent_mode ('auto', 'head', 'full', or 'off') for a query."""
    mode = (intent_mode or "").strip().lower()
    if not mode or mode == "off":
        return None
    if mode == "head":
        return "head"
    if mode == "full":
        return "full"
    if mode == "auto":
        return classify_query_intent(query)
    raise ValueError(f"Unsupported llm-multicriteria intent_mode: {intent_mode!r}")


def intent_prompt_line(intent: str | None) -> str | None:
    """Return optional prompt instruction line for the resolved intent mode."""
    if intent == "head":
        return (
            "Intent mode: head (current state — prioritize latest authoritative status/preference "
            "and place demonstrably outdated mutable-state claims in superseded_ids)."
        )
    if intent == "full":
        return (
            "Intent mode: full (history/causal/general — preserve timeline, migration, "
            "and causal evidence; leave superseded_ids empty)."
        )
    return None


def partition_round_robin(count: int, shard_size: int) -> list[list[int]]:
    """Split ``count`` indices across RRF-interleaved shards (TourRank style)."""
    if count <= 0:
        return []
    if shard_size <= 0 or count <= shard_size:
        return [list(range(count))]
    num_shards = max(2, math.ceil(count / shard_size))
    return [list(range(shard_idx, count, num_shards)) for shard_idx in range(num_shards)]


def interleave_shard_winners(shard_winner_lists: list[list[int]]) -> list[int]:
    """Round-robin merge shard winners while preserving uniqueness and intra-shard order."""
    ordered: list[int] = []
    seen: set[int] = set()
    max_len = max((len(winners) for winners in shard_winner_lists), default=0)
    for rank in range(max_len):
        for winners in shard_winner_lists:
            if rank < len(winners):
                idx = winners[rank]
                if idx not in seen:
                    seen.add(idx)
                    ordered.append(idx)
    return ordered


def query_needs_deep_stage2(query: str) -> bool:
    """Return True when the query carries temporal, causal, negation, or state cues."""
    return bool(_DEEP_STAGE2_RE.search(query or ""))


def combine_cascade_scores(
    count: int,
    stage1_ordered: list[int],
    stage2_surviving_scores: list[float],
    funnel_top_k: int,
    *,
    hard_prune: bool,
    surviving_indices: Sequence[int] | None = None,
) -> list[float]:
    """Map Stage-2 kept [0.25, 1.0], Stage-1 tail [0.0/0.05, 0.20], and pruned [0.0] to input order."""
    if count <= 0:
        return []
    if surviving_indices is None:
        surviving = stage1_ordered[:funnel_top_k]
        tail = stage1_ordered[funnel_top_k:]
    else:
        surviving = list(surviving_indices)
        surviving_set = set(surviving)
        tail = [orig_idx for orig_idx in stage1_ordered if orig_idx not in surviving_set]

    scores_out = [0.0] * count
    kept_positions = [pos for pos, s in enumerate(stage2_surviving_scores) if not (hard_prune and s <= 0.0)]
    kept_sorted = sorted(kept_positions, key=lambda pos: stage2_surviving_scores[pos], reverse=True)
    if len(kept_sorted) == 1:
        scores_out[surviving[kept_sorted[0]]] = 1.0
    elif len(kept_sorted) > 1:
        denom = len(kept_sorted) - 1
        for rank, pos in enumerate(kept_sorted):
            scores_out[surviving[pos]] = 1.0 - (0.75 * rank / denom)

    if tail:
        tail_lo = 0.05 if hard_prune else 0.0
        tail_hi = 0.20
        if len(tail) == 1:
            scores_out[tail[0]] = tail_hi
        else:
            denom = len(tail) - 1
            for rank, orig_idx in enumerate(tail):
                scores_out[orig_idx] = tail_lo if rank == denom else tail_hi - ((tail_hi - tail_lo) * rank / denom)

    return scores_out


def _meta_recency_signal(meta: RerankCandidateMeta | None, now: datetime) -> float:
    """Estimate normalized freshness [0.1, 1.0] (0.5 neutral when undated) from candidate metadata."""
    if meta is None:
        return 0.5
    anchor = meta.occurred_start or meta.occurred_end or meta.mentioned_at
    if anchor is None:
        return 0.5
    anchor_utc = anchor.replace(tzinfo=timezone.utc) if anchor.tzinfo is None else anchor
    days_ago = max(0.0, (now - anchor_utc).total_seconds() / 86400.0)
    return max(0.1, min(1.0, 1.0 - (days_ago / 365.0)))


def compute_tie_aware_stage1_order(
    stage1_scores: Sequence[float],
    metas: Sequence[RerankCandidateMeta] | None = None,
    *,
    rrf_weight: float = 0.0,
    recency_weight: float = 0.0,
    now: datetime | None = None,
) -> list[int]:
    """Order candidate indices by Stage-1 score blended with normalized RRF and recency."""
    count = len(stage1_scores)
    if count <= 1:
        return list(range(count))

    rw = max(0.0, float(rrf_weight))
    tw = max(0.0, float(recency_weight))
    if rw <= 0.0 and tw <= 0.0:
        return sorted(range(count), key=lambda pos: float(stage1_scores[pos]), reverse=True)

    sw = max(0.0, 1.0 - rw - tw)
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    denom = max(1, count - 1)
    keyed: list[tuple[float, float, float, int]] = []
    for pos in range(count):
        s1 = float(stage1_scores[pos])
        meta = metas[pos] if metas is not None and pos < len(metas) else None
        raw_rrf = meta.rrf_rank if (meta is not None and meta.rrf_rank is not None and meta.rrf_rank > 0) else (pos + 1)
        rrf_norm = max(0.0, min(1.0, 1.0 - ((raw_rrf - 1) / denom)))
        recency = _meta_recency_signal(meta, ref_now) if tw > 0.0 else 0.5
        blended = (sw * s1) + (rw * rrf_norm) + (tw * recency)
        keyed.append((blended, s1, rrf_norm, -pos))

    keyed.sort(reverse=True)
    return [-item[3] for item in keyed]


def select_funnel_slice(
    ordered_indices: Sequence[int],
    stage1_scores: Sequence[float],
    funnel_top_k: int,
    *,
    adaptive_tie_cap: int = 0,
    tie_eps: float = 1e-6,
) -> list[int]:
    """Slice top-k funnel candidates, optionally expanding through Stage-1 boundary ties."""
    total = len(ordered_indices)
    k = min(total, max(1, int(funnel_top_k)))
    cap = min(total, int(adaptive_tie_cap))
    if cap > k and k < total:
        boundary_score = float(stage1_scores[ordered_indices[k - 1]])
        while k < cap and abs(float(stage1_scores[ordered_indices[k]]) - boundary_score) <= tie_eps:
            k += 1
    return list(ordered_indices[:k])


def _extract_arm_rank(
    idx: int,
    meta: RerankCandidateMeta | None,
    source_ranks: Mapping[str, int] | None,
    *,
    rank_key: str,
    channel_prefix: str,
) -> int | None:
    if source_ranks is not None:
        raw = source_ranks.get(rank_key)
        if isinstance(raw, int) and raw > 0:
            return raw
    if meta is not None:
        for entry in meta.channels:
            if entry.startswith(channel_prefix):
                try:
                    return int(entry[len(channel_prefix) :])
                except ValueError:
                    continue
    return None


def select_diverse_funnel_slice(
    query: str,
    docs: Sequence[str],
    ordered_indices: Sequence[int],
    stage1_scores: Sequence[float],
    metas: Sequence[RerankCandidateMeta] | None = None,
    *,
    funnel_top_k: int = 36,
    adaptive_tie_cap: int = 48,
    tie_eps: float = 1e-6,
    extra_diverse_slots: int = 4,
    min_extra_s1: float = 0.25,
    place_extras_at_end: bool = True,
    source_ranks_list: Sequence[Mapping[str, int]] | None = None,
) -> list[int]:
    """Build a chunk-deduped core slice plus submodular xQuAD and multi-arm unseen-doc extras."""
    total = len(ordered_indices)
    if total == 0:
        return []

    target_k = min(total, max(1, int(funnel_top_k)))
    cap = min(total, max(target_k, int(adaptive_tie_cap))) if adaptive_tie_cap > 0 else target_k

    def _meta_at(idx: int) -> RerankCandidateMeta | None:
        return metas[idx] if (metas is not None and 0 <= idx < len(metas)) else None

    # Pass 1: chunk-deduped core slice (never drops distinct sections of the same doc).
    deduped_pool: list[int] = []
    deferred_dup_chunks: list[int] = []
    seen_chunks: set[str] = set()
    for idx in ordered_indices:
        meta = _meta_at(idx)
        chunk_id = meta.chunk_id if meta is not None else None
        if chunk_id and chunk_id in seen_chunks:
            deferred_dup_chunks.append(idx)
            continue
        deduped_pool.append(idx)
        if chunk_id:
            seen_chunks.add(chunk_id)

    if len(deduped_pool) < target_k:
        deduped_pool.extend(deferred_dup_chunks[: target_k - len(deduped_pool)])

    core_count = min(len(deduped_pool), target_k)
    if cap > core_count and core_count < len(deduped_pool):
        boundary = float(stage1_scores[deduped_pool[core_count - 1]])
        while core_count < min(len(deduped_pool), cap) and (
            abs(float(stage1_scores[deduped_pool[core_count]]) - boundary) <= tie_eps
        ):
            core_count += 1
    core_slice = deduped_pool[:core_count]

    if extra_diverse_slots <= 0 or len(core_slice) >= total:
        return core_slice

    # Pass 2: select up to extra_diverse_slots unseen-doc candidates via xQuAD + multi-arm heads.
    chosen_set = set(core_slice)
    seen_docs: set[str] = set()
    for idx in core_slice:
        meta = _meta_at(idx)
        if meta is not None and meta.normalized_doc:
            seen_docs.add(meta.normalized_doc)

    q_toks = list(dict.fromkeys(tokenize_terms(query)))
    q_set = set(q_toks)
    cand_toks: list[set[str]] = []
    df: Counter[str] = Counter()
    for idx in range(len(docs)):
        meta = _meta_at(idx)
        doc_hint = meta.normalized_doc if (meta is not None and meta.normalized_doc) else ""
        toks = set(tokenize_terms(f"{docs[idx]} {doc_hint}"))
        cand_toks.append(toks)
        for tok in q_set & toks:
            df[tok] += 1
    n_pool = max(1, len(docs))
    q_idf = {tok: math.log((n_pool + 1.0) / (df[tok] + 1.0)) + 0.5 for tok in q_toks}

    term_cov: Counter[str] = Counter()
    for idx in core_slice:
        for tok in cand_toks[idx] & q_set:
            term_cov[tok] += 1

    extras: list[int] = []
    xquad_quota = max(1, extra_diverse_slots - (extra_diverse_slots // 2))
    arm_quota = extra_diverse_slots - xquad_quota

    def _can_pick_extra(idx: int) -> bool:
        if idx in chosen_set or float(stage1_scores[idx]) < min_extra_s1:
            return False
        meta = _meta_at(idx)
        if meta is not None and meta.normalized_doc and meta.normalized_doc in seen_docs:
            return False
        return True

    def _mark_extra(idx: int) -> None:
        extras.append(idx)
        chosen_set.add(idx)
        meta = _meta_at(idx)
        if meta is not None and meta.normalized_doc:
            seen_docs.add(meta.normalized_doc)
        for tok in cand_toks[idx] & q_set:
            term_cov[tok] += 1

    # 2a. Greedy submodular xQuAD marginal query-term coverage.
    if q_set:
        for _ in range(xquad_quota):
            best_idx: int | None = None
            best_score = 0.0
            for idx in ordered_indices:
                if not _can_pick_extra(idx):
                    continue
                gain = sum(q_idf[tok] / (1.0 + term_cov[tok]) for tok in (cand_toks[idx] & q_set))
                if gain <= 0.0:
                    continue
                score = gain * (0.25 + 0.75 * max(0.0, float(stage1_scores[idx])))
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is None:
                break
            _mark_extra(best_idx)

    # 2b. Round-robin multi-arm head protection (RRF, Graph, Semantic, BM25).
    def _sr_at(idx: int) -> Mapping[str, int] | None:
        return source_ranks_list[idx] if (source_ranks_list is not None and 0 <= idx < len(source_ranks_list)) else None

    rrf_queue = sorted(
        ordered_indices,
        key=lambda idx: (
            m.rrf_rank
            if ((m := _meta_at(idx)) is not None and m.rrf_rank is not None and m.rrf_rank > 0)
            else total + idx
        ),
    )
    arm_queues = [rrf_queue]
    for rank_key, prefix in (
        ("graph_rank", "graph#"),
        ("semantic_rank", "sem#"),
        ("bm25_rank", "bm25#"),
    ):
        ranked_with_pos: list[tuple[int, int]] = []
        for idx in ordered_indices:
            r = _extract_arm_rank(idx, _meta_at(idx), _sr_at(idx), rank_key=rank_key, channel_prefix=prefix)
            if r is not None:
                ranked_with_pos.append((r, idx))
        if ranked_with_pos:
            ranked_with_pos.sort()
            arm_queues.append([idx for _, idx in ranked_with_pos])

    ptrs = [0] * len(arm_queues)
    while len(extras) < extra_diverse_slots and len(extras) < xquad_quota + arm_quota:
        progressed = False
        for q_pos, queue in enumerate(arm_queues):
            if len(extras) >= extra_diverse_slots:
                break
            while ptrs[q_pos] < len(queue):
                cand_idx = queue[ptrs[q_pos]]
                ptrs[q_pos] += 1
                if not _can_pick_extra(cand_idx):
                    continue
                _mark_extra(cand_idx)
                progressed = True
                break
        if not progressed:
            break

    # Backfill remaining extra slots from either multi-arm or Stage-1 unseen docs if needed.
    if len(extras) < extra_diverse_slots:
        for idx in ordered_indices:
            if len(extras) >= extra_diverse_slots:
                break
            if _can_pick_extra(idx):
                _mark_extra(idx)

    if not extras:
        return core_slice
    if place_extras_at_end:
        return [*core_slice, *extras]
    return [*extras, *core_slice]


def compute_adaptive_window_budgets(
    surviving_indices: Sequence[int],
    stage1_scores: Sequence[float],
    metas: Sequence[RerankCandidateMeta] | None = None,
    *,
    total_char_budget: int = 18000,
    high_chars: int = 900,
    mid_chars: int = 500,
    low_chars: int = 250,
) -> list[int]:
    """Allocate per-candidate raw excerpt character budgets via sibling density and confidence."""
    if not surviving_indices:
        return []

    doc_counts: dict[str, int] = {}
    if metas is not None:
        for idx in surviving_indices:
            if 0 <= idx < len(metas):
                doc_key = metas[idx].normalized_doc or metas[idx].document_id
                if doc_key:
                    doc_counts[doc_key] = doc_counts.get(doc_key, 0) + 1

    raw_budgets: list[int] = []
    for pos, idx in enumerate(surviving_indices):
        s1 = float(stage1_scores[idx]) if 0 <= idx < len(stage1_scores) else 0.0
        meta = metas[idx] if (metas is not None and 0 <= idx < len(metas)) else None
        doc_key = (meta.normalized_doc or meta.document_id) if meta is not None else None
        siblings = doc_counts.get(doc_key, 1) if doc_key else 1
        rrf_rank = meta.rrf_rank if (meta is not None and meta.rrf_rank is not None) else (idx + 1)

        if s1 >= 0.85 or siblings >= 2:
            raw_budgets.append(high_chars)
        elif s1 >= 0.40 or (rrf_rank <= 15 and s1 >= 0.25):
            raw_budgets.append(mid_chars)
        else:
            raw_budgets.append(low_chars)

    excess = sum(raw_budgets) - max(len(raw_budgets) * low_chars, int(total_char_budget))
    if excess > 0:
        for pos in range(len(raw_budgets) - 1, -1, -1):
            if excess <= 0:
                break
            reducible = raw_budgets[pos] - low_chars
            if reducible > 0:
                cut = min(reducible, excess)
                raw_budgets[pos] -= cut
                excess -= cut

    return raw_budgets


def score_set_coverage_selection(
    selected_entries: Sequence[tuple[str, Sequence[int]]],
    all_ids: Sequence[str],
    *,
    superseded_ids: set[str] | None = None,
    spam_ids: set[str] | None = None,
    no_relevant_evidence: bool = False,
    prune_superseded: bool = False,
) -> tuple[list[float], bool]:
    """Convert SetR sub-need selections into a complementary-first score vector.

    Returns ``(scores, abstained)``. When ``no_relevant_evidence`` is True and no valid
    items were selected, returns all zeros with ``abstained=True``.
    """
    sup = superseded_ids or set()
    spam = spam_ids or set()
    allowed = set(all_ids)

    clean_entries: list[tuple[str, list[int]]] = []
    seen_sel: set[str] = set()
    for cid, covers in selected_entries:
        if cid not in allowed or cid in seen_sel or cid in spam:
            continue
        seen_sel.add(cid)
        clean_entries.append((cid, [int(s) for s in covers if int(s) >= 0]))

    if no_relevant_evidence and not clean_entries:
        return [0.0] * len(all_ids), True

    # Pass 1 (SetR complementary coverage): pick earliest item covering each uncovered slot
    prioritized: list[str] = []
    used: set[str] = set()
    distinct_slots = sorted({slot for _, cov in clean_entries for slot in cov})
    for slot in distinct_slots:
        for cid, cov in clean_entries:
            if cid not in used and slot in cov:
                prioritized.append(cid)
                used.add(cid)
                break

    # Pass 2: remaining selected items in model order
    for cid, _ in clean_entries:
        if cid not in used:
            prioritized.append(cid)
            used.add(cid)

    demoted = sup | spam
    kept_order = [
        *prioritized,
        *(cid for cid in all_ids if cid not in used and cid not in demoted),
    ]
    if not prune_superseded:
        kept_order.extend(cid for cid in all_ids if cid in sup and cid not in used)

    if prune_superseded:
        denom = max(1, len(kept_order) - 1)
        scores_by_id = {
            cid: (1.0 if len(kept_order) == 1 else 1.0 - (0.95 * rank / denom)) for rank, cid in enumerate(kept_order)
        }
        for cid in demoted:
            if cid not in used:
                scores_by_id[cid] = 0.0
    else:
        full_order = [
            *kept_order,
            *(cid for cid in all_ids if cid in spam and cid not in used),
        ]
        denom = max(1, len(full_order) - 1)
        scores_by_id = {cid: 1.0 - (rank / denom) for rank, cid in enumerate(full_order)}

    return [scores_by_id.get(cid, 0.0) for cid in all_ids], False


class CascadingCrossEncoder(CrossEncoderModel):
    """Two-speed reranking funnel: fast Stage-1 scorer (e.g. jev-1.14) -> Stage-2 LLM."""

    def __init__(
        self,
        stage1: CrossEncoderModel,
        stage2: CrossEncoderModel,
        *,
        funnel_top_k: int = 64,
        skip_margin: float = 0.0,
        tie_break_rrf_weight: float = 0.0,
        tie_break_recency_weight: float = 0.0,
        adaptive_tie_cap: int = 0,
        extra_diverse_slots: int = 0,
        min_extra_s1: float = 0.25,
        place_extras_at_end: bool = True,
        stage2_doc_transformer: Callable[[str, list[int], list[str], list[float]], list[str]] | None = None,
        stage1_slice_hook: (Callable[[str, list[int], list[int], list[str], list[float]], list[int]] | None) = None,
    ) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.funnel_top_k = max(1, int(funnel_top_k))
        self.skip_margin = max(0.0, float(skip_margin))
        self.tie_break_rrf_weight = max(0.0, float(tie_break_rrf_weight))
        self.tie_break_recency_weight = max(0.0, float(tie_break_recency_weight))
        self.adaptive_tie_cap = max(0, int(adaptive_tie_cap))
        self.extra_diverse_slots = max(0, int(extra_diverse_slots))
        self.min_extra_s1 = float(min_extra_s1)
        self.place_extras_at_end = bool(place_extras_at_end)
        self.stage2_doc_transformer = stage2_doc_transformer
        self.stage1_slice_hook = stage1_slice_hook
        self.last_surviving_counts: list[int] = []

    @property
    def provider_name(self) -> str:
        return self.stage2.provider_name

    @property
    def prunes_candidates(self) -> bool:
        return self.stage2.prunes_candidates

    async def initialize(self) -> None:
        await self.stage1.initialize()
        await self.stage2.initialize()

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []

        groups: dict[str, list[int]] = {}
        for index, (query, _doc) in enumerate(pairs):
            groups.setdefault(query, []).append(index)

        out_scores: list[float] = [0.0] * len(pairs)
        self.last_surviving_counts = []
        hard_prune = bool(self.prunes_candidates)
        all_metas = rerank_candidate_metadata.get()
        metas_aligned = all_metas is not None and len(all_metas) == len(pairs)

        for query, group_indices in groups.items():
            count = len(group_indices)
            group_pairs = [pairs[i] for i in group_indices]
            group_metas = [all_metas[i] for i in group_indices] if metas_aligned else None

            if count <= self.funnel_top_k:
                transformed_docs = (
                    self.stage2_doc_transformer(
                        query,
                        list(range(count)),
                        [doc for _, doc in group_pairs],
                        [1.0] * count,
                    )
                    if self.stage2_doc_transformer is not None
                    else [doc for _, doc in group_pairs]
                )
                sub_pairs = [(query, doc) for doc in transformed_docs]
                self.last_surviving_counts.append(count)
                sub_token = rerank_candidate_metadata.set(group_metas) if group_metas is not None else None
                try:
                    s2 = await self.stage2.predict(sub_pairs)
                finally:
                    if sub_token is not None:
                        rerank_candidate_metadata.reset(sub_token)
                for slot, score in zip(group_indices, s2, strict=True):
                    out_scores[slot] = float(score)
                continue

            try:
                stage1_scores = await self.stage1.predict(group_pairs)
                if len(stage1_scores) != count:
                    raise RuntimeError(f"stage1 returned {len(stage1_scores)} scores for {count} pairs")
                ordered = compute_tie_aware_stage1_order(
                    stage1_scores,
                    group_metas,
                    rrf_weight=self.tie_break_rrf_weight,
                    recency_weight=self.tie_break_recency_weight,
                )
            except Exception as exc:
                if not getattr(self.stage2, "fallback_on_error", True):
                    raise
                logger.warning(
                    "Reranker cascade: Stage-1 %s failed (%s), falling back to fusion order for Stage-2 slice",
                    self.stage1.provider_name,
                    type(exc).__name__,
                )
                stage1_scores = [1.0 - (rank / max(1, count - 1)) for rank in range(count)]
                ordered = list(range(count))

            # Optional AutoThink fast-skip when Stage-1 shows clear top separation on simple queries.
            if self.skip_margin > 0.0 and not query_needs_deep_stage2(query):
                sorted_s1 = [float(stage1_scores[pos]) for pos in ordered]
                tenth = sorted_s1[min(9, count - 1)]
                if sorted_s1[0] >= 0.85 and (sorted_s1[0] - tenth) >= self.skip_margin:
                    for slot, score in zip(group_indices, stage1_scores, strict=True):
                        out_scores[slot] = max(0.05, float(score)) if hard_prune else float(score)
                    continue

            if self.extra_diverse_slots > 0:
                surviving = select_diverse_funnel_slice(
                    query,
                    [doc for _, doc in group_pairs],
                    ordered,
                    stage1_scores,
                    group_metas,
                    funnel_top_k=self.funnel_top_k,
                    adaptive_tie_cap=self.adaptive_tie_cap,
                    extra_diverse_slots=self.extra_diverse_slots,
                    min_extra_s1=self.min_extra_s1,
                    place_extras_at_end=self.place_extras_at_end,
                )
            else:
                surviving = select_funnel_slice(
                    ordered,
                    stage1_scores,
                    self.funnel_top_k,
                    adaptive_tie_cap=self.adaptive_tie_cap,
                )
            if self.stage1_slice_hook is not None:
                surviving = list(
                    self.stage1_slice_hook(
                        query,
                        list(surviving),
                        ordered,
                        [doc for _, doc in group_pairs],
                        [float(s) for s in stage1_scores],
                    )
                )
            eff_top_k = len(surviving)
            self.last_surviving_counts.append(eff_top_k)

            surviving_docs = [group_pairs[pos][1] for pos in surviving]
            if self.stage2_doc_transformer is not None:
                surviving_docs = self.stage2_doc_transformer(
                    query,
                    surviving,
                    surviving_docs,
                    [float(s) for s in stage1_scores],
                )
            surviving_pairs = [(query, doc) for doc in surviving_docs]
            sub_token = (
                rerank_candidate_metadata.set([group_metas[pos] for pos in surviving])
                if group_metas is not None
                else None
            )
            try:
                stage2_scores = await self.stage2.predict(surviving_pairs)
            finally:
                if sub_token is not None:
                    rerank_candidate_metadata.reset(sub_token)

            combined = combine_cascade_scores(
                count,
                ordered,
                [float(s) for s in stage2_scores],
                eff_top_k,
                hard_prune=hard_prune,
                surviving_indices=surviving,
            )
            for slot, score in zip(group_indices, combined, strict=True):
                out_scores[slot] = score

        return out_scores
