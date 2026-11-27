"""Pure-strategy helpers and two-speed cascading wrapper for listwise reranking (Phases 2–4)."""

from __future__ import annotations

import logging
import math
import re
from typing import Literal

from ..cross_encoder import CrossEncoderModel
from .rerank_metadata import rerank_candidate_metadata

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
) -> list[float]:
    """Map Stage-2 kept [0.25, 1.0], Stage-1 tail [0.0/0.05, 0.20], and pruned [0.0] to input order."""
    if count <= 0:
        return []
    surviving = stage1_ordered[:funnel_top_k]
    tail = stage1_ordered[funnel_top_k:]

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


class CascadingCrossEncoder(CrossEncoderModel):
    """Two-speed reranking funnel: fast Stage-1 scorer (e.g. jev-1.14) -> Stage-2 LLM."""

    def __init__(
        self,
        stage1: CrossEncoderModel,
        stage2: CrossEncoderModel,
        *,
        funnel_top_k: int = 64,
        skip_margin: float = 0.0,
    ) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.funnel_top_k = max(1, int(funnel_top_k))
        self.skip_margin = max(0.0, float(skip_margin))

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
        hard_prune = bool(self.prunes_candidates)
        all_metas = rerank_candidate_metadata.get()
        metas_aligned = all_metas is not None and len(all_metas) == len(pairs)

        for query, group_indices in groups.items():
            count = len(group_indices)
            group_pairs = [pairs[i] for i in group_indices]

            if count <= self.funnel_top_k:
                sub_token = (
                    rerank_candidate_metadata.set([all_metas[i] for i in group_indices]) if metas_aligned else None
                )
                try:
                    s2 = await self.stage2.predict(group_pairs)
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
                ordered = sorted(range(count), key=lambda pos: stage1_scores[pos], reverse=True)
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

            surviving = ordered[: self.funnel_top_k]
            surviving_pairs = [group_pairs[pos] for pos in surviving]
            sub_token = (
                rerank_candidate_metadata.set([all_metas[group_indices[pos]] for pos in surviving])
                if metas_aligned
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
                self.funnel_top_k,
                hard_prune=hard_prune,
            )
            for slot, score in zip(group_indices, combined, strict=True):
                out_scores[slot] = score

        return out_scores
