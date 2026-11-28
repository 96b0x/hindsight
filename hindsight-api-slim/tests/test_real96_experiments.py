"""Unit tests for the real96 retrieval/reranking prototypes (Exp 1-3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.cross_encoder import (
    CrossEncoderModel,
    LLMMultiCriteriaCrossEncoder,
    _LLMSetCoverageResponse,
    _SetRItem,
)
from hindsight_api.engine.response_models import LLMCallResult, TokenUsage
from hindsight_api.engine.search.eka_hop2 import (
    build_probe_digest,
    merge_hop2_candidates,
    parse_eka_plan,
    plan_hop2_queries,
)
from hindsight_api.engine.search.rerank_metadata import RerankCandidateMeta, rerank_candidate_metadata
from hindsight_api.engine.search.rerank_strategies import (
    CascadingCrossEncoder,
    compute_adaptive_window_budgets,
    compute_tie_aware_stage1_order,
    score_set_coverage_selection,
    select_funnel_slice,
)


class _FakeEncoder(CrossEncoderModel):
    def __init__(self, scores_fn, *, name: str = "fake", prunes: bool = False):
        self._scores_fn = scores_fn
        self._name = name
        self._prunes = prunes
        self.seen_docs: list[str] = []

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def prunes_candidates(self) -> bool:
        return self._prunes

    async def initialize(self) -> None:
        return None

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.seen_docs = [doc for _, doc in pairs]
        return self._scores_fn(pairs)


def test_tie_aware_stage1_order_and_adaptive_cap():
    now = datetime(2026, 11, 28, tzinfo=timezone.utc)
    # Candidate 2 and Candidate 4 tie with score 0.5, but Candidate 4 has better RRF and fresher date.
    s1 = [1.0, 0.5, 0.5, 0.5, 0.5]
    metas = [
        RerankCandidateMeta(rrf_rank=5, occurred_start=now - timedelta(days=200)),
        RerankCandidateMeta(rrf_rank=12, occurred_start=now - timedelta(days=300)),
        RerankCandidateMeta(rrf_rank=8, occurred_start=now - timedelta(days=120)),
        RerankCandidateMeta(rrf_rank=20, occurred_start=now - timedelta(days=350)),
        RerankCandidateMeta(rrf_rank=1, occurred_start=now - timedelta(days=2)),
    ]
    ordered = compute_tie_aware_stage1_order(s1, metas, rrf_weight=0.20, recency_weight=0.10, now=now)
    assert ordered[0] == 0
    assert ordered[1] == 4  # RRF#1 + 2d old beats RRF#8/#12/#20
    assert ordered[-1] == 3

    # Adaptive boundary tie expansion up to cap=4 even when funnel_top_k=2
    sliced = select_funnel_slice(ordered, s1, funnel_top_k=2, adaptive_tie_cap=4)
    assert sliced == ordered[:4]


@pytest.mark.asyncio
async def test_cascading_cross_encoder_applies_tie_break_and_doc_transformer():
    now = datetime(2026, 11, 28, tzinfo=timezone.utc)
    # 6 candidates, all Stage-1 scores tie except 0; funnel_top_k=2 expands to cap=3
    stage1 = _FakeEncoder(lambda pairs: [0.9 if i == 0 else 0.5 for i in range(len(pairs))])
    stage2 = _FakeEncoder(lambda pairs: [1.0 - (0.1 * i) for i in range(len(pairs))], name="llm-multicriteria")
    transformed_calls: list[list[int]] = []

    def transformer(query: str, surviving: list[int], docs: list[str], s1: list[float]) -> list[str]:
        transformed_calls.append(list(surviving))
        return [f"[RAW:{idx}] {d}" for idx, d in zip(surviving, docs, strict=True)]

    cascade = CascadingCrossEncoder(
        stage1,
        stage2,
        funnel_top_k=2,
        adaptive_tie_cap=3,
        tie_break_rrf_weight=0.20,
        tie_break_recency_weight=0.10,
        stage2_doc_transformer=transformer,
    )
    metas = [
        RerankCandidateMeta(rrf_rank=10, occurred_start=now - timedelta(days=90)),
        RerankCandidateMeta(rrf_rank=30, occurred_start=now - timedelta(days=300)),
        RerankCandidateMeta(rrf_rank=1, occurred_start=now - timedelta(days=1)),
        RerankCandidateMeta(rrf_rank=40, occurred_start=now - timedelta(days=200)),
        RerankCandidateMeta(rrf_rank=2, occurred_start=now - timedelta(days=5)),
        RerankCandidateMeta(rrf_rank=50, occurred_start=now - timedelta(days=360)),
    ]
    token = rerank_candidate_metadata.set(metas)
    try:
        scores = await cascade.predict([("q", f"fact-{i}") for i in range(6)])
    finally:
        rerank_candidate_metadata.reset(token)

    assert cascade.last_surviving_counts == [3]
    # idx 0 (0.9) first, then idx 2 (RRF#1), then idx 4 (RRF#2)
    assert transformed_calls == [[0, 2, 4]]
    assert stage2.seen_docs == ["[RAW:0] fact-0", "[RAW:2] fact-2", "[RAW:4] fact-4"]
    assert scores[0] > scores[2] > scores[4] > scores[1]


def test_compute_adaptive_window_budgets_sibling_expansion_and_cap():
    surviving = [0, 1, 2, 3]
    s1 = [0.95, 0.50, 0.50, 0.20]
    metas = [
        RerankCandidateMeta(normalized_doc="topics/a.md", rrf_rank=1),
        RerankCandidateMeta(normalized_doc="topics/b.md", rrf_rank=3),
        RerankCandidateMeta(normalized_doc="topics/b.md", rrf_rank=18),
        RerankCandidateMeta(normalized_doc="topics/c.md", rrf_rank=40),
    ]
    budgets = compute_adaptive_window_budgets(
        surviving,
        s1,
        metas,
        total_char_budget=3000,
        high_chars=900,
        mid_chars=500,
        low_chars=250,
    )
    assert budgets[0] == 900  # high s1 >= 0.85
    assert budgets[1] == 900  # sibling doc topics/b.md appears twice
    assert budgets[2] == 900
    assert budgets[3] == 250
    assert sum(budgets) <= 3000


def test_score_set_coverage_selection_prioritizes_distinct_slots_and_abstains():
    all_ids = ["m0", "m1", "m2", "m3", "m4"]
    # m0 and m1 cover slot 0 only; m2 covers slot 1; m3 superseded.
    scores, abstained = score_set_coverage_selection(
        [("m0", [0]), ("m1", [0]), ("m2", [1])],
        all_ids,
        superseded_ids={"m3"},
        prune_superseded=True,
    )
    assert abstained is False
    # m0 (first slot 0) and m2 (first slot 1) must both outrank redundant m1 (second slot 0)
    assert scores[0] > scores[2] > scores[1] > scores[4] > scores[3]
    assert scores[3] == 0.0

    abs_scores, abs_flag = score_set_coverage_selection(
        [],
        all_ids,
        no_relevant_evidence=True,
        prune_superseded=True,
    )
    assert abs_flag is True
    assert abs_scores == [0.0] * 5


@pytest.mark.asyncio
async def test_llm_multicriteria_set_coverage_mode():
    encoder = LLMMultiCriteriaCrossEncoder(
        api_key="test",
        selection_mode="set_coverage",
        prune_superseded=True,
        max_per_document=0,
    )
    await encoder.initialize()
    assert encoder._client is not None
    encoder._client.call = AsyncMock(  # type: ignore[method-assign]
        return_value=LLMCallResult(
            content=_LLMSetCoverageResponse(
                sub_needs=["need A", "need B"],
                selected=[
                    _SetRItem(id="m1", covers=[0]),
                    _SetRItem(id="m3", covers=[0]),
                    _SetRItem(id="m2", covers=[1]),
                ],
                superseded_ids=["m0"],
                no_relevant_evidence=False,
            ),
            usage=TokenUsage(input_tokens=100, output_tokens=30),
        )
    )
    scores = await encoder.predict([("What is the current config?", d) for d in ("d0", "d1", "d2", "d3")])
    assert scores[1] > scores[2] > scores[3] > scores[0]
    assert scores[0] == 0.0


@pytest.mark.asyncio
async def test_eka_probe_plan_and_merge():
    cands = [
        {
            "id": f"id-{i}",
            "text": f"Doc summary {i} mentioning Project Orion",
            "metadata": {"hermes_relative_path": f"topics/doc{i}.md"},
        }
        for i in range(1, 70)
    ]
    digest = build_probe_digest(cands, top_k=5, max_chars_per_item=80)
    assert "#1" in digest and "Project Orion" in digest

    # Malformed fallback safely yields sufficient=True
    assert parse_eka_plan("not-json").sufficient is True

    mock_client = SimpleNamespace(
        call=AsyncMock(
            return_value=LLMCallResult(
                content={
                    "sufficient": False,
                    "missing": "Deployment checklist",
                    "followup_queries": ["Project Orion deployment checklist", "Project Orion deployment checklist"],
                },
                usage=TokenUsage(input_tokens=80, output_tokens=20),
            )
        )
    )
    plan, usage = await plan_hop2_queries("How to deploy Orion?", digest, mock_client)
    assert plan.sufficient is False
    assert plan.followup_queries == ("Project Orion deployment checklist",)
    assert usage["input_tokens"] == 80

    hop2 = [
        {"id": "id-1", "text": "dup"},
        {"id": "hop2-new-1", "text": "Checklist details"},
        {"id": "hop2-new-2", "text": "Rollback rule"},
    ]
    merged, stats = merge_hop2_candidates(cands[:65], [hop2], max_pool=66, max_hop2_inject=5)
    assert len(merged) == 66
    assert stats["hop2_added"] == 2
    assert any(c["id"] == "hop2-new-1" and "hop2_1" in c["source_ranks"] for c in merged)
