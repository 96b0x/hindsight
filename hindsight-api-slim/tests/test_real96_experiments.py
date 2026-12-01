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


def test_chunk_window_extraction_section_selection_and_stitching():
    from hindsight_api.engine.search.chunk_window import (
        extract_query_centered_window,
        select_best_section_index,
        stitch_adjacent_chunk_window,
        tokenize_terms,
    )

    q_terms = set(tokenize_terms("What backoff cap does webhook dispatcher use?"))
    filler = "General architecture overview without specific retry config details. " * 14
    target = "Webhook dispatcher uses exponential backoff capped at 320 seconds before dead-lettering."
    tail = " Monitoring metrics emitted per queue." * 6
    text = f"{filler}\n{target}\n{tail}"

    win = extract_query_centered_window(text, q_terms, max_chars=240)
    assert "320 seconds" in win
    assert len(win) <= 240

    from hindsight_api.engine.search.chunk_window import extract_head_and_query_window

    dated = "2026-10-14 Gateway Spec\n" + filler + "\n" + target + "\n" + tail
    head_win = extract_head_and_query_window(dated, q_terms, head_chars=80, max_chars=240)
    assert head_win.startswith("2026-10-14 Gateway Spec")
    assert "320 seconds" in head_win
    assert len(head_win) <= 240

    sections = [
        ("Intro", "Webhook service overview and general lifecycle notes."),
        ("Retry Policy", "Webhook dispatcher retry backoff cap is 320 seconds across three workers."),
    ]
    best_idx = select_best_section_index(q_terms, set(), sections)
    assert best_idx == 1

    unrelated = "Unrelated UI theme settings and font size choices."
    stitched_next = "Backoff cap rises to 320 seconds on HTTP 429 webhook responses."
    assert stitch_adjacent_chunk_window("Base chunk", unrelated, None, q_terms, neighbor_char_cap=120) == "Base chunk"
    combined = stitch_adjacent_chunk_window("Base chunk", unrelated, stitched_next, q_terms, neighbor_char_cap=120)
    assert "[Adjacent chunk]" in combined
    assert "320 seconds" in combined


@pytest.mark.asyncio
async def test_diverse_funnel_slice_and_cascading_noncontiguous_alignment():
    # Candidates 0, 1, 2 share chunk-dup / same-doc high S1, while candidate 5 holds a unique facet term
    # from a new doc and candidate 4 is graph#1.
    docs = [
        "alpha config step one",
        "alpha config duplicate chunk",
        "alpha config extra note",
        "beta unrelated topic",
        "zeta graph lead for gateway",
        "gamma webhook jitter cap details",
    ]
    s1 = [0.95, 0.94, 0.70, 0.15, 0.45, 0.40]
    metas = [
        RerankCandidateMeta(normalized_doc="topics/alpha.md", chunk_id="chk-a1", channels=("sem#1",), rrf_rank=1),
        RerankCandidateMeta(normalized_doc="topics/alpha.md", chunk_id="chk-a1", channels=("sem#2",), rrf_rank=2),
        RerankCandidateMeta(normalized_doc="topics/alpha.md", chunk_id="chk-a2", channels=("sem#3",), rrf_rank=3),
        RerankCandidateMeta(normalized_doc="topics/beta.md", chunk_id="chk-b1", channels=("sem#4",), rrf_rank=4),
        RerankCandidateMeta(normalized_doc="topics/zeta.md", chunk_id="chk-z1", channels=("graph#1",), rrf_rank=15),
        RerankCandidateMeta(normalized_doc="topics/gamma.md", chunk_id="chk-g1", channels=("bm25#3",), rrf_rank=12),
    ]

    def stage2_fn(pairs):
        # Always score the last item (newly placed extra) highest to verify index alignment!
        n = len(pairs)
        return [0.3 + 0.1 * i for i in range(n)]

    stage1 = _FakeEncoder(lambda pairs: list(s1))
    stage2 = _FakeEncoder(stage2_fn, name="llm-multicriteria")
    cascade = CascadingCrossEncoder(
        stage1,
        stage2,
        funnel_top_k=2,
        adaptive_tie_cap=2,
        extra_diverse_slots=2,
        min_extra_s1=0.25,
        place_extras_at_end=True,
    )
    token = rerank_candidate_metadata.set(metas)
    try:
        out_scores = await cascade.predict([("webhook jitter cap", d) for d in docs])
    finally:
        rerank_candidate_metadata.reset(token)

    # Candidate 1 (duplicate chk-a1) was skipped; surviving core = [0, 2], extras = [5 (xQuAD), 4 (graph#1 / rrf)].
    assert cascade.last_surviving_counts == [4]
    assert len(out_scores) == len(docs)
    # Candidate 4 was placed last in Stage-2 and received highest Stage-2 score -> must score 1.0 at index 4!
    assert out_scores[4] == pytest.approx(1.0)
    # Duplicate chunk index 1 fell to tail <= 0.20, while unique docs 0, 2, 5 all stayed >= 0.25.
    assert out_scores[0] >= 0.25 and out_scores[2] >= 0.25 and out_scores[5] >= 0.25
    assert out_scores[1] <= 0.20


def test_classify_query_intent_preserves_head_and_full_conservatively():
    from hindsight_api.engine.search.rerank_strategies import classify_query_intent

    assert classify_query_intent("What is my current editor status?") == "head"
    assert classify_query_intent("What port does Redis bind on?") == "full"
    assert classify_query_intent("Why did we migrate away from Postgres?") == "full"
    assert classify_query_intent("History of API gateway versions") == "full"


@pytest.mark.asyncio
async def test_llm_multicriteria_allow_abstention_bit():
    from hindsight_api.engine.cross_encoder import _LLMRerankingResponse

    encoder = LLMMultiCriteriaCrossEncoder(
        api_key="test",
        prune_superseded=True,
        allow_abstention=True,
        max_per_document=0,
    )
    await encoder.initialize()
    assert encoder._client is not None

    encoder._client.call = AsyncMock(  # type: ignore[method-assign]
        return_value=LLMCallResult(
            content=_LLMRerankingResponse(ranked=[], superseded_ids=[], spam_ids=[], no_relevant_evidence=True),
            usage=TokenUsage(input_tokens=60, output_tokens=12),
        )
    )
    abs_scores = await encoder.predict([("absent question?", d) for d in ("d0", "d1", "d2")])
    assert abs_scores == [0.0, 0.0, 0.0]

    encoder._client.call = AsyncMock(  # type: ignore[method-assign]
        return_value=LLMCallResult(
            content=_LLMRerankingResponse(
                ranked=["m2", "m0"], superseded_ids=[], spam_ids=[], no_relevant_evidence=False
            ),
            usage=TokenUsage(input_tokens=60, output_tokens=15),
        )
    )
    pos_scores = await encoder.predict([("real question?", d) for d in ("d0", "d1", "d2")])
    assert pos_scores[2] > pos_scores[0] > pos_scores[1] > 0.0


def test_create_cross_encoder_accepts_local_stage1_funnel_providers(monkeypatch):
    from hindsight_api.engine.cross_encoder import (
        FlashRankCrossEncoder,
        JinaMLXCrossEncoder,
        OnnxCrossEncoder,
        create_cross_encoder_from_env,
    )

    base_env = {
        "HINDSIGHT_API_OPENROUTER_API_KEY": "shared-key",
        "HINDSIGHT_API_RERANKER_PROVIDER": "llm-multicriteria",
    }
    for provider_name, expected_cls in (
        ("jina-mlx", JinaMLXCrossEncoder),
        ("onnx", OnnxCrossEncoder),
        ("flashrank", FlashRankCrossEncoder),
    ):
        for k, v in {**base_env, "HINDSIGHT_API_RERANKER_LLM_MULTICRITERIA_FUNNEL_PROVIDER": provider_name}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr("hindsight_api.config._config_cache", None)
        enc = create_cross_encoder_from_env()
        assert isinstance(enc, CascadingCrossEncoder)
        assert isinstance(enc.stage1, expected_cls)


def test_phase_c_per_arm_floor_and_hybrid_graph_seeds():
    from hindsight_api.engine.memories.postgres import _merge_hybrid_graph_seeds
    from hindsight_api.engine.search.recall_boost import trim_merged_candidates
    from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult

    # Multi-arm middling candidates outscore single-arm #1 under standard RRF,
    # yet per_arm_floor=1 rescues the #1 BM25 hit into the trimmed budget.
    pool = [
        MergedCandidate(
            retrieval=RetrievalResult(id=f"multi-{i}", text="m", fact_type="world"),
            rrf_score=0.05 - 0.001 * i,
            source_ranks={"semantic_rank": i + 1, "graph_rank": i + 1},
        )
        for i in range(4)
    ] + [
        MergedCandidate(
            retrieval=RetrievalResult(id="bm25-top1", text="exact", fact_type="world"),
            rrf_score=1.0 / 61.0,
            source_ranks={"bm25_rank": 1},
        )
    ]
    trimmed = trim_merged_candidates(list(pool), 3, {}, per_arm_floor=1)
    assert {mc.retrieval.id for mc in trimmed.kept} >= {"multi-0", "bm25-top1"}
    assert len(trimmed.kept) == 3

    sem = [RetrievalResult(id=f"s-{i}", text="sem", fact_type="world") for i in range(6)]
    bm25 = [
        RetrievalResult(id="b-0", text="bm", fact_type="world"),
        RetrievalResult(id="s-0", text="dup", fact_type="world"),
    ]
    cfts = [RetrievalResult(id="cf-0", text="cf", fact_type="world")]
    blended = _merge_hybrid_graph_seeds(sem, bm25, cfts, limit=5, bm25_quota=2)
    blended_ids = [r.id for r in blended]
    assert len(blended_ids) == 5
    assert "b-0" in blended_ids and "cf-0" in blended_ids
    assert len(set(blended_ids)) == 5
