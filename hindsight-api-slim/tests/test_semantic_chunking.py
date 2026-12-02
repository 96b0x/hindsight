"""Unit tests for variable-size semantic chunking (DecisionModel / LLM / AST blocks)."""

from __future__ import annotations

import pytest

from hindsight_api.engine.decision_model import DecisionAnswer
from hindsight_api.engine.retain.semantic_chunking import (
    DecisionModelBoundaryScorer,
    LLMBoundaryScorer,
    extract_frontmatter_and_blocks,
    segment_blocks_by_scores,
    semantic_chunk_document,
)


class _FakeDecisionClient:
    def __init__(self, prob_by_boundary: dict[str, float], *, fail: bool = False) -> None:
        self.prob_by_boundary = prob_by_boundary
        self.fail = fail
        self.calls: list[dict] = []

    async def ask_all(self, state: str, questions: dict, *, scope: str) -> dict[str, DecisionAnswer]:
        self.calls.append({"state": state, "question_ids": sorted(questions), "scope": scope})
        if self.fail:
            raise RuntimeError("decision endpoint down")
        return {qid: DecisionAnswer(noul=self.prob_by_boundary.get(qid, 0.1)) for qid in questions}


def test_extract_frontmatter_and_atomic_blocks_preserves_code_tables_and_headings() -> None:
    doc = """---
title: Durable Object Cache Notes
date: 2026-11-18
tags:
  - cloudflare
  - memory
---

# Deployment

Run the preflight check before deploying.

```python
def deploy():
    # blank line inside fence must not split block

    return "ok"
```

## Config Table

| Key | Value |
| --- | --- |
| mode | lexical-graph |
| ttl | 60s |
"""
    fm, blocks = extract_frontmatter_and_blocks(doc)
    assert fm is not None
    assert "title: Durable Object Cache Notes" in fm
    assert "Deployment" not in fm

    assert [b.block_type for b in blocks] == ["prose", "code", "table"]
    assert blocks[0].text.startswith("# Deployment\n\nRun the preflight check")
    assert blocks[0].heading == "Deployment"
    assert "# blank line inside fence" in blocks[1].text
    assert 'return "ok"' in blocks[1].text
    assert "## Config Table" in blocks[2].text
    assert "| ttl | 60s |" in blocks[2].text
    assert blocks[2].heading == "Config Table"

    # A horizontal rule at top without key:value metadata must NOT be treated as front matter.
    hr_doc = "---\n\nJust a separator line."
    fm2, blocks2 = extract_frontmatter_and_blocks(hr_doc)
    assert fm2 is None
    assert len(blocks2) == 2


def test_segment_blocks_variable_sizes_merge_split_and_overflow() -> None:
    fm = "---\ntitle: Spec\n---"
    _, blocks = extract_frontmatter_and_blocks(
        "Intro paragraph explaining the architecture cleanly.\n\n"
        + ("A" * 180)
        + "\n\n"
        + ("B" * 180)
        + "\n\n"
        + ("C" * 180)
        + "\n\n"
        + ("D" * 180)
    )
    assert fm and len(blocks) == 5

    # Low prob on 0->1, high prob (0.9) on 1->2, low prob on 2->3 and 3->4 (exceeding max_chars=430)
    chunks = segment_blocks_by_scores(
        fm,
        blocks,
        [0.05, 0.90, 0.10, 0.40],
        min_chars=120,
        hard_max_chars=430,
        split_threshold=0.55,
    )
    assert chunks[0].chunk_type == "frontmatter"
    assert chunks[0].text == fm
    # Block 0 + Block 1 merged (<= 430), split cleanly at prob=0.90 before B*180
    assert "Intro paragraph" in chunks[1].text and ("A" * 180) in chunks[1].text
    # Remaining B+C+D > 430 so overflow picks the strongest interior seam (prob=0.40 between C and D)
    assert ("B" * 180) in chunks[2].text and ("C" * 180) in chunks[2].text
    assert chunks[3].text == ("D" * 180)


def test_segment_blocks_falls_back_cleanly_on_oversized_single_block() -> None:
    huge = " ".join(f"sentence{i}." for i in range(120))
    _, blocks = extract_frontmatter_and_blocks(huge, separate_frontmatter=False)
    assert len(blocks) == 1
    chunks = segment_blocks_by_scores(None, blocks, [], min_chars=50, hard_max_chars=260)
    assert len(chunks) > 1
    assert all(len(c.text) <= 260 for c in chunks)


@pytest.mark.asyncio
async def test_decision_model_and_llm_boundary_scorers() -> None:
    doc = (
        "---\ntags: [skill]\n---\n\n"
        "Paragraph one introduces the ingestion queue.\n\n"
        "Paragraph two continues describing the queue backoff.\n\n"
        "Paragraph three pivots completely to billing metrics and quotas."
    )
    # 1. DecisionModel scorer averages/reads noul answers across batched windows
    dm_client = _FakeDecisionClient({"b_0": 0.12, "b_1": 0.91})
    scorer = DecisionModelBoundaryScorer(dm_client, max_window_chars=150, overlap_blocks=1)
    chunks = await semantic_chunk_document(doc, scorer=scorer, min_chars=40, hard_max_chars=2000, split_threshold=0.55)
    assert dm_client.calls[0]["scope"] == "decision_chunk_boundary"
    assert chunks[0].chunk_type == "frontmatter"
    assert len(chunks) == 3
    assert "Paragraph one" in chunks[1].text and "Paragraph two" in chunks[1].text
    assert "Paragraph three" in chunks[2].text

    # 2. DecisionModel fail-open on exception still returns valid chunks
    failing = DecisionModelBoundaryScorer(_FakeDecisionClient({}, fail=True))
    fallback_chunks = await semantic_chunk_document(doc, scorer=failing, min_chars=40, hard_max_chars=2000)
    assert fallback_chunks[0].chunk_type == "frontmatter"
    assert "Paragraph three" in fallback_chunks[-1].text

    # 3. LLM scorer parses JSON fences and splits at requested block index
    async def _fake_llm(_messages: list[dict[str, str]]) -> str:
        return '```json\n{"split_before": [2]}\n```'

    llm_chunks = await semantic_chunk_document(
        doc,
        scorer=LLMBoundaryScorer(_fake_llm),
        min_chars=40,
        hard_max_chars=2000,
    )
    assert len(llm_chunks) == 3
    assert "Paragraph two" in llm_chunks[1].text
    assert "Paragraph three" in llm_chunks[2].text


def test_retain_chunk_strategy_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from hindsight_api.config import HindsightConfig

    monkeypatch.setenv("HINDSIGHT_API_RETAIN_CHUNK_STRATEGY", "semantic_decision")
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_CHUNK_MAX_CHARS", "5000")
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS", "64000")
    cfg = HindsightConfig.from_env()
    assert cfg.retain_chunk_strategy == "semantic_decision"
    assert cfg.retain_chunk_max_chars == 5000

    # Completion tokens must exceed retain_chunk_max_chars when semantic strategy is active.
    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "openai")
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS", "4000")
    with pytest.raises(ValueError, match="HINDSIGHT_API_RETAIN_CHUNK_MAX_CHARS"):
        HindsightConfig.from_env()

    # Invalid strategy fails fast.
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_CHUNK_STRATEGY", "bogus")
    with pytest.raises(ValueError, match="HINDSIGHT_API_RETAIN_CHUNK_STRATEGY"):
        HindsightConfig.from_env()


@pytest.mark.asyncio
async def test_retain_orchestrator_preserves_variable_pre_chunks_and_frontmatter_graph_anchor() -> None:
    from types import SimpleNamespace

    from hindsight_api.config import HindsightConfig
    from hindsight_api.engine.retain import fact_extraction, orchestrator
    from hindsight_api.engine.retain.types import RetainContent
    from hindsight_api.engine.search.chunk_graph import (
        ChunkNode,
        LexicalGraphStage1CrossEncoder,
        build_chunk_graph,
    )
    from hindsight_api.engine.search.rerank_metadata import RerankCandidateMeta, rerank_candidate_metadata

    cfg = HindsightConfig.from_env()
    # Keep default mechanical when strategy="mechanical"
    item_long = RetainContent(content=("alpha " * 600).strip())
    mech_chunks, mech_map = await orchestrator._chunk_contents_for_retain([item_long], cfg)
    assert len(mech_chunks) >= 2
    assert mech_map == [0] * len(mech_chunks)

    # Pre-chunks > retain_chunk_size (3000) pass through intact in both orchestrator & _extract_facts_chunks
    cohesive_long_chunk = ("Cohesive paragraph about Durable Objects caching. " * 80).strip()
    assert len(cohesive_long_chunk) > cfg.retain_chunk_size
    pre_item = RetainContent(content="unused raw", pre_chunks=["---\ntags: [do-cache]\n---", cohesive_long_chunk])
    out_chunks, out_map = await orchestrator._chunk_contents_for_retain([pre_item], cfg)
    assert out_chunks == ["---\ntags: [do-cache]\n---", cohesive_long_chunk]
    assert out_map == [0, 0]

    extracted = fact_extraction._extract_facts_chunks([pre_item], cfg)
    assert len(extracted.chunks) == 2
    assert extracted.chunks[1].chunk_text == cohesive_long_chunk

    # Semantic LLM strategy via orchestrator._chunk_contents_for_retain
    sem_cfg = HindsightConfig.from_env()
    object.__setattr__(sem_cfg, "retain_chunk_strategy", "semantic_llm")
    object.__setattr__(sem_cfg, "retain_chunk_min_chars", 20)
    fake_llm = SimpleNamespace(
        call=None,
    )

    async def _fake_call(**kwargs):
        return SimpleNamespace(content='{"split_before": [1]}')

    fake_llm.call = _fake_call
    doc = (
        "---\ntitle: Edge Cache\ntags: [cloudflare, durable-objects]\n---\n\n"
        "Section A details explaining durable object edge caching.\n\n"
        "Section B pivots cleanly to billing and rate limits."
    )
    sem_chunks, _ = await orchestrator._chunk_contents_for_retain(
        [RetainContent(content=doc)], sem_cfg, llm_config=fake_llm
    )
    assert len(sem_chunks) == 3
    assert "tags: [cloudflare" in sem_chunks[0]

    # ChunkGraph stores frontmatter metadata anchor from Chunk 0 and boosts body scoring
    nodes = [
        ChunkNode(
            chunk_id="edge.md::0",
            document_id="edge.md",
            chunk_index=0,
            heading="frontmatter",
            text=sem_chunks[0],
            chunk_type="frontmatter",
        ),
        ChunkNode(
            chunk_id="edge.md::1",
            document_id="edge.md",
            chunk_index=1,
            heading="Details",
            text=sem_chunks[1],
        ),
        ChunkNode(
            chunk_id="other.md::0",
            document_id="other.md",
            chunk_index=0,
            heading="Other",
            text="Generic caching notes unrelated to cloudflare.",
        ),
    ]
    graph = build_chunk_graph(nodes)
    assert "tags: [cloudflare, durable-objects]" in graph.doc_frontmatter["edge.md"]

    enc = LexicalGraphStage1CrossEncoder(chunk_graph=graph)
    metas = [
        RerankCandidateMeta(document_id="edge.md", normalized_doc="edge.md", rrf_rank=1, channels=("semantic#1",)),
        RerankCandidateMeta(document_id="other.md", normalized_doc="other.md", rrf_rank=1, channels=("semantic#1",)),
    ]
    tok = rerank_candidate_metadata.set(metas)
    try:
        sc = await enc.predict(
            [
                ("cloudflare durable-objects edge cache", sem_chunks[1]),
                ("cloudflare durable-objects edge cache", "Generic caching notes unrelated to cloudflare."),
            ]
        )
    finally:
        rerank_candidate_metadata.reset(tok)
    assert sc[0] > sc[1]


def test_iter_raw_sub_batches_slices_pre_chunks_without_duplication() -> None:
    from hindsight_api.engine.memory_engine import _iter_raw_sub_batches

    pre_chunks = [f"Chunk {i}: " + ("tokenword " * 40).strip() for i in range(8)]
    full_body = "\n\n".join(pre_chunks)
    item = {"content": full_body, "document_id": "big.md", "pre_chunks": list(pre_chunks)}

    batches = list(
        _iter_raw_sub_batches(
            [item],
            tokens_per_batch=120,
            chunk_size=3000,
            max_attachments_per_chunk=10,
        )
    )
    assert len(batches) > 1
    reconstructed: list[str] = []
    for batch in batches:
        assert len(batch.contents) == 1
        assert batch.full_document_body == full_body
        slice_chunks = batch.contents[0]["pre_chunks"]
        assert batch.chunk_count == len(slice_chunks)
        assert slice_chunks
        reconstructed.extend(slice_chunks)
    assert reconstructed == pre_chunks


def test_iter_raw_sub_batches_counts_pre_chunks_for_normal_items() -> None:
    from hindsight_api.engine.memory_engine import _iter_raw_sub_batches

    item_a = {"content": "unused A", "document_id": "a.md", "pre_chunks": ["a1", "a2", "a3"]}
    item_b = {"content": "unused B", "document_id": "b.md", "pre_chunks": ["b1", "b2"]}
    batches = list(
        _iter_raw_sub_batches(
            [item_a, item_b],
            tokens_per_batch=10_000,
            chunk_size=3000,
            max_attachments_per_chunk=10,
        )
    )
    assert len(batches) == 1
    assert batches[0].chunk_count == 5
    assert batches[0].origins == [0, 1]


def test_format_frontmatter_context_header_prioritizes_metadata() -> None:
    from hindsight_api.engine.retain.semantic_chunking import format_frontmatter_context_header

    fm = """---
custom_flag: true
date: 2026-08-06
status: active
tags:
  - cloudflare
  - memory
title: Durable Object Architecture
---"""
    header = format_frontmatter_context_header(fm, max_chars=220)
    assert header.startswith("[Document metadata: ")
    assert "title=Durable Object Architecture" in header
    assert "date=2026-08-06" in header
    assert "status=active" in header
    assert "tags=cloudflare, memory" in header
    assert len(header) <= 220
    assert format_frontmatter_context_header(None) == ""


@pytest.mark.asyncio
async def test_character_budget_prompts_and_soft_length_decay_with_orphan_merge() -> None:
    from hindsight_api.engine.retain.semantic_chunking import (
        DecisionModelBoundaryScorer,
        LLMBoundaryScorer,
        extract_frontmatter_and_blocks,
        segment_blocks_by_scores,
    )

    dm_client = _FakeDecisionClient({"b_0": 0.45, "b_1": 0.2})
    dm_scorer = DecisionModelBoundaryScorer(dm_client)
    assert dm_scorer._max_window_chars == 24000

    seen_prompts: list[str] = []

    async def _fake_llm(messages: list[dict[str, str]]) -> str:
        seen_prompts.append(messages[-1]["content"])
        return '{"split_before": []}'

    llm_scorer = LLMBoundaryScorer(_fake_llm)
    assert llm_scorer._max_window_chars == 28000

    doc = ("Block zero " * 30).strip() + "\n\n" + ("Block one " * 30).strip() + "\n\n" + "Short tail."
    _, blocks = extract_frontmatter_and_blocks(doc, separate_frontmatter=False)
    await dm_scorer.score_boundaries(blocks, max_chunk_chars=3200)
    assert "3200" in dm_client.calls[0]["state"]
    assert f"{len(blocks[0].text)} chars" in dm_client.calls[0]["state"]

    await llm_scorer.score_boundaries(blocks, max_chunk_chars=3200)
    assert "NO MORE THAN 3200 characters" in seen_prompts[0]

    # Soft threshold decay: at cur_len=460 (> 0.55*600=330), effective_threshold (~0.431) <= prob=0.45 triggers split
    # without hitting overflow (460 + 2 + 130 = 592 <= 600), and b1+b2 (141 >= 120) stays separate.
    b0 = "X" * 460
    b1 = "Y" * 130
    b2 = "Tiny end."
    _, dec_blocks = extract_frontmatter_and_blocks(f"{b0}\n\n{b1}\n\n{b2}", separate_frontmatter=False)
    dec_chunks = segment_blocks_by_scores(
        None, dec_blocks, [0.45, 0.05], min_chars=120, hard_max_chars=600, split_threshold=0.55
    )
    assert len(dec_chunks) == 2
    assert dec_chunks[0].text == b0
    assert dec_chunks[1].text == f"{b1}\n\n{b2}"

    # Also verify explicit trailing tiny orphan (< min_chars) merges when it fits inside hard_max_chars
    _, orp_blocks = extract_frontmatter_and_blocks(f"{'A' * 220}\n\n{'B' * 220}\n\nTail.", separate_frontmatter=False)
    orp_chunks = segment_blocks_by_scores(
        None, orp_blocks, [0.80, 0.80], min_chars=120, hard_max_chars=600, split_threshold=0.55
    )
    assert len(orp_chunks) == 2
    assert orp_chunks[1].text.endswith("Tail.")


def test_collapse_chunk_duplicates_caps_fanout_and_rewards_multi_fact() -> None:
    from hindsight_api.engine.search.fusion import collapse_chunk_duplicates
    from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult

    def _cand(uid: str, chunk_id: str | None, score: float) -> MergedCandidate:
        return MergedCandidate(
            retrieval=RetrievalResult(id=uid, text=f"fact {uid}", fact_type="world", chunk_id=chunk_id),
            rrf_score=score,
        )

    cands = [
        _cand("a1", "chk-a", 0.040),
        _cand("a2", "chk-a", 0.039),
        _cand("a3", "chk-a", 0.038),
        _cand("a4", "chk-a", 0.037),
        _cand("b1", "chk-b", 0.036),
        _cand("no_chunk", None, 0.035),
    ]
    out = collapse_chunk_duplicates(cands, max_per_chunk=2, multi_fact_bonus=0.08)
    ids = [c.id for c in out]
    assert ids == ["a1", "a2", "b1", "no_chunk"]
    # Primary hit from chk-a received a proportional multi-fact corroboration bump (> 0.040),
    # while second hit a2 retains its base score.
    assert out[0].rrf_score > 0.040
    assert out[1].rrf_score == pytest.approx(0.039)


@pytest.mark.asyncio
async def test_chunk_bm25_uses_length_normalized_ts_rank_cd() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from hindsight_api.engine.memories.pg.recall import retrieve_raw_chunk_fts_sql

    pg_conn = SimpleNamespace(backend_type="postgresql", fetch=AsyncMock(return_value=[]))
    await retrieve_raw_chunk_fts_sql(pg_conn, "semantic chunking", "bank-1", ["world"], 10)
    pg_conn.fetch.assert_awaited_once()
    sql = pg_conn.fetch.call_args.args[0]
    assert ", 33)" in sql


def test_retain_decision_engine_reuses_cached_client() -> None:
    from types import SimpleNamespace

    from hindsight_api.config import DecisionModelConfig
    from hindsight_api.engine.retain.orchestrator import _build_semantic_boundary_scorer

    dm_cfg = DecisionModelConfig(
        provider="typesafe",
        api_key="sk-test-cache",
        model="typesafe/jev-1.14",
        base_url="https://openrouter.ai/api",
        timeout=30.0,
        max_concurrent=4,
        max_request_tokens=24000,
    )
    cfg = SimpleNamespace(retain_decision_model_config=lambda: dm_cfg)
    s1 = _build_semantic_boundary_scorer("semantic_decision", cfg, None)
    s2 = _build_semantic_boundary_scorer("semantic_decision", cfg, None)
    assert s1 is not None and s2 is not None
    assert s1._client is s2._client
