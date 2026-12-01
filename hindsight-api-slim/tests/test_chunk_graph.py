"""Unit tests for pure-Python Chunk-Graph construction, bridge retrieval, selective windowing, and Stage-1."""

from __future__ import annotations

import pytest

from hindsight_api.engine.search.chunk_graph import (
    ChunkNode,
    LexicalGraphStage1CrossEncoder,
    build_chunk_graph,
    extract_explicit_references,
)
from hindsight_api.engine.search.chunk_window import stitch_complementary_section_window, tokenize_terms
from hindsight_api.engine.search.rerank_metadata import RerankCandidateMeta, rerank_candidate_metadata


def test_extract_explicit_references_filters_urls_and_normalizes_paths():
    sample = (
        "See [[architecture/gateway_spec|Gateway Spec]] and [deploy guide](docs/deploy_v2.md#section). "
        "Also check `scripts/check_health.py`, relative `./foo.md`, and skip https://example.com/nope.md."
    )
    refs = extract_explicit_references(sample)
    assert "architecture/gateway_spec" in refs
    assert "gateway_spec" in refs
    assert "docs/deploy_v2.md" in refs
    assert "deploy_v2" in refs
    assert "scripts/check_health.py" in refs
    assert "check_health.py" in refs
    assert "foo.md" in refs
    assert "https://example.com/nope.md" not in refs


def _build_fixture_graph():
    # Include filler docs so IDF terms are genuinely selective across the corpus.
    filler = [
        ChunkNode(
            chunk_id=f"noise-{i}-0",
            document_id=f"notes/noise_{i}.md",
            chunk_index=0,
            heading="General",
            text=f"routine maintenance log entry number {i} for local workspace housekeeping",
        )
        for i in range(18)
    ]
    nodes = [
        *filler,
        ChunkNode(
            chunk_id="alpha-0",
            document_id="projects/alpha_plan.md",
            chunk_index=0,
            heading="Alpha Overview",
            text=(
                "Alpha uses PostgreSQL pgvector for indexing and connects via [[beta_runbook]] "
                "plus [rollout](ops/gamma_rollout.md) during cutover."
            ),
        ),
        ChunkNode(
            chunk_id="alpha-1",
            document_id="projects/alpha_plan.md",
            chunk_index=1,
            heading="Alpha Metrics",
            text="Routine latency dashboard checks run every five minutes without alerts.",
        ),
        ChunkNode(
            chunk_id="alpha-2",
            document_id="projects/alpha_plan.md",
            chunk_index=2,
            heading="Alpha Quotas",
            text="The failback retry backoff cap is 45 seconds and circuit breaker opens after 3 timeouts.",
        ),
        ChunkNode(
            chunk_id="beta-0",
            document_id="ops/beta_runbook.md",
            chunk_index=0,
            heading="Beta Cutover",
            text="Cutover checklist verifies zenith_token propagation and zero dropped frames in Durable Object workers.",
        ),
        ChunkNode(
            chunk_id="gamma-0",
            document_id="ops/gamma_rollout.md",
            chunk_index=0,
            heading="Gamma Rollout",
            text="Staged rollout ramps Durable Object shard traffic 10% -> 50% -> 100% after health check passes.",
        ),
        ChunkNode(
            chunk_id="delta-0",
            document_id="archive/delta_entity.md",
            chunk_index=0,
            heading="Delta Rare Shared Entities",
            text="Legacy zenith_token rotation inside Durable Object coordinator triggered cold cache rebuild.",
        ),
    ]
    return build_chunk_graph(nodes, max_entity_df=10, min_shared_entities=2, max_entity_neighbors=4)


def test_build_chunk_graph_constructs_typed_edges_and_selects_complementary_section():
    graph = _build_fixture_graph()
    stats = graph.stats()
    assert stats["num_docs"] >= 22
    assert stats["adjacent_edges"] == 2  # alpha-0<->1, alpha-1<->2
    assert stats["explicit_ref_doc_edges"] >= 2  # alpha<->beta, alpha<->gamma
    assert stats["shared_entity_doc_edges"] >= 1  # beta<->delta via zenith_token + durable + object

    # Primary section is alpha-0; query asks about pgvector AND non-adjacent circuit breaker cap!
    q_terms = set(tokenize_terms("pgvector circuit breaker retry backoff cap"))
    comp = graph.select_complementary_section("projects/alpha_plan.md", 0, q_terms, neighbor_char_cap=300)
    assert comp is not None
    sec_idx, label, snippet = comp
    assert sec_idx == 2
    assert label == "Sibling section"
    assert "45 seconds" in snippet

    # Also verify pure helper in chunk_window.py respects locality bonus when equal overlap occurs
    sections = [
        ("Overview", "Alpha pgvector overview."),
        ("Next", "circuit breaker rule one."),
        ("Far", "circuit breaker rule two."),
    ]
    stitched, chosen_idx = stitch_complementary_section_window(
        sections[0][1],
        sections,
        0,
        set(tokenize_terms("pgvector circuit breaker")),
        neighbor_char_cap=200,
    )
    assert chosen_idx == 1
    assert "[Adjacent chunk]" in stitched
    assert "rule one" in stitched


def test_expand_funnel_with_graph_rescues_pool_tail_and_injects_external_while_blocking_traps():
    graph = _build_fixture_graph()
    # Pool has alpha_plan (index 0, high s1) and gamma_rollout deep in tail (index 3, low s1),
    # while beta_runbook is NOT in Stage-0 pool at all (out-of-pool explicit ref!).
    ordered = [0, 1, 2, 3]
    s1_scores = [0.95, 0.70, 0.65, 0.22]
    cand_docs = [
        "projects/alpha_plan.md",
        "notes/noise_0.md",
        "notes/noise_1.md",
        "ops/gamma_rollout.md",
    ]
    core_slice = [0, 1, 2]

    rescued, injected = graph.expand_funnel_with_graph(
        "Alpha pgvector cutover zenith_token Durable Object rollout shard traffic",
        ordered,
        s1_scores,
        cand_docs,
        core_slice,
        max_pool_rescue=2,
        max_external_inject=2,
        min_query_overlap=2,
        min_idf_score=3.0,
    )
    assert rescued == [3]  # gamma_rollout rescued from pool tail
    injected_docs = [node.document_id for node, _etype, _score in injected]
    assert "ops/beta_runbook.md" in injected_docs  # 1-hop explicit ref injected from outside pool

    # Negative-trap safety: unanswerable query with fabricated terms injects zero docs
    rescued_neg, injected_neg = graph.expand_funnel_with_graph(
        "What is the quantum_unicorn_warpdrive password?",
        ordered,
        s1_scores,
        cand_docs,
        core_slice,
        max_pool_rescue=2,
        max_external_inject=2,
        min_query_overlap=2,
        min_idf_score=4.5,
    )
    assert rescued_neg == []
    assert injected_neg == []


def test_build_selective_window_excerpt_keeps_500c_floor_and_appends_unresolved_edge():
    graph = _build_fixture_graph()
    long_primary = (
        "# Alpha Spec 2026-11-20\n"
        + ("background filler words about deployment routines. " * 14)
        + "The core PostgreSQL pgvector index runs smoothly."
    )
    q_terms = set(tokenize_terms("pgvector circuit breaker retry backoff cap"))
    excerpt = graph.build_selective_window_excerpt(
        long_primary,
        "projects/alpha_plan.md",
        0,
        q_terms,
        {"pgvector"},
        seed_doc_ids_in_funnel={"notes/noise_0.md"},
        head_chars=160,
        base_chars=500,
        extra_edge_chars=260,
        allow_expand=True,
    )
    assert "# Alpha Spec 2026-11-20" in excerpt
    assert "pgvector" in excerpt
    assert "[Graph context]" in excerpt
    assert "45 seconds" in excerpt

    # When all query terms are already resolved inside the primary span, do not bloat context
    simple_excerpt = graph.build_selective_window_excerpt(
        long_primary,
        "projects/alpha_plan.md",
        0,
        {"pgvector"},
        {"pgvector"},
        seed_doc_ids_in_funnel=set(),
        base_chars=500,
        extra_edge_chars=260,
        allow_expand=True,
    )
    assert "[Graph context]" not in simple_excerpt
    assert len(simple_excerpt) <= 500


@pytest.mark.asyncio
async def test_lexical_graph_stage1_and_non_mlx_env_factory(monkeypatch):
    from hindsight_api.engine.cross_encoder import (
        FlashRankCrossEncoder,
        OnnxCrossEncoder,
        create_cross_encoder_from_env,
    )

    graph = _build_fixture_graph()
    scorer = LexicalGraphStage1CrossEncoder(chunk_graph=graph)
    await scorer.initialize()

    metas = [
        RerankCandidateMeta(document_id="notes/noise_0.md", normalized_doc="notes/noise_0.md", rrf_rank=1),
        RerankCandidateMeta(
            document_id="projects/alpha_plan.md",
            normalized_doc="projects/alpha_plan.md",
            channels=("sem#1", "bm25#1"),
            rrf_rank=2,
        ),
        RerankCandidateMeta(document_id="ops/beta_runbook.md", normalized_doc="ops/beta_runbook.md", rrf_rank=15),
    ]
    pairs = [
        ("Alpha Durable Object zenith_token cutover", "routine workspace maintenance log entry"),
        ("Alpha Durable Object zenith_token cutover", "Alpha uses PostgreSQL pgvector with beta_runbook"),
        ("Alpha Durable Object zenith_token cutover", "zenith_token propagation in Durable Object"),
    ]
    tok = rerank_candidate_metadata.set(metas)
    try:
        scores = await scorer.predict(pairs)
    finally:
        rerank_candidate_metadata.reset(tok)

    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[2] > scores[0]
    assert scores[1] > scores[0]

    # Verify zero-GPU / non-MLX funnel providers instantiate cleanly via env config
    base_env = {
        "HINDSIGHT_API_OPENROUTER_API_KEY": "shared-key",
        "HINDSIGHT_API_RERANKER_PROVIDER": "llm-multicriteria",
    }
    for provider_name, expected_cls in (
        ("lexical-graph", LexicalGraphStage1CrossEncoder),
        ("flashrank", FlashRankCrossEncoder),
        ("onnx", OnnxCrossEncoder),
    ):
        for k, v in {**base_env, "HINDSIGHT_API_RERANKER_LLM_MULTICRITERIA_FUNNEL_PROVIDER": provider_name}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr("hindsight_api.config._config_cache", None)
        enc = create_cross_encoder_from_env()
        assert enc.stage1.__class__ is expected_cls
