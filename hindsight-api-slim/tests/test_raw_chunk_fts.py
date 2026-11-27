"""Unit tests for Phase 4 (P6) dual-track raw-chunk FTS retrieval and 5-way RRF fusion."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.memories.base import RecallArms
from hindsight_api.engine.memories.pg.recall import retrieve_raw_chunk_fts_sql
from hindsight_api.engine.search.fusion import reciprocal_rank_fusion
from hindsight_api.engine.search.retrieval import ParallelRetrievalResult
from hindsight_api.engine.search.types import RetrievalResult


@pytest.mark.asyncio
async def test_retrieve_raw_chunk_fts_sql_executes_clean_query_and_skips_non_pg():
    non_pg_conn = SimpleNamespace(backend_type="oracle", fetch=AsyncMock())
    assert await retrieve_raw_chunk_fts_sql(non_pg_conn, "exact token", "bank-1", ["world"], 10) == {"world": []}
    non_pg_conn.fetch.assert_not_awaited()

    pg_conn = SimpleNamespace(
        backend_type="postgresql",
        fetch=AsyncMock(
            return_value=[
                {
                    "id": "mem-99",
                    "text": "Derived summary omitting exact identifier",
                    "fact_type": "world",
                    "context": "topics/spec.md",
                    "event_date": None,
                    "occurred_start": None,
                    "occurred_end": None,
                    "mentioned_at": None,
                    "document_id": "topics/spec.md",
                    "chunk_id": "chk-99",
                    "tags": [],
                    "metadata": {},
                    "proof_count": None,
                    "similarity": None,
                    "bm25_score": 0.42,
                }
            ]
        ),
    )
    out = await retrieve_raw_chunk_fts_sql(pg_conn, "ERR_9981_FOO check!", "bank-1", ["world", "experience"], 10)
    pg_conn.fetch.assert_awaited_once()
    sql = pg_conn.fetch.call_args.args[0]
    assert "WITH matched_chunks AS" in sql
    assert "JOIN matched_chunks mc ON mc.chunk_id =" in sql
    assert len(out["world"]) == 1
    assert out["world"][0].id == "mem-99"
    assert out["world"][0].bm25_score == pytest.approx(0.42)
    assert out["experience"] == []


def test_five_way_rrf_records_chunk_bm25_rank_and_promotes_unique_hit():
    arm_sem = [RetrievalResult(id="u1", text="semantic hit", fact_type="world", similarity=0.9)]
    arm_bm25 = [RetrievalResult(id="u1", text="semantic hit", fact_type="world", bm25_score=0.5)]
    arm_graph = []
    arm_temp = []
    arm_chunk = [RetrievalResult(id="u_chunk_only", text="summary", fact_type="world", bm25_score=0.8)]

    arms = RecallArms(semantic=arm_sem, bm25=arm_bm25, graph=arm_graph, temporal=arm_temp, chunk_bm25=arm_chunk)
    prr = ParallelRetrievalResult(
        semantic=arms.semantic,
        bm25=arms.bm25,
        graph=arms.graph,
        temporal=None,
        chunk_bm25=arms.chunk_bm25,
    )
    merged = reciprocal_rank_fusion([prr.semantic, prr.bm25, prr.graph, [], prr.chunk_bm25])
    by_id = {m.retrieval.id: m for m in merged}
    assert "u_chunk_only" in by_id
    assert by_id["u_chunk_only"].source_ranks == {"chunk_bm25_rank": 1}
