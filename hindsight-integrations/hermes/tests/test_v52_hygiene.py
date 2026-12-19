"""Unit tests for V5.2 context hygiene, telemetry, and turn-gate improvements."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from conftest import FakeClient
from hindsight_client_api.models.chunk_data import ChunkData
from hindsight_client_api.models.recall_result import RecallResult

import hindsight_hermes as plugin
from hindsight_hermes.compiler import (
    MemoryCandidate,
    SourceChunk,
    build_recall_query,
    classify_non_recallable_turn,
    render_structured_memory_context,
    strip_attachment_payloads,
)
from hindsight_hermes.embedded import _build_embedded_profile_env
from hindsight_hermes.telemetry import (
    TurnMemorySnapshot,
    extract_distinctive_terms,
    extract_doc_match_keys,
    score_turn_utilization,
)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_strip_attachment_payloads_and_build_recall_query():
    raw = (
        "Check why the worker stalled @file:.hermes/desktop-attachments/worker.log "
        "@image:`/tmp/my screen.png` @folder:src/api\n\n"
        "--- Attached Context ---\n\n"
        "2026-12-19 ERROR traceback " + ("x" * 2000)
    )
    cleaned = strip_attachment_payloads(raw)
    assert cleaned == "Check why the worker stalled"
    assert "--- Attached Context ---" not in cleaned
    assert "@file:" not in cleaned and "@image:" not in cleaned and "@folder:" not in cleaned

    # Context Warnings footer is stripped too.
    with_warnings = "Inspect config\n\n--- Context Warnings ---\nIgnored binary file"
    assert strip_attachment_payloads(with_warnings) == "Inspect config"

    # Attachment-only message falls back to original text rather than returning empty.
    only_ref = "@file:notes.md"
    assert strip_attachment_payloads(only_ref) == "@file:notes.md"

    # build_recall_query uses the stripped current request.
    built = build_recall_query(raw, [], max_chars=4000)
    assert built == "CURRENT USER REQUEST:\nCheck why the worker stalled"


@pytest.mark.parametrize(
    ("query", "has_dialogue", "expected"),
    [
        ("[IMPORTANT: Background process #3 finished with exit code 0]", False, "synthetic_callback"),
        ("[IMPORTANT: 2 background processes completed while you were away]", True, "synthetic_callback"),
        ("[ASYNC DELEGATION RESULT from worker-1]", True, "synthetic_callback"),
        ('[Cronjob "nightly-sync" output: OK]', False, "synthetic_callback"),
        ("Okay, it was saved.", True, "short_ack"),
        ("Thanks!", True, "short_ack"),
        ("Спасибо, понял.", True, "short_ack"),
        ("Okay, it was saved.", False, None),
        ("Okay, what did we decide about billing?", True, None),
        ("What did we decide about billing?", True, None),
    ],
)
def test_classify_non_recallable_turn(query, has_dialogue, expected):
    assert classify_non_recallable_turn(query, has_dialogue=has_dialogue) == expected


def test_prefetch_fast_skips_synthetic_callbacks_and_short_acks_without_http(provider, monkeypatch, tmp_path):
    monkeypatch.setattr(plugin, "get_hermes_home", lambda: tmp_path)

    def fail_urlopen(*args, **kwargs):
        raise AssertionError("fast-skip must not call the decision model HTTP endpoint")

    monkeypatch.setattr(plugin.urllib.request, "urlopen", fail_urlopen)

    fake = FakeClient(recall_texts=["should not be recalled"])
    instance, _ = provider(
        {
            "recall_turn_gate": True,
            "decision_model_api_key": "test-key",
            "auto_retain": False,
        },
        client=fake,
    )
    dialogue = [{"role": "user", "content": "Deploy the worker"}, {"role": "assistant", "content": "Done."}]

    assert instance.prefetch("[IMPORTANT: Background process #1 exited 0]", messages=[]) == ""
    assert instance.prefetch("[ASYNC DELEGATION completed]", messages=dialogue) == ""
    assert instance.prefetch('[Cronjob "healthcheck" output: ok]', messages=dialogue) == ""
    assert instance.prefetch("Okay, it was saved.", messages=dialogue) == ""
    assert len(fake.recalls) == 0

    telemetry_path = tmp_path / "logs" / "hindsight_telemetry.jsonl"
    events = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    gate_events = [e for e in events if e["kind"] == "turn_gate"]
    auto_events = [e for e in events if e["kind"] == "auto_recall"]
    assert len(gate_events) == 4
    assert all(e["decision"] == "fast_skip" and e["elapsed_ms"] == 0 for e in gate_events)
    assert [e["reason"] for e in gate_events] == [
        "synthetic_callback",
        "synthetic_callback",
        "synthetic_callback",
        "short_ack",
    ]
    assert len(auto_events) == 4
    assert all(e["outcome"] == "fast_skip" for e in auto_events)
    instance.shutdown()


def test_strip_memory_fence_tags_in_facts_and_chunks():
    cand = MemoryCandidate(
        candidate_id="M0001",
        memory_id="mem-1",
        text="Recall noted <memory-context>nested fact</memory-context> cleanly.",
        document_id="topics/notes.md",
        chunk_id="chk-1",
    )
    chunk = SourceChunk(
        chunk_id="chk-1",
        text="Before <memory-context>\ninner body\n</memory-context> after.",
    )
    compiled = render_structured_memory_context([cand], chunks=[chunk])
    assert compiled is not None
    assert "<memory-context>" not in compiled.text
    assert "</memory-context>" not in compiled.text
    assert "nested fact" in compiled.text
    assert "inner body" in compiled.text


def test_self_echo_excluded_in_auto_recall_only_with_exact_session_boundary(provider):
    class EchoClient(FakeClient):
        async def arecall(self, **kw):
            return SimpleNamespace(
                results=[
                    RecallResult(
                        id="mem-self-doc",
                        text="Self echo from exact session doc",
                        type="world",
                        document_id="session-1",
                        chunk_id="bank_session-1_0",
                    ),
                    RecallResult(
                        id="mem-self-ts",
                        text="Self echo from timestamped session doc",
                        type="world",
                        document_id="session-1-20261219_120000_000001",
                        chunk_id="bank_session-1-20261219_120000_000001_0",
                    ),
                    RecallResult(
                        id="mem-self-tag",
                        text="Self echo via session tag",
                        type="world",
                        document_id="other-doc",
                        tags=["session:session-1"],
                    ),
                    RecallResult(
                        id="mem-sibling",
                        text="Sibling session-10 must NOT be excluded",
                        type="world",
                        document_id="session-10",
                        chunk_id="bank_session-10_0",
                    ),
                    RecallResult(
                        id="mem-curated",
                        text="Curated memory fact",
                        type="world",
                        document_id="hermes-memory:topics%2Farch.md",
                        chunk_id="bank_hermes-memory:topics%2Farch.md_0",
                    ),
                ],
                chunks={
                    "bank_session-1_0": ChunkData(id="bank_session-1_0", text="Self chunk text", chunk_index=0),
                    "bank_session-10_0": ChunkData(id="bank_session-10_0", text="Sibling chunk text", chunk_index=0),
                    "bank_hermes-memory:topics%2Farch.md_0": ChunkData(
                        id="bank_hermes-memory:topics%2Farch.md_0", text="Curated chunk text", chunk_index=0
                    ),
                },
            )

    instance, _ = provider(
        {
            "context_compiler": True,
            "context_compiler_mode": "single_hop",
            "recall_include_chunks": True,
            "auto_retain": False,
        },
        client=EchoClient(),
        session_id="session-1",
    )

    auto_block = instance.prefetch("Tell me about arch", messages=[])
    assert "Curated memory fact" in auto_block
    assert "Sibling session-10 must NOT be excluded" in auto_block
    assert "Self echo" not in auto_block
    assert "Self chunk text" not in auto_block
    assert "Curated chunk text" in auto_block

    # Manual hindsight_recall does NOT filter current-session records.
    manual_out = instance._tool_recall({"query": "Tell me about arch"})
    assert "Self echo from exact session doc" in manual_out
    assert "Curated memory fact" in manual_out
    instance.shutdown()


def test_persistent_session_dedup_survives_reinitialize_and_resets_on_compress_and_switch(
    provider, monkeypatch, tmp_path
):
    class DedupClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.call_num = 0

        async def arecall(self, **kw):
            self.call_num += 1
            # Return same memory_id + a DIFFERENT chunk_id with identical body on call 2 to test hash dedup too.
            chunk_id = "chk-1" if self.call_num == 1 else "chk-1-reindexed"
            return SimpleNamespace(
                results=[
                    RecallResult(
                        id="mem-1",
                        text="Stable architectural invariant",
                        type="world",
                        document_id="hermes-memory:topics%2Finvariants.md",
                        chunk_id=chunk_id,
                    ),
                ],
                chunks={
                    chunk_id: ChunkData(
                        id=chunk_id,
                        text="Canonical invariant body text with   spacing.",
                        chunk_index=0,
                    ),
                },
            )

    cfg = {
        "context_compiler": True,
        "context_compiler_mode": "single_hop",
        "recall_include_chunks": True,
        "recall_session_dedup": True,
        "auto_retain": False,
    }
    client = DedupClient()
    inst1, _ = provider(cfg, client=client, session_id="sess-persist")
    block1 = inst1.prefetch("What are our invariants?", messages=[])
    assert "Stable architectural invariant" in block1
    assert "Canonical invariant body text" in block1
    inst1.shutdown()

    # Re-initialize a brand-new provider instance for the SAME session in the SAME profile (desktop/gateway pattern).
    inst2, _ = provider(cfg, client=client, session_id="sess-persist")
    block2 = inst2.prefetch("Tell me more about invariants", messages=[])
    assert block2 == ""  # Both memory_id AND chunk content hash were persisted across initialize().

    # Pre-compress clears the persistent cache -> next turn can re-inject.
    inst2.on_pre_compress([{"role": "user", "content": "hi"}], require_checkpoint=False)
    inst3, _ = provider(cfg, client=client, session_id="sess-persist")
    block3 = inst3.prefetch("After compress invariants", messages=[])
    assert "Stable architectural invariant" in block3

    # on_session_switch clears the persistent cache for the old session.
    inst3.on_session_switch("sess-next")
    inst4, _ = provider(cfg, client=client, session_id="sess-persist")
    block4 = inst4.prefetch("Reopened after switch", messages=[])
    assert "Stable architectural invariant" in block4
    inst2.shutdown()
    inst3.shutdown()
    inst4.shutdown()


def test_turn_gate_v2_sharp_noul_and_native_gemini_decisions(provider, monkeypatch):
    captured = []

    def fake_urlopen(req, timeout=None):
        captured.append(
            {
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        return _Resp(
            json.dumps(
                {
                    "answers": {"needs_memory": {"noul": 0.12}},
                    "usage": {"total_input_tokens": 95},
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(plugin.urllib.request, "urlopen", fake_urlopen)
    dialogue = [
        {"role": "user", "content": "Turn 1 " + ("a" * 500)},
        {"role": "assistant", "content": "Reply 1 " + ("b" * 500)},
        {"role": "user", "content": "Turn 2 " + ("c" * 500)},
        {"role": "assistant", "content": "Reply 2 " + ("d" * 500)},
    ]

    # 1. OpenRouter default uses v2_sharp_noul + ~typesafe/jev-latest + attachment stripping.
    inst_or, _ = provider(
        {
            "recall_turn_gate": True,
            "decision_model_api_key": "or-key",
            "auto_retain": False,
        }
    )
    inst_or.prefetch(
        "Commit this plan @file:plan.md\n\n--- Attached Context ---\nHUGE BODY",
        messages=dialogue,
    )
    assert len(captured) == 1
    req1 = captured[0]
    assert req1["url"] == "https://openrouter.ai/api/v1/systemone"
    assert req1["body"]["model"] == "~typesafe/jev-latest"
    state1 = json.loads(req1["body"]["state"])
    assert state1["current_user_message"] == "Commit this plan"
    assert len(state1["background_context_already_in_chat"]) == 2
    assert all(len(m["content"]) <= 300 for m in state1["background_context_already_in_chat"])
    assert "Judge ONLY the current_user_message" in req1["body"]["questions"]["needs_memory"]["instructions"]
    inst_or.shutdown()

    # 2. Native Gemini provider uses /v1beta/decisions, x-goog-api-key, and "input" field.
    captured.clear()
    inst_gem, _ = provider(
        {
            "recall_turn_gate": True,
            "decision_model_provider": "gemini",
            "decision_model_base_url": "https://generativelanguage.googleapis.com",
            "decision_model_model": "gemini-decision-2",
            "decision_model_api_key": "gem-key",
            "auto_retain": False,
        }
    )
    inst_gem.prefetch("Explain why line 4 failed", messages=dialogue)
    assert len(captured) == 1
    req2 = captured[0]
    assert req2["url"] == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert req2["headers"].get("x-goog-api-key") == "gem-key"
    assert "authorization" not in req2["headers"]
    assert "input" in req2["body"] and "state" not in req2["body"]
    inst_gem.shutdown()


def test_adaptive_turn2_caps_bound_facts_and_chunks(provider):
    class ManyClient(FakeClient):
        async def arecall(self, **kw):
            results = [
                RecallResult(
                    id=f"mem-{i}",
                    text=f"Distinct fact number {i} about subsystem-{i}",
                    type="world",
                    document_id=f"topics/doc-{i}.md",
                    chunk_id=f"chk-{i}",
                )
                for i in range(12)
            ]
            chunks = {f"chk-{i}": ChunkData(id=f"chk-{i}", text=f"Chunk body {i}", chunk_index=0) for i in range(12)}
            return SimpleNamespace(results=results, chunks=chunks)

    instance, _ = provider(
        {
            "context_compiler": True,
            "context_compiler_mode": "single_hop",
            "recall_include_chunks": True,
            "recall_single_hop_max_selected": 12,
            "recall_max_chunks": 6,
            "recall_followup_max_selected": 4,
            "recall_followup_max_chunks": 2,
            "auto_retain": False,
        },
        client=ManyClient(),
    )

    # Turn 1 gets full caps (12 facts, 6 chunks).
    t1 = instance.prefetch("Overview of all subsystems", messages=[])
    assert t1.count("Distinct fact number ") == 12
    assert t1.count("### [chunk_id=") == 6

    # Turn 2+ gets adaptive followup caps (4 facts, 2 chunks).
    dialogue = [{"role": "user", "content": "Overview"}, {"role": "assistant", "content": "Summary"}]
    t2 = instance.prefetch("Followup on subsystem-1", messages=dialogue)
    assert t2.count("Distinct fact number ") == 4
    assert t2.count("### [chunk_id=") == 2
    instance.shutdown()


def test_same_turn_manual_recall_cache_and_invalidation(provider):
    fake = FakeClient(recall_texts=["Cached memory item"])
    instance, _ = provider({"auto_retain": False}, client=fake)

    instance.on_turn_start(1, "Check deployment")
    out1 = instance._tool_recall({"query": "  Deployment  Policy "})
    out2 = instance._tool_recall({"query": "deployment policy"})
    assert out1 == out2
    assert len(fake.recalls) == 1

    # Retain invalidates cache within the same turn.
    instance._tool_retain({"content": "Updated deployment policy"})
    instance._tool_recall({"query": "deployment policy"})
    assert len(fake.recalls) == 2

    # Next turn invalidates cache too.
    instance.on_turn_start(2, "Check again")
    instance._tool_recall({"query": "deployment policy"})
    assert len(fake.recalls) == 3
    instance.shutdown()


def test_telemetry_doc_match_keys_url_decoding_novel_hits_and_embedded_env():
    # URL-encoded single-colon URI doc_id from real Hindsight bank.
    keys = extract_doc_match_keys("hermes-memory:topics%2Fartifact-graph.md")
    assert "topics/artifact-graph.md" in keys
    assert "artifact-graph.md" in keys
    assert "artifact-graph" in keys

    # Single 4-char coincidence must NOT trigger novel_overlap; 1>=8 or 2>=5 MUST trigger.
    snap_short = TurnMemorySnapshot(
        auto_outcome="injected",
        gate_decision="bypass",
        gate_score=None,
        injected_facts=1,
        injected_chunks=0,
        injected_docs=1,
        injected_chars=50,
        fact_term_sets=(extract_distinctive_terms("code base uses port 8080"),),
        doc_match_keys=(keys,),
    )
    util_noise = score_turn_utilization(
        snap_short,
        [keys],
        user_content="Tell me about setup",
        assistant_content="Check the port setting.",
        tool_call_lines=[],
    )
    assert util_noise["facts_novel_hits"] == 0
    assert util_noise["used_signal"] == "none"

    util_prov = score_turn_utilization(
        snap_short,
        [keys],
        user_content="Tell me about setup",
        assistant_content="Per topics/artifact-graph.md, the service runs on 8080.",
        tool_call_lines=[],
    )
    assert util_prov["doc_hits_turn"] == 1
    assert util_prov["used_signal"] == "provenance"

    # Embedded daemon env passthrough includes the 3 new tuning keys.
    env = _build_embedded_profile_env(
        {
            "decision_model_max_request_tokens": 52000,
            "recall_decision_model_dedup_top_k": 25,
            "reranker_max_candidates_mid": 120,
        }
    )
    assert env["HINDSIGHT_API_DECISION_MODEL_MAX_REQUEST_TOKENS"] == "52000"
    assert env["HINDSIGHT_API_RECALL_DECISION_MODEL_DEDUP_TOP_K"] == "25"
    assert env["HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID"] == "120"
