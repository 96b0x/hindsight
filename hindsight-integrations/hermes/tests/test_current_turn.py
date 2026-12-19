"""Public provider lifecycle regressions; Hermes loader coverage is separate.

The shared upstream conftest simulates Hermes. These tests use the actual plugin
and, for evidence, actual SDK models; no live credentials/services are needed.
"""

import asyncio
import json
import sys
import threading
from types import SimpleNamespace

import pytest
from conftest import FakeClient, FakeRecallResponse
from hindsight_client_api.models.chunk_data import ChunkData
from hindsight_client_api.models.recall_result import RecallResult
from hindsight_client_api.models.recall_scores import RecallScores

import hindsight_hermes as plugin
from hindsight_hermes.compiler import build_recall_query


def install_aux(monkeypatch, callback):
    monkeypatch.setattr(sys.modules["agent.memory_provider"], "call_auxiliary_task", callback, raising=False)


def completion(payload):
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_current_request_dialogue_and_default_sync_do_not_queue(provider, monkeypatch):
    calls = []

    def auxiliary(*, task, messages, temperature, max_tokens):
        calls.append(json.loads(messages[1]["content"]))
        assert task == "memory_context"
        assert temperature == 0 and max_tokens == 1200
        return completion({"current_state_ids": ["M0001"]})

    install_aux(monkeypatch, auxiliary)
    instance, fake = provider({"context_compiler": True}, client=FakeClient(recall_texts=["exact evidence"]))
    history = [
        {"role": "system", "content": "discard system"},
        {
            "role": " User ",
            "content": [{"type": "text", "text": "earlier request"}, {"type": "image_url", "image_url": "opaque"}],
        },
        {"role": "assistant", "content": [{"type": "output_text", "text": "earlier answer"}]},
        {"role": "tool", "content": "discard tool"},
    ]
    snapshot = json.dumps(history)
    instance.on_turn_start(1, "  explain this decision  ")
    block = instance.prefetch("  explain this decision  ", session_id="session-1", messages=history)
    instance.queue_prefetch("previous turn")
    assert len(fake.recalls) == 1 and instance._prefetch_thread is None
    query = fake.recalls[0]["query"]
    assert query.startswith("CURRENT USER REQUEST:\nexplain this decision")
    assert "USER: earlier request" in query and "ASSISTANT: earlier answer" in query
    assert "opaque" not in query and "discard" not in query
    assert calls[0]["current_user_request"] == "explain this decision"
    assert calls[0]["recent_dialogue"] == [
        {"role": "user", "content": "earlier request"},
        {"role": "assistant", "content": "earlier answer"},
    ]
    assert json.dumps(history) == snapshot
    assert "exact evidence" in block and instance.recall_status().count == 1
    instance.shutdown()


@pytest.mark.parametrize(
    "query", [None, "", " \n\t", [], [{"type": "image_url", "image_url": "opaque"}], {"text": "opaque"}]
)
@pytest.mark.parametrize("sync", [True, False])
def test_no_usable_content_never_retrieves_compiles_or_joins(provider, monkeypatch, query, sync):
    instance, fake = provider({"recall_sync": sync, "context_compiler": True})
    install_aux(monkeypatch, lambda **kw: pytest.fail("compiler must not run"))
    monkeypatch.setattr(instance, "_join_prefetch", lambda *a, **kw: pytest.fail("blank input must not join"))
    instance.on_turn_start(1, "")
    assert instance.prefetch(query, messages=[{"role": "user", "content": "old useful request"}]) == ""
    instance.queue_prefetch(query)
    assert not fake.recalls and instance.recall_status() is None
    # Undo the join assertion before the normal shutdown lifecycle.
    monkeypatch.undo()
    instance.shutdown()


@pytest.mark.parametrize(
    "response",
    [
        "not-json",
        "null",
        "[]",
        '{"current_state_ids": "M0001"}',
        '{"current_state_ids": [null]}',
        '{"current_state_ids": [{}]}',
        '{"current_state_ids": ["UNKNOWN"]}',
        '{"current_state_ids": ["M0001"], "conflicts": [{"ids": 7}]}',
    ],
)
def test_bad_compiler_output_falls_back_to_original_evidence(provider, monkeypatch, response):
    install_aux(monkeypatch, lambda **kw: completion(response))
    instance, _ = provider({"context_compiler": True}, client=FakeClient(recall_texts=["first fact", "second fact"]))
    instance.on_turn_start(1, "request")
    text = instance.prefetch("request")
    assert "ranked for this request" in text
    assert text.index("first fact") < text.index("second fact")
    assert instance.recall_status().count == 2
    instance.shutdown()


@pytest.mark.parametrize("error", [TimeoutError, RuntimeError, ValueError])
def test_compiler_error_is_ranked_fallback(provider, monkeypatch, error):
    def fail(**kw):
        raise error("private provider detail")

    install_aux(monkeypatch, fail)
    instance, _ = provider({"context_compiler": True}, client=FakeClient(recall_texts=["original"]))
    assert "original" in instance.prefetch("request")
    assert instance.recall_status().count == 1
    instance.shutdown()


def test_no_data_and_retrieval_failure_skip_compiler(provider, monkeypatch, caplog):
    install_aux(monkeypatch, lambda **kw: pytest.fail("no candidates"))
    instance, _ = provider({"context_compiler": True})
    assert instance.prefetch("private query") == ""

    class Broken(FakeClient):
        async def arecall(self, **kw):
            raise TimeoutError("private query and credential must not be logged")

    broken, _ = provider({"context_compiler": True}, client=Broken())
    assert broken.prefetch("private query") == ""
    assert broken.recall_status() is None
    assert "private query" not in caplog.text
    instance.shutdown()
    broken.shutdown()


def test_exact_source_provenance_survives_and_compiler_cannot_add_it(provider, monkeypatch):
    fact = RecallResult(
        id="fact-id",
        text="  EXACT fact\nwith newline.  ",
        type="observation",
        context="source context",
        occurred_start="2026-08-29T03:00:00+03:00",
        occurred_end="2026-08-30T00:00:00Z",
        mentioned_at="2026-08-31T00:00:00Z",
        document_id="document-id",
        chunk_id="chunk-id",
        metadata={"source": "original-source", "source_path": "original/path", "notes": "source-owned note"},
        tags=["original-tag"],
        source_fact_ids=["original-fact-id"],
        scores=RecallScores(final=0.0, reranker=0.9),
    )

    class Client(FakeClient):
        async def arecall(self, **kw):
            return SimpleNamespace(results=[fact, RecallResult(id="second", text="second original")])

    def auxiliary(**kw):
        request = json.loads(kw["messages"][1]["content"])
        assert request["candidates"][0]["text"] == fact.text
        assert request["candidates"][0]["tags"] == fact.tags
        return completion(
            {
                "current_state_ids": ["M0001", "M0002", "forged-id"],
                "conflicts": [{"ids": ["M0001", "M0002", "forged-id"], "note": "invented claim"}],
                "deep_source_ids": ["M0001", "forged-id"],
                "tags": ["invented-tag"],
                "metadata": {"source": "invented-source"},
                "text": "invented fact",
            }
        )

    install_aux(monkeypatch, auxiliary)
    instance, _ = provider({"context_compiler": True}, client=Client())
    text = instance.prefetch("current request")
    for value in [
        fact.text,
        "fact-id",
        "source context",
        fact.occurred_start,
        fact.occurred_end,
        fact.mentioned_at,
        "document-id",
        "chunk-id",
        "original-source",
        "original/path",
        "source-owned note",
        "original-tag",
        "original-fact-id",
        '"final": 0.0',
        '"reranker": 0.9',
    ]:
        assert value in text
    assert "invented" not in text and "forged-id" not in text
    assert "Potential conflict" in text and instance.recall_status().count == 2
    assert fact.text == "  EXACT fact\nwith newline.  "
    instance.shutdown()


@pytest.mark.parametrize("boundary", ["new_prefetch", "new_turn", "switch", "rewind", "shutdown", "deadline"])
@pytest.mark.parametrize("blocked_phase", ["recall", "compiler"])
def test_late_completion_cannot_publish_across_boundary(provider, monkeypatch, boundary, blocked_phase):
    entered, release = threading.Event(), threading.Event()
    returned = []
    clock = [100.0]
    monkeypatch.setattr(plugin, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Client(FakeClient):
        async def arecall(self, **kw):
            old = "old request" in kw["query"]
            if old and blocked_phase == "recall":
                entered.set()
                assert await asyncio.to_thread(release.wait, 5)
            return FakeRecallResponse(["old evidence" if old else "fresh evidence"])

    def auxiliary(**kw):
        request = json.loads(kw["messages"][1]["content"])
        if request["current_user_request"] == "old request" and blocked_phase == "compiler":
            entered.set()
            assert release.wait(5)
        return completion({"current_state_ids": ["M0001"]})

    install_aux(monkeypatch, auxiliary)
    instance, _ = provider({"context_compiler": True}, client=Client())
    instance.on_turn_start(1, "old request")
    worker = threading.Thread(target=lambda: returned.append(instance.prefetch("old request")))
    worker.start()
    try:
        assert entered.wait(5)
        if boundary == "new_prefetch":
            assert "fresh evidence" in instance.prefetch("new request")
        elif boundary == "new_turn":
            instance.on_turn_start(2, "")  # host skips recall on this turn
        elif boundary in {"switch", "rewind"}:
            instance.on_session_switch("session-2" if boundary == "switch" else "session-1", rewound=True)
        elif boundary == "shutdown":
            instance.shutdown()
        elif boundary == "deadline":
            clock[0] += instance.prefetch_timeout_seconds + 1
        status_before = instance.recall_status()
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and returned == [""]
    assert instance.recall_status() == status_before
    if boundary != "shutdown":
        instance.shutdown()


def test_empty_new_legacy_result_replaces_prior_result(provider):
    class Client(FakeClient):
        async def arecall(self, **kw):
            return FakeRecallResponse(["stale"] if kw["query"] == "old" else [])

    instance, _ = provider({"recall_sync": False, "prefetch_waits_for_retain": False}, client=Client())
    instance.queue_prefetch("old")
    instance._prefetch_thread.join(5)
    instance.queue_prefetch("new")
    instance._prefetch_thread.join(5)
    assert instance.prefetch("next") == "" and instance.recall_status() is None
    instance.shutdown()


def test_budget_covers_request_and_compiler_and_legacy_uses_host_budget(provider):
    instance, _ = provider({"timeout": 300})
    assert instance.prefetch_timeout_seconds == 390
    legacy, _ = provider({"recall_sync": False})
    assert legacy.prefetch_timeout_seconds is None
    instance.shutdown()
    legacy.shutdown()


def test_dialogue_bounds_preserve_roles_and_current_request():
    for budget in range(1, 150):
        text = build_recall_query("current", [{"role": "assistant", "content": "a" * 1000}], max_chars=budget)
        assert len(text) <= budget
        if "RECENT DIALOGUE" in text:
            assert "ASSISTANT: " in text
    text = build_recall_query("current", [{"role": "assistant", "content": "x" * 10000}], max_chars=0)
    assert len(text) < 2200


def test_current_turn_keeps_multibank_partial_failure_filtering_and_budget(provider, caplog):
    calls = []

    class Client(FakeClient):
        async def arecall(self, **kw):
            calls.append(kw)
            bank = kw["bank_id"]
            if bank == "down":
                raise RuntimeError("private query must not appear in diagnostics")
            facts = ["shared evidence", f"{bank} evidence"]
            return SimpleNamespace(
                results=[
                    RecallResult(id=f"{bank}-{i}", text=text, scores=RecallScores(final=0.9, reranker=0.9))
                    for i, text in enumerate(facts)
                ]
                + [RecallResult(id="low", text="below floor", scores=RecallScores(final=0.1, reranker=0.1))]
            )

    instance, _ = provider(
        {
            "bank_id": "primary",
            "additional_banks": ["down"],
            "recall_additional_banks": ["vault"],
            "recall_max_tokens": 123,
            "recall_min_scores": {"reranker": 0.5},
        },
        client=Client(),
    )
    text = instance.prefetch("private query")
    assert text.count("shared evidence") == 1
    assert text.index("primary evidence") < text.index("vault evidence")
    assert "below floor" not in text and instance.recall_status().count == 3
    assert {call["bank_id"] for call in calls} == {"primary", "down", "vault"}
    assert all(call["max_tokens"] == 123 for call in calls)
    assert "private query" not in caplog.text
    instance.shutdown()


def test_malformed_content_blocks_do_not_stringify_unknown_data(provider):
    instance, fake = provider()
    malformed = [{"type": {}, "text": "not text"}, {"type": [], "text": "not text"}]
    assert instance.prefetch(malformed) == "" and not fake.recalls
    instance.shutdown()


def test_dialogue_snapshot_is_shared_by_retrieval_and_compiler(provider, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    history = [{"role": "assistant", "content": [{"type": "text", "text": "original dialogue"}]}]
    observed = []

    class Client(FakeClient):
        async def arecall(self, **kw):
            observed.append(kw["query"])
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
            return FakeRecallResponse(["fact"])

    def auxiliary(**kw):
        observed.append(json.loads(kw["messages"][1]["content"])["recent_dialogue"])
        return completion({"current_state_ids": ["M0001"]})

    install_aux(monkeypatch, auxiliary)
    instance, _ = provider({"context_compiler": True}, client=Client())
    result = []
    worker = threading.Thread(target=lambda: result.append(instance.prefetch("request", messages=history)))
    worker.start()
    try:
        assert entered.wait(5)
        history[0]["content"][0]["text"] = "changed in another turn"
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and result and "fact" in result[0]
    assert "ASSISTANT: original dialogue" in observed[0]
    assert observed[1] == [{"role": "assistant", "content": "original dialogue"}]
    instance.shutdown()


def test_empty_legacy_queue_invalidates_a_pending_result(provider):
    instance, _ = provider(
        {"recall_sync": False, "prefetch_waits_for_retain": False}, client=FakeClient(recall_texts=["old"])
    )
    instance.queue_prefetch("old request")
    instance._prefetch_thread.join(5)
    instance.queue_prefetch("")
    assert instance.prefetch("later request") == ""
    instance.shutdown()


def test_late_bank_success_cannot_clear_newer_turns_failure_cooldown(provider):
    entered, release = threading.Event(), threading.Event()
    vault_queries = []
    result = []

    class Client(FakeClient):
        async def arecall(self, **kw):
            if kw["bank_id"] == "vault":
                vault_queries.append(kw["query"])
                if "old request" in kw["query"]:
                    entered.set()
                    assert await asyncio.to_thread(release.wait, 5)
                    return FakeRecallResponse(["late vault success"])
                raise RuntimeError("vault unavailable")
            return FakeRecallResponse(["primary evidence"])

    instance, _ = provider({"recall_additional_banks": ["vault"]}, client=Client())
    worker = threading.Thread(target=lambda: result.append(instance.prefetch("old request")))
    worker.start()
    try:
        assert entered.wait(5)
        assert "primary evidence" in instance.prefetch("new request")
    finally:
        release.set()
        worker.join(5)
    assert result == [""] and not worker.is_alive()
    assert "primary evidence" in instance.prefetch("third request")
    assert len(vault_queries) == 2  # cooldown from the NEW request still applies
    instance.shutdown()


def test_recall_include_chunks_opt_in_wire_and_multibank_dedup(provider):
    default_instance, default_fake = provider()
    default_instance.prefetch("check default wire")
    assert "include_chunks" not in default_fake.recalls[0]
    assert "max_chunk_tokens" not in default_fake.recalls[0]
    default_instance.shutdown()

    calls = []

    class ChunkClient(FakeClient):
        async def arecall(self, **kw):
            calls.append(kw)
            if kw["bank_id"] == "primary":
                return SimpleNamespace(
                    results=[RecallResult(id="obs-1", text="consolidated summary", type="observation")],
                    chunks={
                        "c-shared": ChunkData(id="c-shared", text="exact verbatim paragraph 1", chunk_index=0),
                    },
                )
            return SimpleNamespace(
                results=[RecallResult(id="raw-2", text="vault fact", type="world", chunk_id="c-vault")],
                chunks={
                    "c-shared": ChunkData(id="c-shared", text="duplicate chunk text", chunk_index=0),
                    "c-vault": ChunkData(id="c-vault", text="vault verbatim detail", chunk_index=2, truncated=True),
                },
            )

    instance, _ = provider(
        {
            "bank_id": "primary",
            "recall_additional_banks": ["vault"],
            "recall_include_chunks": True,
            "recall_max_chunk_tokens": 2048,
        },
        client=ChunkClient(),
    )
    block = instance.prefetch("need exact details")
    assert all(c["include_chunks"] is True and c["max_chunk_tokens"] == 2048 for c in calls)
    assert "## Supporting source chunks" in block
    assert "exact verbatim paragraph 1" in block
    assert "duplicate chunk text" not in block
    assert "### [chunk_id=c-vault | chunk_index=2 | truncated=true]\nvault verbatim detail" in block
    assert instance.recall_status().count == 2

    tool_out = json.loads(instance.handle_tool_call("hindsight_recall", {"query": "need exact details"}))["result"]
    assert "1. consolidated summary" in tool_out
    assert "## Supporting source chunks" in tool_out
    assert "exact verbatim paragraph 1" in tool_out
    instance.shutdown()


def test_compiled_context_filters_unselected_raw_chunks_and_keeps_chunks_out_of_compiler_prompt(provider, monkeypatch):
    class ChunkClient(FakeClient):
        async def arecall(self, **kw):
            return SimpleNamespace(
                results=[
                    RecallResult(id="obs-1", text="observation summary", type="observation"),
                    RecallResult(id="raw-keep", text="selected raw fact", type="world", chunk_id="c-keep"),
                    RecallResult(id="raw-drop", text="unselected raw fact", type="world", chunk_id="c-drop"),
                ],
                chunks={
                    "c-obs": ChunkData(id="c-obs", text="SECRET_CHUNK_OBS_DETAIL", chunk_index=0),
                    "c-keep": ChunkData(id="c-keep", text="SECRET_CHUNK_KEEP_DETAIL", chunk_index=1),
                    "c-drop": ChunkData(id="c-drop", text="SECRET_CHUNK_DROP_DETAIL", chunk_index=2),
                },
            )

    def auxiliary(**kw):
        prompt_json = kw["messages"][1]["content"]
        assert "SECRET_CHUNK_" not in prompt_json
        return completion({"current_state_ids": ["M0001", "M0002"]})

    install_aux(monkeypatch, auxiliary)
    instance, _ = provider({"context_compiler": True, "recall_include_chunks": True}, client=ChunkClient())
    block = instance.prefetch("current question")
    assert "SECRET_CHUNK_OBS_DETAIL" in block
    assert "SECRET_CHUNK_KEEP_DETAIL" in block
    assert "SECRET_CHUNK_DROP_DETAIL" not in block
    assert instance.recall_status().count == 2
    instance.shutdown()


def test_min_scores_prevents_chunk_leak_on_filtered_results(provider):
    calls = []

    class FilteredClient(FakeClient):
        async def arecall(self, **kw):
            calls.append(kw["query"])
            if "off-topic" in kw["query"]:
                return SimpleNamespace(
                    results=[
                        RecallResult(
                            id="low",
                            text="noise",
                            type="observation",
                            scores=RecallScores(final=0.1, semantic=0.1, reranker=0.1),
                        )
                    ],
                    chunks={"c-noise": ChunkData(id="c-noise", text="noise chunk must not leak", chunk_index=0)},
                )
            return SimpleNamespace(
                results=[
                    RecallResult(
                        id="hi",
                        text="kept fact",
                        type="world",
                        chunk_id="c-hi",
                        scores=RecallScores(final=0.9, semantic=0.9, reranker=0.9),
                    ),
                    RecallResult(
                        id="lo",
                        text="dropped fact",
                        type="world",
                        chunk_id="c-lo",
                        scores=RecallScores(final=0.1, semantic=0.1, reranker=0.1),
                    ),
                ],
                chunks={
                    "c-hi": ChunkData(id="c-hi", text="kept chunk detail", chunk_index=0),
                    "c-lo": ChunkData(id="c-lo", text="dropped chunk detail", chunk_index=1),
                },
            )

    instance, _ = provider(
        {"recall_include_chunks": True, "recall_min_scores": {"semantic": 0.5}},
        client=FilteredClient(),
    )
    assert instance.prefetch("off-topic question") == ""
    assert instance.recall_status() is None
    on_topic = instance.prefetch("on-topic question")
    assert len(calls) == 2
    assert "kept chunk detail" in on_topic
    assert "dropped chunk detail" not in on_topic
    instance.shutdown()


def test_session_dedup_omits_repeat_chunks_and_resets_on_compress_and_switch(provider):
    class DedupClient(FakeClient):
        async def arecall(self, **kw):
            return SimpleNamespace(
                results=[
                    RecallResult(
                        id="mem-1",
                        text="First recalled fact.",
                        type="world",
                        document_id="doc-a.md",
                        chunk_id="chk-1",
                    )
                ],
                chunks={"chk-1": ChunkData(id="chk-1", text="FIRST CHUNK BODY", chunk_index=0)},
            )

    instance, _ = provider(
        {
            "context_compiler": True,
            "context_compiler_mode": "single_hop",
            "recall_include_chunks": True,
            "recall_session_dedup": True,
        },
        client=DedupClient(),
    )
    first = instance.prefetch("first question")
    assert "FIRST CHUNK BODY" in first
    # Second identical retrieval inside the same uncompacted session is suppressed completely.
    assert instance.prefetch("follow-up question") == ""
    assert instance.recall_status() is None

    # Pre-compress reset (even without checkpoint) re-enables hydration for surviving turns.
    instance.on_pre_compress([], require_checkpoint=False)
    after_compress = instance.prefetch("question after compression")
    assert "FIRST CHUNK BODY" in after_compress

    # Session switch also clears dedup state.
    instance.on_session_switch("session-new", reset=True)
    after_switch = instance.prefetch("question in new session")
    assert "FIRST CHUNK BODY" in after_switch
    instance.shutdown()


def test_turn_gate_lenient_on_turn1_and_gates_turn2(provider, monkeypatch):
    import io

    recall_queries = []
    gate_calls = []
    next_noul = [0.10]

    class GateClient(FakeClient):
        async def arecall(self, **kw):
            recall_queries.append(kw["query"])
            return SimpleNamespace(
                results=[
                    RecallResult(id="mem-1", text="Project stack fact", type="world", document_id="stack.md"),
                ],
                chunks={},
            )

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        gate_calls.append(json.loads(req.data.decode("utf-8")))
        return _Resp(json.dumps({"answers": {"needs_memory": {"noul": next_noul[0]}}}).encode("utf-8"))

    monkeypatch.setattr(plugin.urllib.request, "urlopen", fake_urlopen)
    instance, _ = provider(
        {
            "recall_turn_gate": True,
            "recall_turn_gate_threshold": 0.25,
            "decision_model_api_key": "test-key",
        },
        client=GateClient(),
    )
    # Turn 1 (no prior messages) bypasses gate completely.
    t1 = instance.prefetch("What stack do we use?", messages=[])
    assert "Project stack fact" in t1
    assert len(gate_calls) == 0 and len(recall_queries) == 1

    # Turn 2 with local follow-up below threshold skips recall.
    dialogue = [{"role": "user", "content": "What stack do we use?"}, {"role": "assistant", "content": "Python."}]
    t2 = instance.prefetch("Fix the syntax error on line 4", messages=dialogue)
    assert t2 == ""
    assert len(gate_calls) == 1 and len(recall_queries) == 1

    # Turn 2+ above threshold runs recall normally.
    next_noul[0] = 0.82
    t3 = instance.prefetch("What did we decide on deployment?", messages=dialogue)
    assert "Project stack fact" in t3
    assert len(gate_calls) == 2 and len(recall_queries) == 2
    instance.shutdown()


def test_turn_gate_openrouter_attribution_and_decision_logging(provider, monkeypatch, caplog):
    import io
    import logging

    captured_headers = []
    next_behavior = [{"noul": 0.12}]

    class GateClient(FakeClient):
        async def arecall(self, **kw):
            return SimpleNamespace(
                results=[RecallResult(id="mem-1", text="Fact", type="world", document_id="doc.md")],
                chunks={},
            )

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        captured_headers.append({k.lower(): v for k, v in req.header_items()})
        behavior = next_behavior[0]
        if isinstance(behavior, Exception):
            raise behavior
        return _Resp(json.dumps({"answers": {"needs_memory": behavior}}).encode("utf-8"))

    monkeypatch.setattr(plugin.urllib.request, "urlopen", fake_urlopen)
    dialogue = [{"role": "user", "content": "Prior ask"}, {"role": "assistant", "content": "Prior reply"}]

    # OpenRouter endpoint attaches Hindsight attribution headers and logs bypass/skip/allow/fail-open without leaking query text.
    instance, _ = provider(
        {
            "recall_turn_gate": True,
            "recall_turn_gate_threshold": 0.25,
            "decision_model_base_url": "https://openrouter.ai/api",
            "decision_model_api_key": "test-key",
        },
        client=GateClient(),
    )
    with caplog.at_level(logging.INFO, logger=plugin.logger.name):
        instance.prefetch("SECRET_TURN1_TOKEN", messages=[])
        instance.prefetch("SECRET_SKIP_TOKEN", messages=dialogue)
        next_behavior[0] = {"noul": 0.88}
        instance.prefetch("SECRET_ALLOW_TOKEN", messages=dialogue)
        next_behavior[0] = RuntimeError("boom")
        instance.prefetch("SECRET_FAIL_TOKEN", messages=dialogue)

    assert len(captured_headers) == 3
    for hdrs in captured_headers:
        assert hdrs.get("http-referer") == "https://github.com/vectorize-io/hindsight"
        assert hdrs.get("x-openrouter-title") == "Hindsight"

    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "decision=bypass reason=first_turn" in joined
    assert "decision=skip score=0.1200 threshold=0.25" in joined
    assert "decision=allow score=0.8800 threshold=0.25" in joined
    assert "decision=allow_fail_open reason=RuntimeError" in joined
    for secret in ("SECRET_TURN1_TOKEN", "SECRET_SKIP_TOKEN", "SECRET_ALLOW_TOKEN", "SECRET_FAIL_TOKEN"):
        assert secret not in joined
    instance.shutdown()

    # Non-OpenRouter endpoint omits OpenRouter attribution headers.
    captured_headers.clear()
    next_behavior[0] = {"noul": 0.75}
    direct_instance, _ = provider(
        {
            "recall_turn_gate": True,
            "recall_turn_gate_threshold": 0.25,
            "decision_model_base_url": "https://api.typesafe.ai",
            "decision_model_api_key": "test-key",
        },
        client=GateClient(),
    )
    direct_instance.prefetch("Direct question", messages=dialogue)
    assert len(captured_headers) == 1
    assert "http-referer" not in captured_headers[0]
    assert "x-openrouter-title" not in captured_headers[0]
    direct_instance.shutdown()


def test_auto_recall_telemetry_jsonl_utilization_tools_and_pre_compress(provider, monkeypatch, caplog, tmp_path):
    import io
    import logging
    import stat

    monkeypatch.setattr(plugin, "get_hermes_home", lambda: tmp_path)

    next_noul = [0.10]

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        return _Resp(
            json.dumps(
                {
                    "answers": {"needs_memory": {"noul": next_noul[0]}},
                    "usage": {"input_tokens": 312},
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(plugin.urllib.request, "urlopen", fake_urlopen)

    class RichClient(FakeClient):
        async def arecall(self, **kw):
            return SimpleNamespace(
                results=[
                    RecallResult(
                        id="mem-1",
                        text="Service billing-v3 enforces rotation-90d policy inside vault-prod cluster.",
                        type="world",
                        document_id="topics/billing-rotation.md",
                        chunk_id="chk-1",
                        scores=RecallScores(final=0.91, reranker=0.91, semantic=0.82),
                    ),
                    RecallResult(
                        id="mem-2",
                        text="Canary rollout uses canary-east region with rollback-check script.",
                        type="experience",
                        document_id="topics/deploy-canary.md",
                        chunk_id="chk-2",
                        scores=RecallScores(final=0.72, reranker=0.72, semantic=0.70),
                    ),
                ],
                chunks={
                    "chk-1": ChunkData(
                        id="chk-1", text="Full chunk details for billing-v3 rotation-90d vault-prod", chunk_index=0
                    ),
                    "chk-2": ChunkData(
                        id="chk-2", text="Full chunk details for canary-east rollback-check", chunk_index=0
                    ),
                },
            )

        async def areflect(self, **kw):
            return SimpleNamespace(text="Synthesized reflection output.")

    instance, _ = provider(
        {
            "context_compiler": True,
            "context_compiler_mode": "single_hop",
            "recall_include_chunks": True,
            "recall_session_dedup": True,
            "recall_turn_gate": True,
            "recall_turn_gate_threshold": 0.25,
            "decision_model_base_url": "https://openrouter.ai/api",
            "decision_model_api_key": "test-key",
            "auto_retain": False,
        },
        client=RichClient(),
    )

    with caplog.at_level(logging.INFO, logger=plugin.logger.name):
        # Turn 1: auto-recall injects 2 facts + 2 chunks; reply only echoes user words -> used=none.
        instance.on_turn_start(1, "Explain our quarterly invoice process")
        block1 = instance.prefetch("Explain our quarterly invoice process", messages=[])
        assert "billing-v3" in block1
        instance.sync_turn(
            "Explain our quarterly invoice process",
            "Our quarterly invoice process handles customer statements cleanly.",
            messages=[],
        )

        # Turn 2: gate skips (0.10 < 0.25), then agent manually calls hindsight_recall -> manual_after_skip=1.
        dialogue = [{"role": "user", "content": "Prior"}, {"role": "assistant", "content": "Reply"}]
        instance.on_turn_start(2, "Check billing policy details")
        assert instance.prefetch("Check billing policy details", messages=dialogue) == ""
        tool_out = instance._tool_recall({"query": "billing rotation"})
        assert "billing-v3" in tool_out
        reflect_out = instance._tool_reflect({"query": "billing trends"})
        assert "Synthesized" in reflect_out
        instance.sync_turn(
            "Check billing policy details",
            "Per topics/billing-rotation.md, billing-v3 requires rotation-90d in vault-prod.",
            messages=[],
        )

        # Pre-compress resets session dedup and logs cleared counts.
        instance.on_pre_compress([{"role": "user", "content": "hi"}], require_checkpoint=False)

        # Turn 3: after pre-compress reset, gate allows (0.88) -> re-injects facts, reply uses both provenance + novel overlap.
        next_noul[0] = 0.88
        instance.on_turn_start(3, "How should we rotate credentials?")
        block3 = instance.prefetch("How should we rotate credentials?", messages=dialogue)
        assert "billing-v3" in block3
        instance.sync_turn(
            "How should we rotate credentials?",
            "Follow topics/billing-rotation.md: billing-v3 runs rotation-90d against vault-prod.",
            messages=[],
        )

    instance.shutdown()

    tel_path = tmp_path / "logs" / "hindsight_telemetry.jsonl"
    assert tel_path.exists()
    assert stat.S_IMODE(tel_path.stat().st_mode) == 0o600

    raw_jsonl = tel_path.read_text(encoding="utf-8")
    # Strict privacy: zero query text, memory excerpts, assistant text, or filenames in JSONL.
    for private_token in (
        "quarterly invoice",
        "billing-v3",
        "rotation-90d",
        "vault-prod",
        "topics/billing-rotation.md",
        "Synthesized reflection",
    ):
        assert private_token not in raw_jsonl

    events = [json.loads(line) for line in raw_jsonl.strip().splitlines()]
    kinds = [e["kind"] for e in events]
    assert "turn_gate" in kinds
    assert "auto_recall" in kinds
    assert "tool_call" in kinds
    assert "pre_compress" in kinds
    assert "turn_utilization" in kinds

    auto_events = [e for e in events if e["kind"] == "auto_recall"]
    assert auto_events[0]["outcome"] == "injected"
    assert auto_events[0]["kept_facts"] == 2
    assert auto_events[0]["kept_chunks"] == 2
    assert auto_events[0]["top1"] == pytest.approx(0.91)
    assert auto_events[1]["outcome"] == "gate_skip"

    gate_events = [e for e in events if e["kind"] == "turn_gate"]
    assert any(e["decision"] == "skip" and e["input_tokens"] == 312 for e in gate_events)

    tool_events = [e for e in events if e["kind"] == "tool_call"]
    recall_ev = next(e for e in tool_events if e["tool"] == "hindsight_recall")
    assert recall_ev["after_gate_skip"] is True
    assert recall_ev["results"] == 2 and recall_ev["chunks"] == 2

    pre_ev = next(e for e in events if e["kind"] == "pre_compress")
    assert pre_ev["cleared_facts"] == 2
    assert pre_ev["cleared_chunks"] == 2
    assert pre_ev["cleared_docs"] == 2

    util_events = [e for e in events if e["kind"] == "turn_utilization"]
    assert len(util_events) == 3
    assert util_events[0]["used_signal"] == "none"
    assert util_events[1]["manual_after_skip"] is True
    assert util_events[1]["doc_hits_session"] >= 1
    assert util_events[2]["used_signal"] == "both"
    assert util_events[2]["doc_hits_turn"] >= 1
    assert util_events[2]["facts_novel_hits"] >= 1

    log_blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "Hindsight auto-recall: outcome=injected" in log_blob
    assert "Hindsight tool_call: tool=hindsight_recall" in log_blob
    assert "Hindsight pre-compress dedup reset: cleared_facts=2" in log_blob
    assert "Hindsight turn utilization:" in log_blob
    assert "billing-v3" not in log_blob
    assert "topics/billing-rotation.md" not in log_blob
