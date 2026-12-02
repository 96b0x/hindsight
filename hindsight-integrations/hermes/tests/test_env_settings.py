"""Settings a profile can give through its environment (``.env``) when it has no
``hindsight/config.json``: the retain label, both status-line indicators and synchronous recall."""

import json

import hindsight_hermes as plugin
import pytest
from conftest import SECRETS, FakeClient


def _provider_from_env(monkeypatch, **env) -> plugin.HindsightMemoryProvider:
    SECRETS.update({"HINDSIGHT_MODE": "cloud", "HINDSIGHT_API_KEY": "test-key", **env})
    instance = plugin.HindsightMemoryProvider()
    monkeypatch.setattr(instance, "_new_cloud_client", lambda: FakeClient())
    monkeypatch.setattr(plugin, "_check_api_supports_update_mode_append", lambda *a, **k: True)
    instance.initialize("session-1")
    return instance


def test_the_environment_sets_the_retain_label_the_indicators_and_sync_recall(hermes_env, monkeypatch):
    instance = _provider_from_env(
        monkeypatch,
        HINDSIGHT_RETAIN_CONTEXT="conversation between the support bot and a customer",
        HINDSIGHT_RETAIN_INDICATOR="false",
        HINDSIGHT_RECALL_INDICATOR="0",
        HINDSIGHT_RECALL_SYNC="true",
    )
    assert instance._retain_context == "conversation between the support bot and a customer"
    assert instance._retain_indicator is False
    assert instance._recall_indicator is False
    assert instance._recall_sync is True
    instance.shutdown()


def test_unset_variables_keep_the_defaults(hermes_env, monkeypatch):
    instance = _provider_from_env(monkeypatch)
    assert instance._retain_context == plugin._RETAIN_CONTEXT_DEFAULT
    assert instance._retain_indicator is True
    assert instance._recall_indicator is True
    assert instance._recall_sync is True
    instance.shutdown()


def test_flags_read_the_usual_spellings():
    for value, expected in {
        "true": True,
        "TRUE": True,
        "1": True,
        "yes": True,
        "on": True,
        "false": False,
        "0": False,
        "no": False,
        "off": False,
    }.items():
        SECRETS["HINDSIGHT_RECALL_SYNC"] = value
        assert plugin._scoped_flag("HINDSIGHT_RECALL_SYNC", not expected) is expected
    SECRETS.pop("HINDSIGHT_RECALL_SYNC")
    assert plugin._scoped_flag("HINDSIGHT_RECALL_SYNC", True) is True


def test_a_config_file_still_takes_precedence(provider):
    SECRETS.update({"HINDSIGHT_RECALL_SYNC": "true", "HINDSIGHT_RETAIN_INDICATOR": "false"})
    instance, _ = provider({"recall_sync": False})
    assert instance._recall_sync is False
    assert instance._retain_indicator is True
    instance.shutdown()


@pytest.mark.parametrize("routed,expected_key", [(True, "profile-key"), (False, "shared-key"), (None, "shared-key")])
def test_a_routed_profile_never_reads_the_shared_config(hermes_env, monkeypatch, routed, expected_key):
    """#6754: a routed profile fell back to the process user's ~/.hindsight/config.json. None is a
    Hermes older than v2026.9.21, which can't tell and keeps the legacy lookup."""
    shared = hermes_env / ".hindsight" / "config.json"
    shared.parent.mkdir()
    shared.write_text(json.dumps({"mode": "cloud", "apiKey": "shared-key"}))
    SECRETS["HINDSIGHT_API_KEY"] = "profile-key"
    if routed is not None:
        monkeypatch.setattr(plugin._secret_scope, "serves_routed_profile", lambda: routed, raising=False)

    assert plugin._load_config()["apiKey"] == expected_key


def test_v5_semantic_and_openrouter_settings_materialize_and_reuse_llm_key(tmp_path, monkeypatch):
    from pathlib import Path
    from hindsight_hermes import embedded

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = {
        "profile": "hermes-v5",
        "llm_provider": "openrouter",
        "llm_model": "openai/gpt-6-luna",
        "llm_base_url": "https://openrouter.ai/api/v1",
        "llm_api_key": "sk-or-test-123",
        "retain_chunk_strategy": "semantic_decision",
        "retain_chunk_min_chars": 250,
        "retain_chunk_max_chars": 4500,
        "retain_chunk_split_threshold": 0.55,
        "retain_chunk_separate_frontmatter": True,
        "embeddings_provider": "openai",
        "embeddings_model": "google/gemini-embedding-2",
        "embeddings_base_url": "https://openrouter.ai/api/v1",
        "embeddings_dimensions": 1536,
        "decision_model_provider": "typesafe",
        "decision_model_model": "typesafe/jev-1.14",
        "decision_model_base_url": "https://openrouter.ai/api",
        "reranker_provider": "decision_model",
        "recall_stitch_adjacent_chunks": True,
    }
    env_path = embedded._materialize_embedded_profile_env(config)
    written = embedded._load_simple_env(env_path)
    assert written["HINDSIGHT_API_RETAIN_CHUNK_STRATEGY"] == "semantic_decision"
    assert written["HINDSIGHT_API_RETAIN_CHUNK_MAX_CHARS"] == "4500"
    assert written["HINDSIGHT_API_RETAIN_CHUNK_SEPARATE_FRONTMATTER"] == "true"
    assert written["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == "google/gemini-embedding-2"
    assert written["HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS"] == "1536"
    assert written["HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY"] == "sk-or-test-123"
    assert written["HINDSIGHT_API_DECISION_MODEL_PROVIDER"] == "typesafe"
    assert written["HINDSIGHT_API_DECISION_MODEL_MODEL"] == "typesafe/jev-1.14"
    assert written["HINDSIGHT_API_DECISION_MODEL_API_KEY"] == "sk-or-test-123"
    assert written["HINDSIGHT_API_RERANKER_PROVIDER"] == "decision_model"
    assert written["HINDSIGHT_API_RECALL_STITCH_ADJACENT_CHUNKS"] == "true"
    assert embedded._profile_env_drifted(config) is False


def test_omitted_v5_keys_preserve_hand_edited_profile_env_without_drift(tmp_path, monkeypatch):
    from pathlib import Path
    from hindsight_hermes import embedded

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = {
        "profile": "hermes",
        "llm_provider": "openrouter",
        "llm_model": "openai/gpt-6-luna",
        "llm_base_url": "https://openrouter.ai/api/v1",
        "llm_api_key": "sk-or-test-456",
    }
    env_path = embedded._embedded_profile_env_path(config)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    built = embedded._build_embedded_profile_env(config)
    built["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] = "google/gemini-embedding-2"
    built["HINDSIGHT_API_RETAIN_CHUNK_STRATEGY"] = "semantic_decision"
    env_path.write_text("".join(f"{k}={v}\n" for k, v in built.items()), encoding="utf-8")

    assert embedded._profile_env_drifted(config) is False
    embedded._materialize_embedded_profile_env(config)
    reloaded = embedded._load_simple_env(env_path)
    assert reloaded["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == "google/gemini-embedding-2"
    assert reloaded["HINDSIGHT_API_RETAIN_CHUNK_STRATEGY"] == "semantic_decision"
