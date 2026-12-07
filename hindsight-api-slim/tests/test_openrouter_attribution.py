"""OpenRouter app attribution defaults (#6888)."""

import pytest

from hindsight_api.engine.decision_model import DecisionModel
from hindsight_api.engine.embeddings import OpenAIEmbeddings
from hindsight_api.engine.providers.openai_compatible_headers import OPENROUTER_ATTRIBUTION_HEADERS
from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM


def _headers(
    provider: str,
    default_headers: dict[str, str] | None = None,
    *,
    base_url: str = "https://example.test/v1",
) -> dict[str, str]:
    llm = OpenAICompatibleLLM(
        provider=provider,
        api_key="test-key",
        base_url=base_url,
        model="m",
        default_headers=default_headers,
    )
    return dict(llm._client.default_headers)


def test_openrouter_sends_hindsight_attribution_by_default():
    headers = _headers("openrouter")
    for name, value in OPENROUTER_ATTRIBUTION_HEADERS.items():
        assert headers[name] == value


def test_openai_provider_pointed_at_openrouter_sends_attribution():
    headers = _headers("openai", base_url="https://openrouter.ai/api/v1")
    for name, value in OPENROUTER_ATTRIBUTION_HEADERS.items():
        assert headers[name] == value


def test_any_operator_attribution_header_replaces_all_defaults():
    for own in ({"x-title": "Mine"}, {"HTTP-Referer": "https://mine.test"}, {"X-OpenRouter-Title": "Mine"}):
        headers = _headers("openrouter", own)
        assert "Hindsight" not in headers.values()
        assert OPENROUTER_ATTRIBUTION_HEADERS["HTTP-Referer"] not in headers.values()


def test_other_providers_get_no_openrouter_headers():
    headers = _headers("openai")
    assert not set(OPENROUTER_ATTRIBUTION_HEADERS) & set(headers)


@pytest.mark.asyncio
async def test_openrouter_embeddings_send_hindsight_attribution():
    or_emb = OpenAIEmbeddings(
        api_key="test-key",
        model="google/gemini-embedding-2",
        base_url="https://openrouter.ai/api/v1",
        dimensions=1536,
    )
    await or_emb.initialize()
    or_headers = dict(or_emb._loop_client().default_headers)
    for name, value in OPENROUTER_ATTRIBUTION_HEADERS.items():
        assert or_headers[name] == value

    other_emb = OpenAIEmbeddings(
        api_key="test-key",
        model="text-embedding-3-small",
        base_url="https://example.test/v1",
        dimensions=1536,
    )
    await other_emb.initialize()
    other_headers = dict(other_emb._loop_client().default_headers)
    assert not set(OPENROUTER_ATTRIBUTION_HEADERS) & set(other_headers)


def test_openrouter_decision_model_sends_hindsight_attribution():
    or_dm = DecisionModel(
        provider="typesafe",
        api_key="test-key",
        model="typesafe/jev-1.14",
        base_url="https://openrouter.ai/api",
        timeout=30.0,
        max_concurrent=4,
        max_request_tokens=26_000,
    )
    for name, value in OPENROUTER_ATTRIBUTION_HEADERS.items():
        assert or_dm._session._headers[name] == value

    direct_dm = DecisionModel(
        provider="typesafe",
        api_key="test-key",
        model="typesafe/jev-1.14",
        base_url="https://api.typesafe.ai",
        timeout=30.0,
        max_concurrent=4,
        max_request_tokens=26_000,
    )
    assert not set(OPENROUTER_ATTRIBUTION_HEADERS) & set(direct_dm._session._headers)
