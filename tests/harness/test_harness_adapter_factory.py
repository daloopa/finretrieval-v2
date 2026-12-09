"""Alias / model-ID resolution and adapter selection by provider."""

import pytest

from finretrieval_v2.harness.collection.collectors.harness.adapters import (
    MODEL_REGISTRY,
    create_adapter,
    find_model_config,
)
from finretrieval_v2.harness.collection.collectors.harness.adapters.anthropic import AnthropicAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.openai import OpenAIAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.openrouter import OpenRouterAdapter


@pytest.mark.parametrize(
    ("alias", "adapter_cls"),
    [
        ("opus-5.5", AnthropicAdapter),
        ("gpt-6-sol", OpenAIAdapter),
        ("gemini-3.8-flash-or", OpenRouterAdapter),
        ("deepseek-v4-flash-0731", OpenRouterAdapter),
    ],
)
def test_frontier_aliases_map_to_adapters(alias, adapter_cls, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(var, "test")
    _, config = find_model_config(alias)
    assert isinstance(create_adapter(config), adapter_cls)


def test_native_google_not_supported_yet():
    _, config = find_model_config("gemini-3.8-flash")
    with pytest.raises(NotImplementedError, match="gemini-3.8-flash-or"):
        create_adapter(config)


def test_find_model_config_accepts_model_id():
    alias, config = find_model_config("claude-opus-5-5")
    assert alias == "opus-5.5"
    assert config.model_id == "claude-opus-5-5"


def test_find_model_config_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown model"):
        find_model_config("not-a-model")


def test_find_model_config_rejects_ambiguous_model_id(monkeypatch):
    """Two aliases sharing one model_id must not silently resolve to whichever comes first."""
    duplicate = MODEL_REGISTRY["opus-5.5"].model_copy()
    monkeypatch.setitem(MODEL_REGISTRY, "opus-5.5-duplicate-for-test", duplicate)

    with pytest.raises(ValueError, match="Ambiguous model"):
        find_model_config(duplicate.model_id)


def test_find_model_config_direct_alias_hit_unaffected_by_duplicate_model_id(monkeypatch):
    """A direct alias hit is returned as-is, even if another alias shares its model_id."""
    duplicate = MODEL_REGISTRY["opus-5.5"].model_copy()
    monkeypatch.setitem(MODEL_REGISTRY, "opus-5.5-duplicate-for-test", duplicate)

    alias, config = find_model_config("opus-5.5")

    assert alias == "opus-5.5"
    assert config.model_id == duplicate.model_id
