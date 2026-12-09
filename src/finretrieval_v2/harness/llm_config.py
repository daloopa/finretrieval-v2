"""Centralized LLM provider configuration and factory."""

import os
from enum import Enum
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


class ModelProvider(str, Enum):
    """Supported LLM providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"  # Google ADK (native API)
    OPENROUTER = "openrouter"  # OpenAI-compatible Chat Completions via OpenRouter


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Which MODEL_REGISTRY provider each API collector accepts (used for --model choices)
COLLECTOR_PROVIDERS: dict[str, "ModelProvider"] = {
    "agent-claude": ModelProvider.ANTHROPIC,
    "agent-openai": ModelProvider.OPENAI,
    "agent-google": ModelProvider.GOOGLE,
    "agent-openrouter": ModelProvider.OPENROUTER,
}


class ModelConfig(BaseModel):
    """Model configuration with provider details."""

    provider: ModelProvider
    model_id: str
    display_name: str
    default_temperature: float = 0.3
    default_max_tokens: int = 8192
    base_url: str | None = None  # For custom endpoints (OpenRouter)
    api_key_env: str | None = None  # Custom env var name
    # OpenAI reasoning models that reject `temperature`: create_llm sends reasoning_effort
    reasoning_model: bool = False


def _openrouter(model_id: str, display_name: str) -> "ModelConfig":
    """Build a ModelConfig for a model served through OpenRouter."""
    return ModelConfig(
        provider=ModelProvider.OPENROUTER,
        model_id=model_id,
        display_name=display_name,
        base_url=OPENROUTER_BASE_URL,
        api_key_env="OPENROUTER_API_KEY",
    )


# Minimal model registry with only actively used models
MODEL_REGISTRY = {
    "sonnet-4.5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-sonnet-4-5-20250929",
        display_name="Claude Sonnet 4.5",
    ),
    "opus-4.5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-opus-4-5-20251101",
        display_name="Claude Opus 4.5",
    ),
    "opus-4.7": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-opus-4-7",
        display_name="Claude Opus 4.7",
    ),
    "claude-opus-4.7": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-opus-4-7",
        display_name="Claude Opus 4.7",
    ),
    "opus-4.8": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-opus-4-8",
        display_name="Claude Opus 4.8",
    ),
    "opus-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-opus-5",
        display_name="Claude Opus 5",
    ),
    "sonnet-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-sonnet-5",
        display_name="Claude Sonnet 5",
    ),
    "opus-5.5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-opus-5-5",
        display_name="Claude Opus 5.5",
    ),
    # FinRetrieval v2 (Nov 2026) contestant
    "sonnet-5.5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-sonnet-5-5",
        display_name="Claude Sonnet 5.5",
    ),
    "fable-5.1": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_id="claude-fable-5-1",
        display_name="Claude Fable 5.1",
    ),
    "gpt-5.1": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-5.1-2025-11-13",
        display_name="GPT-5.1",
    ),
    "gpt-5.2": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-5.2-2025-12-11",
        display_name="GPT-5.2",
    ),
    "gpt-5.5": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-5.5",
        display_name="GPT-5.5",
    ),
    # GPT-5.6 ships as three distinct model IDs (Sol = flagship, Terra = mid, Luna = small)
    "gpt-5.6-sol": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-5.6-sol",
        display_name="GPT-5.6 Sol",
    ),
    "gpt-5.6-terra": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-5.6-terra",
        display_name="GPT-5.6 Terra",
    ),
    "gpt-5.6-luna": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-5.6-luna",
        display_name="GPT-5.6 Luna",
    ),
    # FinRetrieval v2 question writer. Rejects temperature (only the default 1 is accepted) and
    # accepts reasoning_effort: tested on Nov 12, 2026, so it is a reasoning model like gpt-6-sol
    "gpt-6-astra": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-6-astra",
        display_name="GPT-6 Astra",
        reasoning_model=True,
    ),
    "gpt-6-sol": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-6-sol",
        display_name="GPT-6 Sol",
        reasoning_model=True,
    ),
    "gpt-6-luna": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-6-luna",
        display_name="GPT-6 Luna",
        reasoning_model=True,
    ),
    # FinRetrieval v2 (Nov 2026): judge and contestant. OpenAI documents five reasoning efforts
    # (low..max, default medium), so it is a reasoning model like gpt-6-sol
    "gpt-6.1-sol": ModelConfig(
        provider=ModelProvider.OPENAI,
        model_id="gpt-6.1-sol",
        display_name="GPT-6.1 Sol",
        reasoning_model=True,
    ),
    # Google Gemini (native API via langchain-google-genai)
    "gemini-3": ModelConfig(
        provider=ModelProvider.GOOGLE,
        model_id="gemini-3-pro-preview",
        display_name="Gemini 3 Pro",
    ),
    # Gemini 3.7 exists only as Flash (no Pro variant as of 2026-09)
    "gemini-3.7-flash": ModelConfig(
        provider=ModelProvider.GOOGLE,
        model_id="gemini-3.7-flash",
        display_name="Gemini 3.7 Flash",
    ),
    "gemini-3.8-flash": ModelConfig(
        provider=ModelProvider.GOOGLE,
        model_id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
    ),
    # DeepSeek V4 via OpenRouter (Chat Completions + OpenRouter server-side web search)
    "deepseek-v4-flash-0731": _openrouter(
        "deepseek/deepseek-v4-flash-0731", "DeepSeek V4 Flash (0731)"
    ),
    "deepseek-v4-pro-0813": _openrouter("deepseek/deepseek-v4-pro-0813", "DeepSeek V4 Pro (0813)"),
    # Fallback route for Gemini when the native GOOGLE_API_KEY is unavailable
    # (different harness: OpenRouter web search instead of ADK GoogleSearchTool)
    "gemini-3.7-flash-or": _openrouter("google/gemini-3.7-flash", "Gemini 3.7 Flash (OpenRouter)"),
    # Independent second pass of the same model+route, for a reproducibility check
    "gemini-3.7-flash-or2": _openrouter(
        "google/gemini-3.7-flash", "Gemini 3.7 Flash (OpenRouter, run 2)"
    ),
    # Controlled harness routes Gemini through OpenRouter (native adapter deferred)
    "gemini-3.8-flash-or": _openrouter("google/gemini-3.8-flash", "Gemini 3.8 Flash (OpenRouter)"),
    # FinRetrieval v2 (Nov 2026) contestants via OpenRouter
    "gemini-4-argon-or": _openrouter("google/gemini-4-argon", "Gemini 4 Argon (OpenRouter)"),
    # DeepSeek V4.1 Flash, Oct 17, 2026 snapshot: what DeepSeek's own API now serves as
    # deepseek-flash. FinRetrieval v2 runs this (decided Nov 11), not the V4 Flash 0731 above
    "deepseek-v4.1-flash-1017": _openrouter(
        "deepseek/deepseek-v4.1-flash-1017", "DeepSeek V4.1 Flash (1017)"
    ),
}


def create_llm(
    model: str = "gpt-5.1",
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    http_client: Any = None,
):
    """Create LLM instance from model alias (e.g., 'sonnet-4.5', 'gpt-5.1').

    OpenAI reasoning models (ModelConfig.reasoning_model, e.g. gpt-6-sol) reject
    `temperature`: it is omitted and a fixed `reasoning_effort` is sent instead (default
    "medium"). Every other model is unchanged. `http_client` is for tests (MockTransport).
    """
    # Look up config from registry
    if model not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model alias: {model}. Available: {', '.join(MODEL_REGISTRY.keys())}"
        )

    config = MODEL_REGISTRY[model]

    # Use defaults if not overridden
    temp = temperature if temperature is not None else config.default_temperature
    tokens = max_tokens if max_tokens is not None else config.default_max_tokens

    # Create provider-specific client
    if config.provider == ModelProvider.ANTHROPIC:
        return ChatAnthropic(
            model=config.model_id,
            temperature=temp,
            max_tokens=tokens,
        )
    elif config.provider in (ModelProvider.OPENAI, ModelProvider.OPENROUTER):
        kwargs = {
            "model": config.model_id,
            "temperature": temp,
            "max_tokens": tokens,
        }
        if config.reasoning_model:
            del kwargs["temperature"]
            kwargs["reasoning_effort"] = reasoning_effort or "medium"
        if http_client is not None:
            kwargs["http_client"] = http_client
        if config.base_url:
            kwargs["base_url"] = config.base_url
        if config.api_key_env:
            api_key = os.getenv(config.api_key_env)
            if not api_key:
                raise ValueError(f"Missing environment variable: {config.api_key_env}")
            kwargs["api_key"] = api_key
        return ChatOpenAI(**kwargs)
    elif config.provider == ModelProvider.GOOGLE:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Missing environment variable: GOOGLE_API_KEY")
        return ChatGoogleGenerativeAI(
            model=config.model_id,
            temperature=temp,
            max_output_tokens=tokens,
            google_api_key=api_key,
        )
    else:
        raise ValueError(f"Unsupported provider: {config.provider}")


def get_model_display_name(model: str) -> str:
    """Get human-readable model name for logging."""
    if model in MODEL_REGISTRY:
        return MODEL_REGISTRY[model].display_name
    return model  # Fallback to alias if not in registry


def resolve_model_id(model: str) -> str:
    """Resolve model alias to full model ID, or return as-is if not an alias."""
    if model in MODEL_REGISTRY:
        return MODEL_REGISTRY[model].model_id
    return model
