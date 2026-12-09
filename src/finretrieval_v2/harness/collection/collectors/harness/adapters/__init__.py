"""Model adapter resolution for the controlled harness."""

from .....llm_config import MODEL_REGISTRY, ModelConfig, ModelProvider
from .base import (
    EFFORT,
    MAX_OUTPUT_TOKENS,
    ContextWindowError,
    ModelAdapter,
    ProviderResponseError,
    RefusalError,
    TruncatedError,
)

__all__ = [
    "EFFORT",
    "MAX_OUTPUT_TOKENS",
    "ContextWindowError",
    "ModelAdapter",
    "ProviderResponseError",
    "RefusalError",
    "TruncatedError",
    "create_adapter",
    "find_model_config",
]


def find_model_config(model: str) -> tuple[str, ModelConfig]:
    """Resolve an alias or full model ID to (alias, ModelConfig).

    A direct alias hit always wins outright. Otherwise `model` is treated as a model ID and
    reverse-looked-up; if more than one alias shares that model ID, the lookup is ambiguous
    (which alias would we record for stats/provenance?) and raises rather than silently
    picking whichever alias happens to come first in the registry.
    """
    if model in MODEL_REGISTRY:
        return model, MODEL_REGISTRY[model]
    matches = [(alias, config) for alias, config in MODEL_REGISTRY.items() if config.model_id == model]
    if len(matches) > 1:
        aliases = ", ".join(alias for alias, _ in matches)
        raise ValueError(f"Ambiguous model ID '{model}': matches multiple aliases ({aliases})")
    if matches:
        return matches[0]
    raise ValueError(f"Unknown model '{model}': not an alias or model ID in MODEL_REGISTRY")


def create_adapter(config: ModelConfig) -> ModelAdapter:
    """Build a fresh adapter (one per question) for the model's API route."""
    match config.provider:
        case ModelProvider.ANTHROPIC:
            from .anthropic import AnthropicAdapter

            return AnthropicAdapter(config.model_id)
        case ModelProvider.OPENAI:
            from .openai import OpenAIAdapter

            return OpenAIAdapter(config.model_id)
        case ModelProvider.GOOGLE:
            # Native Gemini adapter deferred (Task 7); Gemini runs via OpenRouter for now
            raise NotImplementedError(
                f"No native Gemini adapter yet; use the OpenRouter alias (e.g. gemini-3.8-flash-or) "
                f"instead of '{config.model_id}'"
            )
        case ModelProvider.OPENROUTER:
            from .openrouter import OpenRouterAdapter

            return OpenRouterAdapter(config.model_id)
    raise ValueError(f"No harness adapter for provider {config.provider}")
