"""Provider-neutral types shared by the harness loop, tools and model adapters."""

from typing import Any

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """Function tool definition sent to every model (JSON Schema parameters)."""

    name: str
    description: str
    parameters: dict[str, Any]


class PendingToolCall(BaseModel):
    """Tool call requested by the model in one turn."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result of one tool call, sent back to the model."""

    call_id: str
    name: str
    content: str
    is_error: bool = False


class TurnUsage(BaseModel):
    """Token usage for one model request, normalized to the same semantics for every provider.

    The three input buckets are DISJOINT, so each can be priced at its own rate and
    total prompt tokens = input_tokens + cached_input_tokens + cache_write_input_tokens:

    - Anthropic: input_tokens as reported (already excludes cache); cache_read_input_tokens
      -> cached_input_tokens; cache_creation_input_tokens -> cache_write_input_tokens.
    - OpenAI: input_tokens - cached_tokens - cache_write_tokens (input_tokens_details);
      cached = cached_tokens; writes = cache_write_tokens (priced at the cache-write rate).
    - OpenRouter: prompt_tokens - cached_tokens - cache_write_tokens (from
      prompt_tokens_details); writes = cache_write_tokens when reported, else 0.
    """

    input_tokens: int = Field(default=0, description="UNCACHED input tokens only")
    output_tokens: int = Field(default=0, description="Includes reasoning/thinking tokens")
    cached_input_tokens: int = Field(default=0, description="Cache reads (prompt-cache hits)")
    cache_write_input_tokens: int = Field(
        default=0, description="Cache writes (tokens written to the prompt cache)"
    )
    cost_usd: float | None = Field(default=None, description="Provider-reported cost (OpenRouter)")


class Turn(BaseModel):
    """One model response, normalized."""

    text: str | None = None
    tool_calls: list[PendingToolCall] = Field(default_factory=list)
    usage: TurnUsage = Field(default_factory=TurnUsage)
    stop_reason: str | None = None
    served_by: str | None = Field(default=None, description="Upstream provider (OpenRouter)")
