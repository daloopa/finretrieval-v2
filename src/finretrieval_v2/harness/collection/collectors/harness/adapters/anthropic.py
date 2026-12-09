"""Anthropic Messages API adapter (adaptive thinking, effort=medium, prompt caching, client tools only)."""

import json
from typing import Any

import anthropic

from ..types import PendingToolCall, ToolResult, ToolSpec, Turn, TurnUsage
from .base import (
    EFFORT,
    MAX_OUTPUT_TOKENS,
    REQUEST_TIMEOUT_S,
    ContextWindowError,
    RefusalError,
    TruncatedError,
    context_window_error,
    is_context_overflow,
    with_turn,
)

# stop_reason values meaning the response was cut off, not a real model answer
# (both are model failures: scored as wrong, never retried)
TRUNCATED_STOP_REASONS: dict[str, type[TruncatedError]] = {
    "max_tokens": TruncatedError,
    "model_context_window_exceeded": ContextWindowError,
}


def _tool_input(value: Any) -> dict[str, Any]:
    """tool_use.input as a dict; anything else is flagged invalid (like bad JSON elsewhere)."""
    if isinstance(value, dict):
        return dict(value)
    raw = value if isinstance(value, str) else json.dumps(value, default=str)
    return {"_invalid_json": raw}


class AnthropicAdapter:
    """One question's conversation with a Claude model."""

    def __init__(self, model_id: str, client: anthropic.AsyncAnthropic | None = None):
        self.model_id = model_id
        self._owns_client = client is None
        # Explicit timeout lets a non-streaming call use a large max_tokens
        self._client = client or anthropic.AsyncAnthropic(max_retries=3, timeout=REQUEST_TIMEOUT_S)
        self._system = ""
        self._tools: list[dict[str, Any]] = []
        self._messages: list[dict[str, Any]] = []

    async def start(self, system: str, question: str, tools: list[ToolSpec]) -> Turn:
        self._system = system
        self._tools = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]
        self._messages = [{"role": "user", "content": question}]
        return await self._call()

    async def send(
        self, results: list[ToolResult], final_instruction: str | None = None
    ) -> Turn:
        # All results in ONE user message (keeps parallel tool use working)
        content: list[dict[str, Any]] = [
            {
                "type": "tool_result",
                "tool_use_id": r.call_id,
                "content": r.content,
                "is_error": r.is_error,
            }
            for r in results
        ]
        if final_instruction:
            # Text goes after the tool_result blocks in the same user message. Tools stay
            # defined (the history holds tool_use blocks); tool_choice "none" disables calls.
            content.append({"type": "text", "text": final_instruction})
        self._messages.append({"role": "user", "content": content})
        return await self._call(tool_choice={"type": "none"} if final_instruction else None)

    async def _call(self, tool_choice: dict[str, Any] | None = None) -> Turn:
        try:
            msg = await self._create(tool_choice)
        except anthropic.BadRequestError as e:
            if is_context_overflow(e):  # model failure, like stop_reason context-window exceeded
                raise context_window_error(e) from e
            raise
        return self._to_turn(msg)

    async def _create(self, tool_choice: dict[str, Any] | None = None) -> Any:
        extra = {"tool_choice": tool_choice} if tool_choice else {}
        return await self._client.messages.create(
            **extra,
            model=self.model_id,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=self._system,
            tools=self._tools,
            messages=self._messages,
            thinking={"type": "adaptive"},
            output_config={"effort": EFFORT},
            # Automatic prompt caching: the API moves the breakpoint to the last cacheable
            # block each turn, so the growing history is read from cache on the next turn.
            # OpenAI/OpenRouter cache automatically; this only changes cost, not behavior.
            cache_control={"type": "ephemeral"},
            # Explicit per-request timeout: MAX_OUTPUT_TOKENS exceeds the SDK's non-streaming
            # default-timeout budget, and it only skips that check when a timeout is
            # given explicitly (client-level timeout isn't enough for an injected client).
            timeout=REQUEST_TIMEOUT_S,
        )

    def _to_turn(self, msg: Any) -> Turn:
        text = "\n".join(b.text for b in msg.content if b.type == "text").strip()
        calls = [
            PendingToolCall(call_id=b.id, name=b.name, arguments=_tool_input(b.input))
            for b in msg.content
            if b.type == "tool_use"
        ]
        turn = Turn(
            text=text or None,
            tool_calls=calls,
            usage=TurnUsage(
                # Anthropic's input_tokens already excludes cache reads and writes
                input_tokens=msg.usage.input_tokens,
                output_tokens=msg.usage.output_tokens,
                cached_input_tokens=getattr(msg.usage, "cache_read_input_tokens", None) or 0,
                cache_write_input_tokens=getattr(msg.usage, "cache_creation_input_tokens", None)
                or 0,
            ),
            stop_reason=msg.stop_reason,
        )
        if msg.stop_reason == "refusal":
            raise with_turn(
                RefusalError(f"refusal: {getattr(msg, 'stop_details', None)}"), turn
            )
        if msg.stop_reason in TRUNCATED_STOP_REASONS:
            # Even with tool_use blocks present: a truncated tool_use has partial input.
            error_cls = TRUNCATED_STOP_REASONS[msg.stop_reason]
            raise with_turn(error_cls(f"truncated: {msg.stop_reason}"), turn)
        # Append-only history: thinking blocks must be passed back unchanged
        self._messages.append({"role": "assistant", "content": msg.content})
        return turn

    async def aclose(self) -> None:
        """Release client resources."""
        if self._owns_client:
            await self._client.close()
