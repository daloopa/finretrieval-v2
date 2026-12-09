"""OpenAI Responses API adapter (reasoning effort=medium, function tools only)."""

import json
from typing import Any

import openai

from ..types import PendingToolCall, ToolResult, ToolSpec, Turn, TurnUsage
from .base import (
    EFFORT,
    MAX_OUTPUT_TOKENS,
    REQUEST_TIMEOUT_S,
    ProviderResponseError,
    RefusalError,
    TruncatedError,
    context_window_error,
    is_context_overflow,
    with_turn,
)


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Decode tool-call arguments; keep undecodable input visible to the tool."""
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {"_value": value}
    except json.JSONDecodeError:
        return {"_invalid_json": raw}


class OpenAIAdapter:
    """One question's conversation with an OpenAI model (stateless, store=False)."""

    def __init__(self, model_id: str, client: openai.AsyncOpenAI | None = None):
        self.model_id = model_id
        self._owns_client = client is None
        self._client = client or openai.AsyncOpenAI(max_retries=3, timeout=REQUEST_TIMEOUT_S)
        self._instructions = ""
        self._tools: list[dict[str, Any]] = []
        self._input: list[Any] = []

    async def start(self, system: str, question: str, tools: list[ToolSpec]) -> Turn:
        self._instructions = system
        self._tools = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "strict": False,
            }
            for t in tools
        ]
        self._input = [{"role": "user", "content": question}]
        return await self._call()

    async def send(
        self, results: list[ToolResult], final_instruction: str | None = None
    ) -> Turn:
        self._input.extend(
            {"type": "function_call_output", "call_id": r.call_id, "output": r.content}
            for r in results
        )
        if final_instruction:
            self._input.append({"role": "user", "content": final_instruction})
        return await self._call(tool_choice="none" if final_instruction else None)

    async def _call(self, tool_choice: str | None = None) -> Turn:
        try:
            return await self._request_turn(tool_choice)
        except openai.BadRequestError as e:
            if is_context_overflow(e):  # model failure (context_window), not retried
                raise context_window_error(e) from e
            raise

    async def _request_turn(self, tool_choice: str | None = None) -> Turn:
        # tool_choice is only sent on the final nudged turn, so other requests are unchanged
        extra = {"tool_choice": tool_choice} if tool_choice else {}
        resp = await self._client.responses.create(
            **extra,
            model=self.model_id,
            instructions=self._instructions,
            input=self._input,
            tools=self._tools,
            reasoning={"effort": EFFORT},
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        calls = [
            PendingToolCall(
                call_id=item.call_id, name=item.name, arguments=parse_arguments(item.arguments)
            )
            for item in resp.output
            if item.type == "function_call"
        ]
        usage = resp.usage
        details = getattr(usage, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) or 0
        writes = getattr(details, "cache_write_tokens", None) or 0
        turn = Turn(
            text=(resp.output_text or "").strip() or None,
            tool_calls=calls,
            usage=TurnUsage(
                # OpenAI reports cache reads AND writes as subsets of input_tokens: split them
                # out, so the three buckets are disjoint and priced at their own rates
                input_tokens=max((getattr(usage, "input_tokens", None) or 0) - cached - writes, 0),
                output_tokens=getattr(usage, "output_tokens", None) or 0,
                cached_input_tokens=cached,
                cache_write_input_tokens=writes,
            ),
            stop_reason=resp.status,
        )
        if resp.status == "incomplete":
            reason = resp.incomplete_details.reason if resp.incomplete_details else None
            if reason == "max_output_tokens":  # hit the shared output cap: model failure
                raise with_turn(TruncatedError(f"truncated: {reason}"), turn)
            if reason == "content_filter":  # refusal-like: model failure
                raise with_turn(RefusalError(f"refusal: {reason}"), turn)
            # Any other/unknown reason is treated as a provider-side problem (retryable)
            raise with_turn(ProviderResponseError(f"incomplete: {reason}"), turn)
        if resp.status == "failed":
            raise with_turn(ProviderResponseError(f"failed: {resp.error}"), turn)
        for item in resp.output:
            if item.type != "message":
                continue
            for part in item.content:
                if getattr(part, "type", None) == "refusal":
                    raise with_turn(RefusalError(f"refusal: {part.refusal}"), turn)
        # Pass every output item (reasoning w/ encrypted content, calls, messages) back next turn
        self._input.extend(resp.output)
        return turn

    async def aclose(self) -> None:
        """Release client resources."""
        if self._owns_client:
            await self._client.close()
