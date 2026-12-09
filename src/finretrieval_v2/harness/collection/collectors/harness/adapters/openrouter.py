"""OpenRouter Chat Completions adapter (reasoning effort=medium, function tools only)."""

import os
from typing import Any

import openai

from .....llm_config import OPENROUTER_BASE_URL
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
from .openai import parse_arguments


class OpenRouterAdapter:
    """One question's conversation with a model served through OpenRouter."""

    def __init__(self, model_id: str, client: openai.AsyncOpenAI | None = None):
        self.model_id = model_id
        self._owns_client = client is None
        self._client = client or openai.AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=os.environ["OPENROUTER_API_KEY"],
            max_retries=3,
            timeout=REQUEST_TIMEOUT_S,
            default_headers={
                "HTTP-Referer": "https://github.com/daloopa/finretrieval-v2",
                "X-OpenRouter-Title": "finretrieval-v2-harness",
            },
        )
        self._tools: list[dict[str, Any]] = []
        self._messages: list[dict[str, Any]] = []

    async def start(self, system: str, question: str, tools: list[ToolSpec]) -> Turn:
        self._tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
        self._messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        return await self._call()

    async def send(
        self, results: list[ToolResult], final_instruction: str | None = None
    ) -> Turn:
        self._messages.extend(
            {"role": "tool", "tool_call_id": r.call_id, "content": r.content} for r in results
        )
        if final_instruction:
            self._messages.append({"role": "user", "content": final_instruction})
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
        resp = await self._client.chat.completions.create(
            **extra,
            model=self.model_id,
            messages=self._messages,
            tools=self._tools,
            max_tokens=MAX_OUTPUT_TOKENS,
            extra_body={
                "reasoning": {"effort": EFFORT},
                "usage": {"include": True},
                # Only route to providers that actually honor reasoning + tools params,
                # instead of silently dropping them (fairness guarantee).
                "provider": {"require_parameters": True},
            },
        )
        choices = getattr(resp, "choices", None)
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices: {getattr(resp, 'error', None)}")
        choice = choices[0]
        msg = choice.message
        calls = [
            PendingToolCall(
                call_id=tc.id, name=tc.function.name, arguments=parse_arguments(tc.function.arguments)
            )
            for tc in msg.tool_calls or []
        ]
        usage = resp.usage
        cost = getattr(usage, "cost", None)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(prompt_details, "cached_tokens", None) or 0
        writes = getattr(prompt_details, "cache_write_tokens", None) or 0
        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        turn = Turn(
            text=(msg.content or "").strip() or None,
            tool_calls=calls,
            usage=TurnUsage(
                # prompt_tokens counts cache reads and writes: keep only the uncached rest
                input_tokens=max(prompt_tokens - cached - writes, 0),
                output_tokens=getattr(usage, "completion_tokens", None) or 0,
                cached_input_tokens=cached,
                cache_write_input_tokens=writes,
                cost_usd=float(cost) if cost is not None else None,
            ),
            stop_reason=choice.finish_reason,
            served_by=getattr(resp, "provider", None),
        )
        if getattr(msg, "refusal", None):
            raise with_turn(RefusalError(f"refusal: {msg.refusal}"), turn)
        if choice.finish_reason == "content_filter":  # refusal-like, as for OpenAI
            raise with_turn(RefusalError("refusal: content_filter"), turn)
        if choice.finish_reason == "length":
            raise with_turn(TruncatedError("truncated: length"), turn)
        if choice.finish_reason == "error":
            # Upstream provider error (infrastructure, retryable -- not a model failure)
            detail = getattr(choice, "error", None)
            raise with_turn(ProviderResponseError(f"provider_error: {detail}"), turn)
        if choice.finish_reason is None and not calls and not (msg.content or "").strip():
            # Nothing came back and the provider didn't say why: an upstream hiccup
            # (retryable), not the model choosing to give an empty answer
            raise with_turn(
                ProviderResponseError("provider_error: empty response with no finish_reason"),
                turn,
            )
        # model_dump keeps OpenRouter's extra reasoning_details so reasoning round-trips
        self._messages.append(msg.model_dump(exclude_none=True))
        return turn

    async def aclose(self) -> None:
        """Release client resources."""
        if self._owns_client:
            await self._client.close()
