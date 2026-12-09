"""Anthropic adapter: request shape, thinking round-trip, no server tools."""

import json

import anthropic
import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.adapters.anthropic import AnthropicAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.base import (
    MAX_OUTPUT_TOKENS,
    RefusalError,
    TruncatedError,
)
from finretrieval_v2.harness.collection.errors import ModelFailureError
from finretrieval_v2.harness.collection.collectors.harness.types import ToolResult, ToolSpec

TOOLS = [ToolSpec(name="web_search", description="Search", parameters={"type": "object"})]


def _message(content, stop_reason):
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }


def _adapter(responses, requests):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0))

    client = anthropic.AsyncAnthropic(
        api_key="test", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return AnthropicAdapter("claude-opus-5-5", client=client)


@pytest.mark.anyio
async def test_round_trip_preserves_thinking_and_sends_tool_results():
    requests = []
    adapter = _adapter(
        [
            _message(
                [
                    {"type": "thinking", "thinking": "", "signature": "sig-1"},
                    {"type": "tool_use", "id": "toolu_1", "name": "web_search",
                     "input": {"query": "AAPL revenue"}},
                ],
                "tool_use",
            ),
            _message([{"type": "text", "text": "Revenue was $391.0B"}], "end_turn"),
        ],
        requests,
    )

    turn = await adapter.start("SYSTEM", "What was revenue?", TOOLS)
    assert turn.tool_calls[0].call_id == "toolu_1"
    assert turn.tool_calls[0].arguments == {"query": "AAPL revenue"}
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 50)

    final = await adapter.send(
        [ToolResult(call_id="toolu_1", name="web_search", content="hit", is_error=False)]
    )
    assert final.text == "Revenue was $391.0B"
    assert final.tool_calls == []

    first, second = requests
    assert first["model"] == "claude-opus-5-5"
    assert first["system"] == "SYSTEM"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "medium"}  # medium for every model (2026-09-26)
    assert first["max_tokens"] == MAX_OUTPUT_TOKENS
    assert first["tools"] == [
        {"name": "web_search", "description": "Search", "input_schema": {"type": "object"}}
    ]
    assert "fallbacks" not in first and "tool_choice" not in first
    # Automatic prompt caching on every request (cost only; behavior unchanged)
    assert first["cache_control"] == {"type": "ephemeral"}
    assert second["cache_control"] == {"type": "ephemeral"}
    assistant = second["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}
    tool_msg = second["messages"][2]
    assert tool_msg["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "hit", "is_error": False}
    ]


@pytest.mark.anyio
async def test_refusal_raises():
    adapter = _adapter([_message([], "refusal")], [])
    with pytest.raises(RefusalError) as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert isinstance(exc_info.value, ModelFailureError)
    assert exc_info.value.failure_type == "refusal"
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 50)
    assert turn.stop_reason == "refusal"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stop_reason", "failure_type"),
    [("max_tokens", "truncated"), ("model_context_window_exceeded", "context_window")],
)
async def test_truncated_stop_reason_raises(stop_reason, failure_type):
    adapter = _adapter([_message([{"type": "text", "text": "cut off"}], stop_reason)], [])
    with pytest.raises(TruncatedError, match=f"truncated: {stop_reason}") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert isinstance(exc_info.value, ModelFailureError)
    assert exc_info.value.failure_type == failure_type
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 50)
    assert turn.stop_reason == stop_reason


@pytest.mark.anyio
async def test_truncated_with_tool_use_still_raises():
    """A truncated tool_use has partial input, so it must never reach the tool executor."""
    content = [{"type": "tool_use", "id": "toolu_1", "name": "web_search", "input": {}}]
    adapter = _adapter([_message(content, "max_tokens")], [])
    with pytest.raises(TruncatedError):
        await adapter.start("S", "Q", TOOLS)


@pytest.mark.anyio
async def test_cached_input_tokens_recorded():
    msg = _message([{"type": "text", "text": "hi"}], "end_turn")
    msg["usage"]["cache_read_input_tokens"] = 40
    msg["usage"]["cache_creation_input_tokens"] = 25
    adapter = _adapter([msg], [])
    turn = await adapter.start("S", "Q", TOOLS)
    # Anthropic's input_tokens already excludes cache reads/writes: taken as reported
    assert turn.usage.input_tokens == 100
    assert turn.usage.cached_input_tokens == 40
    assert turn.usage.cache_write_input_tokens == 25


@pytest.mark.anyio
async def test_missing_cache_fields_default_to_zero():
    adapter = _adapter([_message([{"type": "text", "text": "hi"}], "end_turn")], [])
    turn = await adapter.start("S", "Q", TOOLS)
    assert (turn.usage.cached_input_tokens, turn.usage.cache_write_input_tokens) == (0, 0)


@pytest.mark.anyio
async def test_text_block_round_trips_unchanged():
    """A text block alongside a tool_use must be preserved verbatim in later history, like thinking."""
    requests = []
    adapter = _adapter(
        [
            _message(
                [
                    {"type": "text", "text": "Let me check that."},
                    {"type": "tool_use", "id": "toolu_2", "name": "web_search",
                     "input": {"query": "MSFT revenue"}},
                ],
                "tool_use",
            ),
            _message([{"type": "text", "text": "done"}], "end_turn"),
        ],
        requests,
    )
    await adapter.start("S", "Q", TOOLS)
    await adapter.send(
        [ToolResult(call_id="toolu_2", name="web_search", content="hit", is_error=False)]
    )

    assistant = requests[1]["messages"][1]
    assert assistant["content"][0] == {"type": "text", "text": "Let me check that."}


@pytest.mark.anyio
async def test_aclose_leaves_injected_client_open():
    client = anthropic.AsyncAnthropic(
        api_key="test", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
    )
    adapter = AnthropicAdapter("claude-opus-5-5", client=client)
    await adapter.aclose()
    assert client.is_closed() is False


@pytest.mark.anyio
async def test_aclose_closes_client_it_created(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    adapter = AnthropicAdapter("claude-opus-5-5")  # no injected client -> adapter owns it
    await adapter.aclose()
    assert adapter._client.is_closed() is True
