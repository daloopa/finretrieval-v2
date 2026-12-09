"""OpenRouter adapter: no server tools, reasoning_details round-trip, cost + provider."""

import json

import httpx
import openai
import pytest

from finretrieval_v2.harness.collection.collectors.harness.adapters.base import (
    MAX_OUTPUT_TOKENS,
    ProviderResponseError,
    RefusalError,
    TruncatedError,
)
from finretrieval_v2.harness.collection.errors import ModelFailureError
from finretrieval_v2.harness.collection.collectors.harness.adapters.openrouter import OpenRouterAdapter
from finretrieval_v2.harness.collection.collectors.harness.types import ToolResult, ToolSpec

TOOLS = [ToolSpec(name="web_search", description="Search", parameters={"type": "object"})]


def _completion(message, finish_reason):
    return {"id": "gen-1", "object": "chat.completion", "created": 0,
            "model": "deepseek/deepseek-v4-flash-0731", "provider": "DeepInfra",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
                      "cost": 0.0012}}


@pytest.mark.anyio
async def test_round_trip_reasoning_details_and_cost():
    requests = []
    responses = [
        _completion({"role": "assistant", "content": None,
                     "reasoning_details": [{"type": "reasoning.encrypted", "data": "enc-1"}],
                     "tool_calls": [{"id": "call_1", "type": "function",
                                     "function": {"name": "web_search",
                                                  "arguments": "{\"query\": \"AAPL\"}"}}]},
                    "tool_calls"),
        _completion({"role": "assistant", "content": "Revenue was $391.0B"}, "stop"),
    ]

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0))

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    turn = await adapter.start("SYSTEM", "What was revenue?", TOOLS)
    assert turn.tool_calls[0].arguments == {"query": "AAPL"}
    assert turn.usage.cost_usd == pytest.approx(0.0012)
    assert turn.served_by == "DeepInfra"

    final = await adapter.send([ToolResult(call_id="call_1", name="web_search", content="hit")])
    assert final.text == "Revenue was $391.0B"

    first, second = requests
    assert first["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert first["reasoning"] == {"effort": "medium"}  # medium for every model (2026-09-26)
    assert first["usage"] == {"include": True}
    assert first["provider"] == {"require_parameters": True}
    assert first["max_tokens"] == MAX_OUTPUT_TOKENS
    assert [t["type"] for t in first["tools"]] == ["function"]  # no openrouter:web_search
    assistant = second["messages"][2]
    assert assistant["reasoning_details"] == [{"type": "reasoning.encrypted", "data": "enc-1"}]
    assert second["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": "hit"}


@pytest.mark.anyio
async def test_cached_input_tokens_recorded():
    resp = _completion({"role": "assistant", "content": "hi"}, "stop")
    resp["usage"]["prompt_tokens_details"] = {"cached_tokens": 17}

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    turn = await adapter.start("S", "Q", TOOLS)
    # input_tokens is normalized to UNCACHED input (prompt_tokens includes cached)
    assert turn.usage.input_tokens == 100 - 17
    assert turn.usage.cached_input_tokens == 17
    assert turn.usage.cache_write_input_tokens == 0


@pytest.mark.anyio
async def test_cache_write_tokens_recorded_when_reported():
    resp = _completion({"role": "assistant", "content": "hi"}, "stop")
    resp["usage"]["prompt_tokens_details"] = {"cached_tokens": 10, "cache_write_tokens": 60}

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    turn = await adapter.start("S", "Q", TOOLS)
    assert turn.usage.cached_input_tokens == 10
    assert turn.usage.cache_write_input_tokens == 60
    # prompt_tokens counts reads AND writes, so both come off the uncached remainder
    # (keeps total_tokens = uncached + cached + writes + output from double counting)
    assert turn.usage.input_tokens == 100 - 10 - 60


@pytest.mark.anyio
async def test_length_finish_reason_raises_truncated():
    resp = _completion({"role": "assistant", "content": "cut off"}, "length")

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    with pytest.raises(TruncatedError, match="length") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert exc_info.value.failure_type == "truncated"
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 30)
    assert turn.stop_reason == "length"


@pytest.mark.anyio
async def test_error_finish_reason_raises_provider_error():
    body = _completion({"role": "assistant", "content": None}, "error")
    body["choices"][0]["error"] = {"message": "upstream failure"}

    def handler(request):
        return httpx.Response(200, json=body)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    with pytest.raises(ProviderResponseError, match="upstream failure") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert not isinstance(exc_info.value, ModelFailureError)  # infrastructure: retryable
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 30)
    assert turn.stop_reason == "error"


@pytest.mark.anyio
async def test_refusal_raises():
    resp = _completion({"role": "assistant", "content": None, "refusal": "Cannot comply."}, "stop")

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    with pytest.raises(RefusalError, match="Cannot comply") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert isinstance(exc_info.value, ModelFailureError)
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 30)
    assert turn.stop_reason == "stop"


@pytest.mark.anyio
async def test_no_choices_raises_runtime_error_with_upstream_error():
    body = {"id": "gen-1", "object": "chat.completion", "created": 0,
            "model": "deepseek/deepseek-v4-flash-0731", "choices": [],
            "error": {"message": "upstream unavailable", "code": 502}}

    def handler(request):
        return httpx.Response(200, json=body)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    with pytest.raises(RuntimeError, match="upstream unavailable"):
        await adapter.start("S", "Q", TOOLS)


@pytest.mark.anyio
async def test_aclose_leaves_injected_client_open():
    client = openai.AsyncOpenAI(
        api_key="test", base_url="https://openrouter.ai/api/v1", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
    )
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)
    await adapter.aclose()
    assert client.is_closed() is False


@pytest.mark.anyio
async def test_aclose_closes_client_it_created(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731")  # no injected client
    await adapter.aclose()
    assert adapter._client.is_closed() is True


@pytest.mark.anyio
async def test_content_filter_finish_reason_raises_refusal():
    body = _completion({"role": "assistant", "content": "partial"}, "content_filter")

    def handler(request):
        return httpx.Response(200, json=body)

    client = openai.AsyncOpenAI(api_key="test", base_url="https://openrouter.ai/api/v1",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    with pytest.raises(RefusalError, match="content_filter") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert isinstance(exc_info.value, ModelFailureError)
    assert exc_info.value.failure_type == "refusal"
    assert exc_info.value.turn.stop_reason == "content_filter"
