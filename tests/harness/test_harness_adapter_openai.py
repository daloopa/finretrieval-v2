"""OpenAI Responses adapter: function tools only, reasoning items round-trip."""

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
from finretrieval_v2.harness.collection.collectors.harness.adapters.openai import OpenAIAdapter
from finretrieval_v2.harness.collection.collectors.harness.types import ToolResult, ToolSpec

TOOLS = [ToolSpec(name="web_search", description="Search", parameters={"type": "object"})]
USAGE = {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140,
         "input_tokens_details": {"cached_tokens": 0},
         "output_tokens_details": {"reasoning_tokens": 20}}


def _response(output):
    return {"id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-sol",
            "status": "completed", "output": output, "usage": USAGE,
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}


@pytest.mark.anyio
async def test_round_trip_reasoning_and_function_calls():
    requests = []
    responses = [
        _response([
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-1"},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "web_search",
             "arguments": "{\"query\": \"AAPL revenue\"}", "status": "completed"},
        ]),
        _response([
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "Revenue was $391.0B",
                          "annotations": []}]},
        ]),
    ]

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0))

    client = openai.AsyncOpenAI(api_key="test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenAIAdapter("gpt-6-sol", client=client)

    turn = await adapter.start("SYSTEM", "What was revenue?", TOOLS)
    assert turn.tool_calls[0].call_id == "call_1"
    assert turn.tool_calls[0].arguments == {"query": "AAPL revenue"}
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 40)

    final = await adapter.send([ToolResult(call_id="call_1", name="web_search", content="hit")])
    assert final.text == "Revenue was $391.0B"

    first, second = requests
    assert first["instructions"] == "SYSTEM"
    assert first["reasoning"] == {"effort": "medium"}  # medium for every model (2026-09-26)
    assert first["store"] is False
    assert first["include"] == ["reasoning.encrypted_content"]
    assert first["max_output_tokens"] == MAX_OUTPUT_TOKENS
    assert first["tools"] == [{"type": "function", "name": "web_search", "description": "Search",
                               "parameters": {"type": "object"}, "strict": False}]
    assert all(t["type"] == "function" for t in first["tools"])  # no hosted web_search
    types = [item.get("type") for item in second["input"]]
    assert types == [None, "reasoning", "function_call", "function_call_output"]
    assert second["input"][1]["encrypted_content"] == "enc-1"
    assert second["input"][3] == {"type": "function_call_output", "call_id": "call_1",
                                  "output": "hit"}


@pytest.mark.anyio
async def test_cached_input_tokens_recorded():
    usage = dict(USAGE, input_tokens_details={"cached_tokens": 32})
    responses = [{"id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-sol",
                  "status": "completed",
                  "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                              "status": "completed",
                              "content": [{"type": "output_text", "text": "hi",
                                          "annotations": []}]}],
                  "usage": usage, "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}]

    def handler(request):
        return httpx.Response(200, json=responses.pop(0))

    client = openai.AsyncOpenAI(api_key="test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenAIAdapter("gpt-6-sol", client=client)

    turn = await adapter.start("S", "Q", TOOLS)
    # input_tokens is normalized to UNCACHED input (OpenAI reports cached as a subset)
    assert turn.usage.input_tokens == 100 - 32
    assert turn.usage.cached_input_tokens == 32
    assert turn.usage.cache_write_input_tokens == 0


@pytest.mark.anyio
async def test_incomplete_status_raises_truncated():
    resp = _response([])
    resp["status"] = "incomplete"
    resp["incomplete_details"] = {"reason": "max_output_tokens"}

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenAIAdapter("gpt-6-sol", client=client)

    with pytest.raises(TruncatedError, match="truncated: max_output_tokens") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert isinstance(exc_info.value, ModelFailureError)
    assert exc_info.value.failure_type == "truncated"
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 40)
    assert turn.stop_reason == "incomplete"


@pytest.mark.anyio
async def test_failed_status_raises_provider_error():
    resp = _response([])
    resp["status"] = "failed"
    resp["error"] = {"code": "server_error", "message": "boom"}

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenAIAdapter("gpt-6-sol", client=client)

    with pytest.raises(ProviderResponseError, match="failed:.*boom") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert not isinstance(exc_info.value, ModelFailureError)  # infrastructure: retryable
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 40)
    assert turn.stop_reason == "failed"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reason", "error_cls", "is_model_failure"),
    [("content_filter", RefusalError, True), ("something_new", ProviderResponseError, False)],
)
async def test_incomplete_non_token_reasons(reason, error_cls, is_model_failure):
    resp = _response([])
    resp["status"] = "incomplete"
    resp["incomplete_details"] = {"reason": reason}

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenAIAdapter("gpt-6-sol", client=client)

    with pytest.raises(error_cls, match=reason) as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert isinstance(exc_info.value, ModelFailureError) is is_model_failure
    assert exc_info.value.turn.stop_reason == "incomplete"


@pytest.mark.anyio
async def test_refusal_content_part_raises():
    resp = _response([
        {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
         "content": [{"type": "refusal", "refusal": "I can't help with that."}]},
    ])

    def handler(request):
        return httpx.Response(200, json=resp)

    client = openai.AsyncOpenAI(api_key="test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter = OpenAIAdapter("gpt-6-sol", client=client)

    with pytest.raises(RefusalError, match="I can't help") as exc_info:
        await adapter.start("S", "Q", TOOLS)
    assert exc_info.value.failure_type == "refusal"
    turn = exc_info.value.turn
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 40)
    assert turn.stop_reason == "completed"


@pytest.mark.anyio
async def test_aclose_leaves_injected_client_open():
    client = openai.AsyncOpenAI(
        api_key="test", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
    )
    adapter = OpenAIAdapter("gpt-6-sol", client=client)
    await adapter.aclose()
    assert client.is_closed() is False


@pytest.mark.anyio
async def test_aclose_closes_client_it_created(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    adapter = OpenAIAdapter("gpt-6-sol")  # no injected client -> adapter owns it
    await adapter.aclose()
    assert adapter._client.is_closed() is True


@pytest.mark.anyio
async def test_cache_write_tokens_are_split_out_of_uncached_input():
    usage = dict(USAGE, input_tokens_details={"cached_tokens": 30, "cache_write_tokens": 50})
    response = {"id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-sol",
                "status": "completed",
                "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "hi",
                                        "annotations": []}]}],
                "usage": usage, "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
    client = openai.AsyncOpenAI(api_key="test", max_retries=0, http_client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=response))))

    turn = await OpenAIAdapter("gpt-6-sol", client=client).start("S", "Q", TOOLS)

    # three disjoint input buckets: uncached + cache reads + cache writes = input_tokens
    assert (turn.usage.input_tokens, turn.usage.cached_input_tokens,
            turn.usage.cache_write_input_tokens) == (100 - 30 - 50, 30, 50)
