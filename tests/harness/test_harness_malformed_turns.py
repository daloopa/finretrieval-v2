"""Malformed provider turns: OpenRouter empty/null-finish, invalid JSON tool arguments."""

import json

import anthropic
import httpx
import openai
import pytest

from finretrieval_v2.harness.collection.collectors.harness.adapters.anthropic import AnthropicAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.base import ProviderResponseError
from finretrieval_v2.harness.collection.collectors.harness.adapters.openrouter import OpenRouterAdapter
from finretrieval_v2.harness.collection.collectors.harness.loop import HarnessCollector
from finretrieval_v2.harness.collection.collectors.harness.tools import Tool, ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.types import PendingToolCall, ToolSpec, Turn

TOOLS = [ToolSpec(name="web_search", description="Search", parameters={"type": "object"})]


def _client(payload, cls=openai.AsyncOpenAI, **kw):
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )
    return cls(api_key="t", max_retries=0, http_client=http, **kw)


def _completion(message, finish_reason):
    return {"id": "gen-1", "object": "chat.completion", "created": 0,
            "model": "deepseek/deepseek-v4-flash-0731",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100}}


@pytest.mark.anyio
async def test_openrouter_empty_content_with_null_finish_is_provider_error():
    client = _client(_completion({"role": "assistant", "content": ""}, None),
                     base_url="https://openrouter.ai/api/v1")
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    with pytest.raises(ProviderResponseError, match="finish_reason") as info:
        await adapter.start("SYSTEM", "q", TOOLS)

    assert info.value.turn.usage.input_tokens == 100  # partial turn kept for stats


@pytest.mark.anyio
async def test_openrouter_text_with_null_finish_is_still_accepted():
    client = _client(_completion({"role": "assistant", "content": "Answer"}, None),
                     base_url="https://openrouter.ai/api/v1")
    adapter = OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)

    turn = await adapter.start("SYSTEM", "q", TOOLS)

    assert turn.text == "Answer"


@pytest.mark.anyio
async def test_anthropic_non_dict_tool_input_becomes_invalid_json_marker():
    payload = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
               "content": [{"type": "tool_use", "id": "tu_1", "name": "web_search",
                            "input": "{not json"}],
               "stop_reason": "tool_use", "stop_sequence": None,
               "usage": {"input_tokens": 10, "output_tokens": 5}}
    adapter = AnthropicAdapter("claude-opus-5-5", client=_client(payload, anthropic.AsyncAnthropic))

    turn = await adapter.start("SYSTEM", "q", TOOLS)

    assert turn.tool_calls[0].arguments == {"_invalid_json": "{not json"}


class _Adapter:
    def __init__(self, arguments):
        self.arguments = arguments
        self.sent = None

    async def start(self, system, question, tools):
        return Turn(tool_calls=[PendingToolCall(call_id="c1", name="web_search",
                                                arguments=self.arguments)])

    async def send(self, results):
        self.sent = results
        return Turn(text="Answer")

    async def aclose(self):
        pass


@pytest.mark.anyio
async def test_invalid_json_arguments_are_a_tool_error_without_running_the_tool():
    ran = []

    async def run(args):
        ran.append(args)
        return ToolOutput(content="ran")

    raw = "{\"query\": \"AAPL" + "x" * 500
    adapter = _Adapter({"_invalid_json": raw})
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, adapter_factory=lambda: adapter,
        tools=[Tool(name="web_search", description="s", parameters={"type": "object"}, run=run)],
    )
    await collector.start()

    stats = (await collector._collect_once("q")).stats

    assert ran == []
    (result,) = adapter.sent
    assert result.is_error
    assert result.content.startswith("Error: tool arguments were not valid JSON: {\"query\": \"AAPL")
    assert len(result.content) < 300  # raw input is truncated
    assert stats.harness["tool_errors"] == 1
    assert stats.tool_calls[0].is_error


@pytest.mark.anyio
async def test_valid_arguments_still_run_the_tool():
    async def run(args):
        return ToolOutput(content=json.dumps(args))

    adapter = _Adapter({"query": "AAPL"})
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, adapter_factory=lambda: adapter,
        tools=[Tool(name="web_search", description="s", parameters={"type": "object"}, run=run)],
    )
    await collector.start()

    await collector._collect_once("q")

    assert adapter.sent[0].content == "{\"query\": \"AAPL\"}"
