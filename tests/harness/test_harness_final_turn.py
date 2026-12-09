"""Final-turn nudge: one fixed instruction and tools disabled on the last allowed request."""

import json

import anthropic
import httpx
import openai
import pytest

from finretrieval_v2.harness.collection.collectors.harness.adapters.anthropic import AnthropicAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.openai import OpenAIAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.openrouter import OpenRouterAdapter
from finretrieval_v2.harness.collection.collectors.harness.loop import HarnessCollector
from finretrieval_v2.harness.collection.collectors.harness.prompt import (
    FINAL_TURN_MESSAGE,
    MAX_TURNS,
    final_turn_message_hash,
)
from finretrieval_v2.harness.collection.collectors.harness.tools import Tool, ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.types import (
    PendingToolCall,
    ToolResult,
    ToolSpec,
    Turn,
    TurnUsage,
)

TOOLS = [ToolSpec(name="web_search", description="Search", parameters={"type": "object"})]
RESULTS = [ToolResult(call_id="call_1", name="web_search", content="hit")]


def test_final_turn_message_is_fixed_and_hashed():
    assert FINAL_TURN_MESSAGE == (
        "Turn limit reached. Do not call any more tools. Give your final answer now, "
        "using the information you already have."
    )
    assert len(final_turn_message_hash()) == 12


class LoopingAdapter:
    """Calls a tool every turn; answers only when nudged (if `obeys`)."""

    def __init__(self, obeys: bool = True, answer: str | None = "Final answer"):
        self.obeys = obeys
        self.answer = answer
        self.final_instructions: list[str | None] = []

    def _tool_turn(self):
        return Turn(tool_calls=[PendingToolCall(call_id="c", name="web_search", arguments={})],
                    usage=TurnUsage(input_tokens=1, output_tokens=1))

    async def start(self, system, question, tools):
        return self._tool_turn()

    async def send(self, results, final_instruction=None):
        self.final_instructions.append(final_instruction)
        if final_instruction and self.obeys:
            return Turn(text=self.answer, usage=TurnUsage(input_tokens=1, output_tokens=1))
        return self._tool_turn()

    async def aclose(self):
        pass


def _collector(adapter):
    async def run(args):
        return ToolOutput(content="hit")

    return HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, adapter_factory=lambda: adapter,
        tools=[Tool(name="web_search", description="s", parameters={"type": "object"}, run=run)],
    )


@pytest.mark.anyio
async def test_nudged_final_turn_answers_successfully():
    adapter = LoopingAdapter()
    collector = _collector(adapter)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "success"
    assert response.response == "Final answer"
    assert stats.num_llm_requests == MAX_TURNS
    assert adapter.final_instructions.count(FINAL_TURN_MESSAGE) == 1
    assert adapter.final_instructions[-1] == FINAL_TURN_MESSAGE
    assert stats.harness["final_turn_nudge"] is True
    assert stats.harness["final_turn_message_hash"] == final_turn_message_hash()
    # the tool calls of the second-to-last turn were still executed before the nudge
    assert len(stats.tool_calls) == MAX_TURNS - 1


@pytest.mark.anyio
async def test_model_that_ignores_the_nudge_is_max_turns():
    adapter = LoopingAdapter(obeys=False)
    collector = _collector(adapter)
    await collector.start()

    response, stats = await collector.collect("q")

    assert (response.status, response.failure_type) == ("model_error", "max_turns")
    assert stats.num_llm_requests == MAX_TURNS
    assert stats.harness["final_turn_nudge"] is True


@pytest.mark.anyio
async def test_nudged_turn_without_text_is_empty_answer():
    adapter = LoopingAdapter(answer=None)
    collector = _collector(adapter)
    await collector.start()

    response, _ = await collector.collect("q")

    assert (response.status, response.failure_type) == ("model_error", "empty_answer")


@pytest.mark.anyio
async def test_short_question_is_not_nudged():
    class Quick(LoopingAdapter):
        async def send(self, results, final_instruction=None):
            self.final_instructions.append(final_instruction)
            return Turn(text="done")

    adapter = Quick()
    collector = _collector(adapter)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "success"
    assert adapter.final_instructions == [None]
    assert stats.harness["final_turn_nudge"] is False


# --- adapter request bodies (MockTransport) ---


def _capture(responses):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0))

    return requests, httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _anthropic_msg(content, stop):
    return {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def _openai_resp(output):
    return {"id": "r", "object": "response", "created_at": 0, "model": "gpt-6-sol",
            "status": "completed", "output": output, "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}


def _or_completion(message, finish):
    return {"id": "g", "object": "chat.completion", "created": 0, "model": "x",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


async def _anthropic_bodies(final):
    requests, http = _capture([
        _anthropic_msg([{"type": "tool_use", "id": "call_1", "name": "web_search",
                         "input": {"query": "q"}}], "tool_use"),
        _anthropic_msg([{"type": "text", "text": "Answer"}], "end_turn"),
    ])
    adapter = AnthropicAdapter("claude-opus-5-5", client=anthropic.AsyncAnthropic(
        api_key="t", max_retries=0, http_client=http))
    await adapter.start("SYSTEM", "q", TOOLS)
    await adapter.send(RESULTS, final_instruction=FINAL_TURN_MESSAGE if final else None)
    return requests


async def _openai_bodies(final):
    requests, http = _capture([
        _openai_resp([{"type": "function_call", "id": "fc", "call_id": "call_1",
                       "name": "web_search", "arguments": "{}", "status": "completed"}]),
        _openai_resp([{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": "Answer", "annotations": []}]}]),
    ])
    adapter = OpenAIAdapter("gpt-6-sol", client=openai.AsyncOpenAI(
        api_key="t", max_retries=0, http_client=http))
    await adapter.start("SYSTEM", "q", TOOLS)
    await adapter.send(RESULTS, final_instruction=FINAL_TURN_MESSAGE if final else None)
    return requests


async def _openrouter_bodies(final):
    requests, http = _capture([
        _or_completion({"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "web_search", "arguments": "{}"}}]}, "tool_calls"),
        _or_completion({"role": "assistant", "content": "Answer"}, "stop"),
    ])
    adapter = OpenRouterAdapter("x", client=openai.AsyncOpenAI(
        api_key="t", max_retries=0, http_client=http, base_url="https://openrouter.ai/api/v1"))
    await adapter.start("SYSTEM", "q", TOOLS)
    await adapter.send(RESULTS, final_instruction=FINAL_TURN_MESSAGE if final else None)
    return requests


@pytest.mark.anyio
async def test_anthropic_final_request_disables_tools_and_appends_instruction():
    first, final = await _anthropic_bodies(final=True)

    assert "tool_choice" not in first
    assert final["tool_choice"] == {"type": "none"}
    assert final["tools"] == first["tools"]  # still defined: history contains tool_use
    last = final["messages"][-1]
    assert last["role"] == "user"
    assert [b["type"] for b in last["content"]] == ["tool_result", "text"]
    assert last["content"][-1]["text"] == FINAL_TURN_MESSAGE


@pytest.mark.anyio
async def test_openai_final_request_disables_tools_and_appends_instruction():
    first, final = await _openai_bodies(final=True)

    assert "tool_choice" not in first
    assert final["tool_choice"] == "none"
    assert [i.get("type") for i in final["input"][-2:]] == ["function_call_output", None]
    assert final["input"][-1] == {"role": "user", "content": FINAL_TURN_MESSAGE}


@pytest.mark.anyio
async def test_openrouter_final_request_disables_tools_and_appends_instruction():
    first, final = await _openrouter_bodies(final=True)

    assert "tool_choice" not in first
    assert final["tool_choice"] == "none"
    assert [m["role"] for m in final["messages"][-2:]] == ["tool", "user"]
    assert final["messages"][-1]["content"] == FINAL_TURN_MESSAGE


@pytest.mark.parametrize("bodies", [_anthropic_bodies, _openai_bodies, _openrouter_bodies])
@pytest.mark.anyio
async def test_normal_send_is_unchanged(bodies):
    _, second = await bodies(final=False)

    assert "tool_choice" not in second
    assert FINAL_TURN_MESSAGE not in json.dumps(second)


@pytest.mark.anyio
async def test_identical_nudge_text_reaches_every_adapter():
    """Fairness: every provider receives the same instruction, verbatim, exactly once."""
    finals = [
        (await _anthropic_bodies(final=True))[-1],
        (await _openai_bodies(final=True))[-1],
        (await _openrouter_bodies(final=True))[-1],
    ]
    for body in finals:
        assert json.dumps(body).count(json.dumps(FINAL_TURN_MESSAGE)[1:-1]) == 1


def test_turn_cap_is_30_and_nudge_fires_on_request_30():
    assert MAX_TURNS == 30


@pytest.mark.anyio
async def test_nudge_is_the_30th_request_and_recorded():
    adapter = LoopingAdapter()
    collector = _collector(adapter)
    await collector.start()

    response, stats = await collector.collect("q")

    # start() + 29 sends; the 29th send (the 30th request) is the nudged one
    assert len(adapter.final_instructions) == 29
    assert adapter.final_instructions.index(FINAL_TURN_MESSAGE) == 28
    assert stats.num_llm_requests == 30
    assert stats.harness["max_turns"] == 30


@pytest.mark.anyio
async def test_every_adapter_sends_the_same_medium_effort():
    """Fairness: one effort level for every model under test (user decision 2026-09-26)."""
    from finretrieval_v2.harness.collection.collectors.harness.adapters.base import EFFORT

    anthropic_body = (await _anthropic_bodies(final=False))[0]
    openai_body = (await _openai_bodies(final=False))[0]
    openrouter_body = (await _openrouter_bodies(final=False))[0]

    assert EFFORT == "medium"
    assert anthropic_body["output_config"] == {"effort": "medium"}
    assert anthropic_body["thinking"] == {"type": "adaptive"}
    assert openai_body["reasoning"] == {"effort": "medium"}
    assert openrouter_body["reasoning"] == {"effort": "medium"}
