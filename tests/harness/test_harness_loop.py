"""HarnessCollector loop behavior, driven by a scripted fake adapter (no network)."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

import finretrieval_v2.harness.collection.collectors.harness.loop as loop_module
from finretrieval_v2.harness.collection.collectors.harness.adapters.base import (
    ProviderResponseError,
    RefusalError,
    TruncatedError,
    with_turn,
)
from finretrieval_v2.harness.collection.collectors.harness.loop import HarnessCollector
from finretrieval_v2.harness.llm_config import MODEL_REGISTRY
from finretrieval_v2.harness.collection.collectors.harness.prompt import FINAL_TURN_MESSAGE, MAX_TURNS
from finretrieval_v2.harness.collection.collectors.harness.tools import Tool, ToolFatalError, ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.types import PendingToolCall, Turn, TurnUsage


class FakeAdapter:
    def __init__(self, turns):
        self.turns = list(turns)
        self.started = None
        self.sent = []
        self.final_instructions = []
        self.closed = False

    async def start(self, system, question, tools):
        self.started = {"system": system, "question": question, "tools": [t.name for t in tools]}
        return self.turns.pop(0)

    async def send(self, results, final_instruction=None):
        self.sent.append(results)
        self.final_instructions.append(final_instruction)
        return self.turns.pop(0) if self.turns else self._repeat

    async def aclose(self):
        self.closed = True

    _repeat = None


class RaisingAdapter(FakeAdapter):
    """Raises on start() instead of returning a turn (e.g. a refusal/truncation error)."""

    def __init__(self, exc):
        super().__init__([])
        self.exc = exc

    async def start(self, system, question, tools):
        self.started = {"system": system, "question": question, "tools": [t.name for t in tools]}
        raise self.exc


def _tool(name, output=None, error=None, delay=0.0, record_name=None):
    async def run(args):
        await asyncio.sleep(delay)
        if error:
            raise error
        return output or ToolOutput(content=f"{name}:{args}")

    return Tool(name=name, description=name, parameters={"type": "object"}, run=run,
                record_name=record_name)


def _collector(adapter, tools, **kwargs):
    return HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False,
        adapter_factory=lambda: adapter, tools=tools, **kwargs,
    )


def _mcp_config(tmp_path):
    """Write a minimal valid .mcp.json with a 'daloopa' HTTP server (no env-var headers)."""
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps({"mcpServers": {"daloopa": {"type": "http", "url": "http://fake.test",
                                                 "headers": {}}}})
    )
    return path


def _mcp_collector(adapter, tools, tmp_path, **kwargs):
    return HarnessCollector(
        model="opus-5.5", disable_mcp=False, verbose=False,
        adapter_factory=lambda: adapter, tools=tools,
        mcp_config_path=_mcp_config(tmp_path), **kwargs,
    )


def _call(call_id, name="web_search", **args):
    return PendingToolCall(call_id=call_id, name=name, arguments=args)


@pytest.mark.anyio
async def test_tool_call_then_answer_records_stats():
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1", query="AAPL")], usage=TurnUsage(input_tokens=10, output_tokens=5)),
        Turn(text="Revenue was $391.0B", usage=TurnUsage(input_tokens=20, output_tokens=7)),
    ])
    tools = [_tool("web_search", ToolOutput(content="hit", credits=1))]
    collector = _collector(adapter, tools)
    await collector.start()

    result = await collector._collect_once("What was Apple's FY2024 revenue?")

    assert result.response_text == "Revenue was $391.0B"
    assert adapter.started["tools"] == ["web_search"]
    assert "financial research assistant" in adapter.started["system"]
    stats = result.stats
    assert stats.num_llm_requests == 2
    assert (stats.input_tokens, stats.output_tokens, stats.total_tokens) == (30, 12, 42)
    assert stats.tool_calls[0].name == "web_search"
    assert stats.tool_calls[0].input == {"query": "AAPL"}
    assert stats.tool_calls[0].output == "hit"
    assert stats.tool_cost_usd == pytest.approx(0.008)
    assert stats.harness["arm"] == "webonly"
    assert stats.harness["model_alias"] == "opus-5.5"
    assert stats.harness["search_backend"] == "tavily"
    assert stats.harness["mcp_output_max_chars"] == 50_000
    assert stats.model == "claude-opus-5-5"


@pytest.mark.anyio
async def test_parallel_calls_returned_in_one_send_in_order():
    """Two calls prove both concurrency and order preservation, without wall-clock timing.

    The first-listed ("slow") call can only finish after the second ("fast") one has
    started, so run sequentially it would block; the bounded wait turns that into a
    failure instead of a hang. Results must still come back in call order.
    """
    fast_started = asyncio.Event()

    async def slow_run(args):
        await asyncio.wait_for(fast_started.wait(), timeout=5)
        return ToolOutput(content="slow")

    async def fast_run(args):
        fast_started.set()
        return ToolOutput(content="fast")

    adapter = FakeAdapter([
        Turn(tool_calls=[_call("slow", name="web_search"), _call("fast", name="web_fetch")]),
        Turn(text="done"),
    ])
    slow = Tool(name="web_search", description="s", parameters={"type": "object"}, run=slow_run)
    fast = Tool(name="web_fetch", description="f", parameters={"type": "object"}, run=fast_run)
    collector = _collector(adapter, [slow, fast])
    await collector.start()

    await collector._collect_once("q")

    assert len(adapter.sent) == 1
    assert [r.call_id for r in adapter.sent[0]] == ["slow", "fast"]
    assert [r.content for r in adapter.sent[0]] == ["slow", "fast"]
    assert not any(r.is_error for r in adapter.sent[0]), "calls must run concurrently"


@pytest.mark.anyio
async def test_tool_exception_and_unknown_tool_become_error_results():
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1"), _call("c2", name="no_such_tool")]),
        Turn(text="answer"),
    ])
    collector = _collector(adapter, [_tool("web_search", error=RuntimeError("tavily 502"))])
    await collector.start()

    result = await collector._collect_once("q")

    first, second = adapter.sent[0]
    assert first.is_error and "tavily 502" in first.content
    assert second.is_error and "unknown tool" in second.content
    assert result.response_text == "answer"
    assert all(tc.is_error for tc in result.stats.tool_calls)
    assert result.stats.harness["tool_errors"] == 2


@pytest.mark.anyio
async def test_provenance_records_response_timeout_and_prompt_date(monkeypatch):
    from datetime import date

    dates = iter([date(2026, 9, 25), date(2026, 9, 26), date(2026, 9, 27)])

    class FakeDate(date):
        @classmethod
        def today(cls):
            return next(dates)

    monkeypatch.setattr(loop_module, "date", FakeDate)
    adapter = FakeAdapter([Turn(tool_calls=[_call("c1")]), Turn(text="answer")])
    collector = _collector(adapter, [_tool("web_search")], response_timeout=1200)
    await collector.start()

    result = await collector._collect_once("q")

    # The date is read once per question, and the prompt shows that same date
    assert result.stats.harness["prompt_date"] == "2026-09-25"
    assert "Today's date is 2026-09-25" in adapter.started["system"]
    assert result.stats.harness["response_timeout_s"] == 1200


@pytest.mark.anyio
async def test_tool_errors_zero_when_all_tools_succeed():
    adapter = FakeAdapter([Turn(tool_calls=[_call("c1")]), Turn(text="answer")])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    result = await collector._collect_once("q")

    assert result.stats.harness["tool_errors"] == 0


@pytest.mark.anyio
async def test_error_outputs_are_marked_uniformly_for_every_provider():
    """An is_error result (e.g. MCP isError) reaches the model prefixed 'Error: ', once."""
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1", name="mcp_tool"), _call("c2", name="web_fetch"),
                         _call("c3", name="web_search")]),
        Turn(text="answer"),
    ])
    tools = [
        _tool("mcp_tool", ToolOutput(content="company not found", is_error=True)),
        _tool("web_fetch", ToolOutput(content="Error: domain is blocked", is_error=True)),
        _tool("web_search", ToolOutput(content="plain hit")),
    ]
    collector = _collector(adapter, tools)
    await collector.start()

    result = await collector._collect_once("q")

    mcp, fetch, search = adapter.sent[0]
    assert mcp.content == "Error: company not found"
    assert fetch.content == "Error: domain is blocked"  # not double-prefixed
    assert search.content == "plain hit"  # non-errors untouched
    assert result.stats.tool_calls[0].output == "Error: company not found"


@pytest.mark.anyio
async def test_fatal_tool_error_fails_the_question():
    adapter = FakeAdapter([Turn(tool_calls=[_call("c1")]), Turn(text="never")])
    collector = _collector(adapter, [_tool("web_search", error=ToolFatalError("tavily_fatal: HTTP 432"))])
    await collector.start()

    response, _ = await collector.collect("q")

    assert response.status == "error"
    assert "tavily_fatal" in response.error_message
    assert adapter.sent == []


@pytest.mark.anyio
async def test_fatal_tool_error_cancels_sibling_tool_calls():
    """asyncio.TaskGroup must cancel the slow sibling when the fatal tool raises.

    asyncio.gather does NOT cancel siblings by default when one raises: the other
    coroutine keeps running in the background as an orphaned task. The slow tool here
    waits on an event that is never set, so it can only end by being cancelled; its
    CancelledError handler records that deterministically (no wall-clock timing).
    """
    state = {"started": False, "cancelled": False, "finished": False}
    never = asyncio.Event()

    async def slow_run(args):
        state["started"] = True
        try:
            await never.wait()
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise
        state["finished"] = True
        return ToolOutput(content="slow done")

    async def fatal_run(args):
        await asyncio.sleep(0)  # let the slow sibling start first
        raise ToolFatalError("tavily_fatal: HTTP 432")

    slow_tool = Tool(name="web_search", description="s", parameters={"type": "object"}, run=slow_run)
    fatal_tool = Tool(name="web_fetch", description="f", parameters={"type": "object"}, run=fatal_run)

    adapter = FakeAdapter([
        Turn(tool_calls=[_call("slow", name="web_search"), _call("fatal", name="web_fetch")]),
        Turn(text="never"),
    ])
    collector = _collector(adapter, [slow_tool, fatal_tool])
    await collector.start()

    # Bounded: if the sibling weren't cancelled and the loop waited on it, fail, don't hang
    response, _ = await asyncio.wait_for(collector.collect("q"), timeout=5)

    assert response.status == "error"
    assert state["started"] is True
    assert state["cancelled"] is True, "the slow tool call should have been cancelled"
    assert state["finished"] is False


@pytest.mark.anyio
async def test_mcp_tools_recorded_with_prefix():
    adapter = FakeAdapter([Turn(tool_calls=[_call("c1", name="get_company_fundamentals")]),
                           Turn(text="ok")])
    tool = _tool("get_company_fundamentals", record_name="mcp__daloopa__get_company_fundamentals")
    collector = _collector(adapter, [tool])
    await collector.start()

    result = await collector._collect_once("q")

    assert result.stats.tool_calls[0].name == "mcp__daloopa__get_company_fundamentals"


@pytest.mark.anyio
async def test_duplicate_tool_names_raise_before_calling_adapter():
    dupe_a = _tool("web_search")
    dupe_b = _tool("web_search")  # e.g. an MCP tool colliding with a web tool
    adapter = FakeAdapter([Turn(text="unused")])
    collector = _collector(adapter, [dupe_a, dupe_b])
    await collector.start()

    with pytest.raises(ValueError, match="duplicate tool names"):
        await collector._collect_once("q")

    assert adapter.started is None


@pytest.mark.anyio
async def test_turn_cap_yields_model_error_response_with_partial_stats():
    looping = Turn(
        tool_calls=[_call("c")], usage=TurnUsage(input_tokens=3, output_tokens=2)
    )
    adapter = FakeAdapter([looping])
    adapter._repeat = looping
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "model_error"
    assert response.failure_type == "max_turns"
    assert "max_turns" in response.error_message
    assert len(adapter.sent) == MAX_TURNS - 1
    # Only the last allowed request carried the final-turn nudge
    assert adapter.final_instructions[:-1] == [None] * (MAX_TURNS - 2)
    assert adapter.final_instructions[-1] == FINAL_TURN_MESSAGE
    assert stats is not None
    assert stats.num_llm_requests == MAX_TURNS
    assert stats.harness["final_turn_nudge"] is True
    assert stats.total_tokens > 0


@pytest.mark.anyio
async def test_empty_final_text_is_a_failure():
    adapter = FakeAdapter([Turn(text=None)])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "model_error"
    assert response.failure_type == "empty_answer"
    assert "empty_answer" in response.error_message
    assert stats is not None


@pytest.mark.anyio
async def test_truncated_turn_still_counted_in_stats():
    """A TruncatedError's attached turn must still contribute tokens/stop_reason to stats."""
    turn = Turn(
        text=None, stop_reason="max_tokens", usage=TurnUsage(input_tokens=7, output_tokens=3)
    )
    err = with_turn(TruncatedError("truncated: max_tokens"), turn)
    adapter = RaisingAdapter(err)
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "model_error"
    assert response.failure_type == "truncated"
    assert stats is not None
    assert stats.num_llm_requests == 1
    assert stats.input_tokens == 7
    assert stats.output_tokens == 3
    assert stats.harness["stop_reasons"][-1] == "max_tokens"


@pytest.mark.anyio
async def test_cached_input_tokens_summed_in_harness_stats():
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1")], usage=TurnUsage(
            input_tokens=10, output_tokens=5, cached_input_tokens=0, cache_write_input_tokens=8)),
        Turn(text="done", usage=TurnUsage(
            input_tokens=3, output_tokens=2, cached_input_tokens=8, cache_write_input_tokens=1)),
    ])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    result = await collector._collect_once("q")

    stats = result.stats
    assert stats.input_tokens == 13  # uncached input only
    assert stats.output_tokens == 7
    assert stats.total_tokens == 13 + 8 + 9 + 7  # uncached + cached + writes + output
    assert stats.harness["cached_input_tokens"] == 8
    assert stats.harness["cache_write_input_tokens"] == 9


@pytest.mark.anyio
async def test_stop_reasons_recorded_in_harness_stats():
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1")], stop_reason="tool_use"),
        Turn(text="done", stop_reason="end_turn"),
    ])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    result = await collector._collect_once("q")

    assert result.stats.harness["stop_reasons"] == ["tool_use", "end_turn"]


@pytest.mark.anyio
async def test_max_output_tokens_recorded_in_harness_stats():
    adapter = FakeAdapter([Turn(text="done")])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    result = await collector._collect_once("q")

    assert result.stats.harness["max_output_tokens"] == loop_module.MAX_OUTPUT_TOKENS


@pytest.mark.anyio
async def test_cost_usd_set_when_every_turn_reports_cost():
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1")], usage=TurnUsage(input_tokens=1, output_tokens=1, cost_usd=0.01)),
        Turn(text="done", usage=TurnUsage(input_tokens=1, output_tokens=1, cost_usd=0.02)),
    ])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    result = await collector._collect_once("q")

    assert result.stats.cost_usd == pytest.approx(0.03)
    assert result.stats.harness["cost_reported_turns"] == 2


@pytest.mark.anyio
async def test_cost_usd_none_when_any_turn_missing_cost():
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1")], usage=TurnUsage(input_tokens=1, output_tokens=1, cost_usd=0.01)),
        Turn(text="done", usage=TurnUsage(input_tokens=1, output_tokens=1)),  # no cost reported
    ])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    result = await collector._collect_once("q")

    assert result.stats.cost_usd is None
    assert result.stats.harness["cost_reported_turns"] == 1


@pytest.mark.anyio
async def test_adapter_closed_after_success():
    adapter = FakeAdapter([Turn(text="done")])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    await collector._collect_once("q")

    assert adapter.closed is True


@pytest.mark.anyio
async def test_adapter_closed_after_error():
    adapter = FakeAdapter([Turn(tool_calls=[_call("c1")]), Turn(text="never")])
    collector = _collector(adapter, [_tool("web_search", error=ToolFatalError("tavily_fatal: HTTP 432"))])
    await collector.start()

    await collector.collect("q")

    assert adapter.closed is True


@pytest.mark.anyio
async def test_run_without_start_raises_when_mcp_arm_selected():
    adapter = FakeAdapter([Turn(text="unused")])
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=False, verbose=False,
        adapter_factory=lambda: adapter, tools=[_tool("web_search")],
    )
    # start() intentionally not called: _mcp_server_config is still None.

    response, _ = await collector.collect("q")

    assert response.status == "error"
    assert "start() not called" in response.error_message


@pytest.mark.anyio
async def test_mcp_cancel_leak_converts_to_unavailable(tmp_path, monkeypatch):
    """A CancelledError that leaks out of the MCP session (anyio bug) must not kill the job."""

    @asynccontextmanager
    async def fake_leaky_mcp_tools(server_config):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)
        yield []  # pragma: no cover - unreachable

    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", fake_leaky_mcp_tools)

    adapter = FakeAdapter([Turn(text="ok")])
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path)
    await collector.start()

    response, _ = await collector.collect("q")

    assert response.status == "error"
    assert "mcp_unavailable" in response.error_message


@pytest.mark.anyio
async def test_response_timeout_still_times_out_webonly():
    class SlowStartAdapter(FakeAdapter):
        async def start(self, system, question, tools):
            await asyncio.sleep(5)
            return await super().start(system, question, tools)

    adapter = SlowStartAdapter([Turn(text="never")])
    collector = _collector(adapter, [_tool("web_search")], response_timeout=1)
    await collector.start()

    response, _ = await collector.collect("q")

    assert response.status == "timeout"


@pytest.mark.anyio
async def test_response_timeout_keeps_partial_stats():
    """A timeout that hits mid-tool-call still yields stats for the turn(s) already done."""
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1")], usage=TurnUsage(input_tokens=5, output_tokens=3)),
    ])
    slow_tool = _tool("web_search", delay=5)
    collector = _collector(adapter, [slow_tool], response_timeout=1)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "timeout"
    assert stats is not None
    assert stats.num_llm_requests == 1
    assert stats.total_tokens > 0


@pytest.mark.anyio
async def test_response_timeout_still_times_out_with_mcp(tmp_path, monkeypatch):
    @asynccontextmanager
    async def fake_normal_mcp_tools(server_config):
        yield []

    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", fake_normal_mcp_tools)

    class SlowStartAdapter(FakeAdapter):
        async def start(self, system, question, tools):
            await asyncio.sleep(5)
            return await super().start(system, question, tools)

    adapter = SlowStartAdapter([Turn(text="never")])
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path, response_timeout=1)
    await collector.start()

    response, _ = await collector.collect("q")

    assert response.status == "timeout"


@pytest.mark.anyio
async def test_start_validates_mcp_config_before_creating_tavily_client(monkeypatch, tmp_path):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=False, verbose=False,
        mcp_config_path=tmp_path / "missing.json",  # doesn't exist -> no 'daloopa' server
    )

    with pytest.raises(ValueError, match="No 'daloopa' server"):
        await collector.start()

    assert collector._tavily is None


@pytest.mark.anyio
async def test_start_checks_provider_api_key_when_no_adapter_factory(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        await collector.start()


@pytest.mark.anyio
async def test_start_skips_api_key_check_when_adapter_factory_injected(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, adapter_factory=lambda: None
    )

    await collector.start()  # must not raise


@pytest.mark.anyio
async def test_start_checks_openrouter_api_key_for_openrouter_model(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    collector = HarnessCollector(model="deepseek-v4-pro-0813", disable_mcp=True, verbose=False)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        await collector.start()


@pytest.mark.anyio
async def test_start_surfaces_adapter_build_errors(monkeypatch):
    """A real adapter-construction failure (bad base_url, an SDK TypeError, ...) must
    surface at start() even though the key IS set, instead of being swallowed so that
    start() reports ready and every subsequent question fails instead."""
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")

    def _boom(config):
        raise TypeError("bad adapter config")

    monkeypatch.setattr(
        "finretrieval_v2.harness.collection.collectors.harness.adapters.create_adapter", _boom
    )
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False)

    with pytest.raises(TypeError, match="bad adapter config"):
        await collector.start()


@pytest.mark.anyio
async def test_start_fails_fast_on_unsupported_provider_before_key_check(monkeypatch):
    """A native Google alias has no harness adapter; that must surface even when the key
    the (skipped) key check would otherwise complain about is also missing."""
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    collector = HarnessCollector(model="gemini-3.8-flash", disable_mcp=True, verbose=False)

    with pytest.raises(NotImplementedError, match="gemini-3.8-flash-or"):
        await collector.start()


@pytest.mark.anyio
async def test_stop_clears_tavily_client(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    # adapter_factory is provided so start() doesn't need the (Task 9) create_adapter default.
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, adapter_factory=lambda: None
    )
    await collector.start()
    assert collector._tavily is not None

    await collector.stop()

    assert collector._tavily is None


@pytest.mark.parametrize("alias", list(MODEL_REGISTRY.keys()))
def test_constructor_resolves_every_registry_alias_to_itself(alias):
    """Passing a MODEL_REGISTRY alias must round-trip to the same alias (not some other
    alias sharing the same model_id), since stats/provenance key off self.alias."""
    collector = HarnessCollector(model=alias, disable_mcp=True, adapter_factory=lambda: None)

    assert collector.alias == alias


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc",
    [RefusalError("refusal: no"), TruncatedError("truncated: max_tokens")],
)
async def test_model_failure_is_retried_within_max_retries(exc, monkeypatch):
    """Retry-until-success policy: a model failure gets another attempt like any failure."""
    monkeypatch.setattr("finretrieval_v2.harness.collection.base_collector.random.uniform", lambda a, b: 0)
    calls = []

    def factory():
        calls.append(1)
        return RaisingAdapter(with_turn(exc, Turn(usage=TurnUsage(input_tokens=1))))

    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, max_retries=2,
        adapter_factory=factory, tools=[_tool("web_search")],
    )
    await collector.start()

    response, stats = await collector.collect("q")

    assert len(calls) == 3  # first attempt + 2 retries
    assert response.status == "model_error"  # still failing after the last attempt
    assert response.failure_type == exc.failure_type
    assert response.retry_count == 2
    assert stats is not None and stats.input_tokens == 1
    # the two earlier (paid) attempts are recorded on the final stats row
    assert [a["input_tokens"] for a in stats.harness["prior_attempts"]] == [1, 1]


@pytest.mark.anyio
async def test_model_failure_then_success_keeps_prior_attempt_cost(monkeypatch):
    monkeypatch.setattr("finretrieval_v2.harness.collection.base_collector.random.uniform", lambda a, b: 0)
    adapters = [
        RaisingAdapter(with_turn(RefusalError("refusal: x"),
                                 Turn(usage=TurnUsage(input_tokens=7, output_tokens=3)))),
        FakeAdapter([Turn(text="Answer", usage=TurnUsage(input_tokens=5, output_tokens=2))]),
    ]
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, max_retries=1,
        adapter_factory=lambda: adapters.pop(0), tools=[_tool("web_search")],
    )
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "success" and response.retry_count == 1
    assert (stats.input_tokens, stats.output_tokens) == (5, 2)  # final attempt only
    (prior,) = stats.harness["prior_attempts"]
    assert (prior["input_tokens"], prior["output_tokens"]) == (7, 3)
    assert prior["status"] == "model_error" and prior["failure_type"] == "refusal"


@pytest.mark.anyio
async def test_first_try_success_has_no_prior_attempts():
    adapter = FakeAdapter([Turn(text="Answer")])
    collector = _collector(adapter, [_tool("web_search")])
    await collector.start()

    _, stats = await collector.collect("q")

    assert stats.harness["prior_attempts"] == []


@pytest.mark.anyio
async def test_provider_error_is_retried(monkeypatch):
    """A provider-side failure (OpenAI status=failed etc.) is infrastructure: retried."""
    monkeypatch.setattr("finretrieval_v2.harness.collection.base_collector.random.uniform", lambda a, b: 0)
    adapters = [
        RaisingAdapter(with_turn(ProviderResponseError("failed: boom"), Turn())),
        FakeAdapter([Turn(text="42")]),
    ]
    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, max_retries=1,
        adapter_factory=lambda: adapters.pop(0), tools=[_tool("web_search")],
    )
    await collector.start()

    response, _ = await collector.collect("q")

    assert response.status == "success"
    assert response.retry_count == 1


@asynccontextmanager
async def _task_group_mcp_tools(server_config):
    """Real shape of daloopa_mcp_tools: yields inside an anyio task group with a live child.

    mcp's streamable_http_client / ClientSession hold such task groups, so an exception
    raised in the caller's `async with` body comes back wrapped in an ExceptionGroup.
    """
    import anyio

    async with anyio.create_task_group() as tg:
        tg.start_soon(anyio.sleep_forever)
        try:
            yield []
        finally:
            tg.cancel_scope.cancel()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc",
    [RefusalError("refusal: cyber"), loop_module.MaxTurnsError("max_turns: cap")],
    ids=["refusal", "max_turns"],
)
async def test_mcp_arm_model_failure_survives_task_group(exc, tmp_path, monkeypatch):
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", _task_group_mcp_tools)
    monkeypatch.setattr("finretrieval_v2.harness.collection.base_collector.random.uniform", lambda a, b: 0)
    adapter = RaisingAdapter(with_turn(exc, Turn(usage=TurnUsage(input_tokens=7))))
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path, max_retries=2)
    await collector.start()

    response, stats = await collector.collect("q")

    # the ModelFailureError survives the MCP task group, is retried, and stays model_error
    assert response.status == "model_error"
    assert response.failure_type == exc.failure_type
    assert response.retry_count == 2
    assert stats is not None and stats.input_tokens == 7
    assert len(stats.harness["prior_attempts"]) == 2
    assert stats.harness["arm"] == "mcp"


@pytest.mark.anyio
async def test_mcp_arm_provider_error_keeps_partial_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", _task_group_mcp_tools)
    adapter = RaisingAdapter(
        with_turn(ProviderResponseError("failed: boom"), Turn(usage=TurnUsage(input_tokens=3)))
    )
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "error"
    assert "failed: boom" in response.error_message
    assert "TaskGroup" not in response.error_message
    assert stats is not None and stats.input_tokens == 3


@pytest.mark.anyio
async def test_mcp_arm_tool_fatal_error_still_fails_question(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", _task_group_mcp_tools)
    adapter = FakeAdapter([Turn(tool_calls=[_call("c1")]), Turn(text="never")])
    tools = [_tool("web_search", error=ToolFatalError("tavily_fatal: HTTP 432: out of credits"))]
    collector = _mcp_collector(adapter, tools, tmp_path)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "error"
    assert "tavily_fatal" in response.error_message
    assert stats is not None


@pytest.mark.anyio
async def test_mcp_arm_success_through_task_group(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", _task_group_mcp_tools)
    adapter = FakeAdapter([
        Turn(tool_calls=[_call("c1")], usage=TurnUsage(input_tokens=2)),
        Turn(text="Revenue was $1B", usage=TurnUsage(input_tokens=4)),
    ])
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "success"
    assert response.response == "Revenue was $1B"
    assert stats.input_tokens == 6


@pytest.mark.anyio
async def test_mcp_arm_timeout_through_task_group(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", _task_group_mcp_tools)

    class SlowSecondTurnAdapter(FakeAdapter):
        async def send(self, results):
            await asyncio.sleep(5)
            return await super().send(results)

    adapter = SlowSecondTurnAdapter([
        Turn(tool_calls=[_call("c1")], usage=TurnUsage(input_tokens=5)), Turn(text="never"),
    ])
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path, response_timeout=1)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "timeout"
    assert stats is not None and stats.input_tokens == 5


@pytest.mark.anyio
async def test_prior_attempts_survive_a_final_attempt_without_stats(tmp_path, monkeypatch):
    """Final attempt dies at MCP setup (no stats at all): earlier paid attempts still count."""
    monkeypatch.setattr("finretrieval_v2.harness.collection.base_collector.random.uniform", lambda a, b: 0)
    sessions = {"n": 0}

    @asynccontextmanager
    async def flaky_mcp(server_config):
        sessions["n"] += 1
        if sessions["n"] > 1:
            raise loop_module.McpUnavailableError("mcp_unavailable: ConnectError")
        yield []

    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", flaky_mcp)
    adapter = RaisingAdapter(with_turn(RefusalError("refusal: x"),
                                       Turn(usage=TurnUsage(input_tokens=7, output_tokens=3))))
    collector = _mcp_collector(adapter, [_tool("web_search")], tmp_path, max_retries=1)
    await collector.start()

    response, stats = await collector.collect("q")

    assert response.status == "error" and "mcp_unavailable" in response.error_message
    assert stats is not None and stats.num_llm_requests == 0 and stats.input_tokens == 0
    (prior,) = stats.harness["prior_attempts"]
    assert (prior["input_tokens"], prior["num_llm_requests"], prior["status"]) == (
        7, 1, "model_error")
