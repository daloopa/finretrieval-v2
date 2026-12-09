"""Leaked cancellations and an MCP transport dying mid-question become normal error rows."""

import asyncio
import json
from contextlib import asynccontextmanager

import anyio
import pytest

import finretrieval_v2.harness.collection.collectors.harness.loop as loop_module
from finretrieval_v2.harness.collection.collectors.harness.loop import HarnessCollector
from finretrieval_v2.harness.collection.collectors.harness.tools import Tool, ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.types import PendingToolCall, Turn, TurnUsage


class OneCallAdapter:
    """Turn 1 calls `tool`; turn 2 answers."""

    def __init__(self, tool="web_search"):
        self.tool = tool

    async def start(self, system, question, tools):
        return Turn(tool_calls=[PendingToolCall(call_id="c1", name=self.tool, arguments={})],
                    usage=TurnUsage(input_tokens=10, output_tokens=2), stop_reason="tool_use")

    async def send(self, results):
        return Turn(text="Answer", usage=TurnUsage(input_tokens=5, output_tokens=1))

    async def aclose(self):
        pass


def _tool(run, name="web_search"):
    return Tool(name=name, description=name, parameters={"type": "object"}, run=run)


def _collector(tmp_path, tools, disable_mcp, timeout=5):
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"daloopa": {"type": "http", "url": "http://x",
                                                            "headers": {}}}}))
    return HarnessCollector(model="opus-5.5", disable_mcp=disable_mcp, verbose=False,
                            max_retries=0, response_timeout=timeout, mcp_config_path=cfg,
                            adapter_factory=lambda: OneCallAdapter(), tools=tools)


def _dying_session(kind: str, kill: asyncio.Event):
    """daloopa_mcp_tools stand-in whose anyio task group fails mid-question.

    die: a transport task raises (the body is cancelled, the group raises the root cause).
    cancel_scope: the group's own scope is cancelled (the `async with` swallows it).
    """

    @asynccontextmanager
    async def fake(server_config):
        async with anyio.create_task_group() as tg:
            async def transport():
                await kill.wait()
                if kind == "die":
                    raise RuntimeError("transport died")
                tg.cancel_scope.cancel()

            tg.start_soon(transport)
            try:
                yield []
            finally:
                tg.cancel_scope.cancel()

    return fake


@pytest.mark.parametrize(("kind", "expected"), [
    ("die", "mcp_unavailable: RuntimeError: transport died"),
    ("cancel_scope", "mcp_unavailable: MCP session cancelled mid-question"),
])
@pytest.mark.anyio
async def test_mcp_transport_death_is_mcp_unavailable_with_partial_stats(
    kind, expected, tmp_path, monkeypatch
):
    kill = asyncio.Event()
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", _dying_session(kind, kill))

    async def web_search(args):
        kill.set()
        await asyncio.sleep(5)  # the transport dies while this call is in flight
        return ToolOutput(content="never")

    collector = _collector(tmp_path, [_tool(web_search)], disable_mcp=False)
    await collector.start()

    response, stats = await asyncio.wait_for(collector.collect("q"), timeout=10)

    assert response.status == "error"
    assert expected in response.error_message
    assert stats is not None and stats.num_llm_requests == 1
    assert stats.input_tokens == 10


@pytest.mark.anyio
async def test_leaked_cancel_on_webonly_arm_is_an_error_row(tmp_path):
    async def leaky(args):
        raise asyncio.CancelledError()  # e.g. a library leaking a cancel out of a tool call

    collector = _collector(tmp_path, [_tool(leaky)], disable_mcp=True)
    await collector.start()

    response, stats = await asyncio.wait_for(collector.collect("q"), timeout=10)

    assert response.status == "error"
    assert "cancelled" in response.error_message
    assert stats is not None and stats.num_llm_requests == 1


@pytest.mark.anyio
async def test_webonly_response_timeout_is_still_a_timeout(tmp_path):
    async def slow(args):
        await asyncio.sleep(5)
        return ToolOutput(content="never")

    collector = _collector(tmp_path, [_tool(slow)], disable_mcp=True, timeout=0.2)
    await collector.start()

    response, stats = await asyncio.wait_for(collector.collect("q"), timeout=10)

    assert response.status == "timeout"
    assert stats is not None and stats.num_llm_requests == 1


@pytest.mark.anyio
async def test_mcp_setup_attempts_recorded_in_provenance(tmp_path, monkeypatch):
    class Tools(list):
        setup_attempts = 2

    @asynccontextmanager
    async def fake(server_config):
        yield Tools()

    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", fake)

    async def web_search(args):
        return ToolOutput(content="hit")

    collector = _collector(tmp_path, [_tool(web_search)], disable_mcp=False)
    await collector.start()

    _, stats = await collector.collect("q")

    assert stats.harness["mcp_setup_attempts"] == 2


@pytest.mark.anyio
async def test_webonly_has_no_mcp_setup_attempts(tmp_path):
    async def web_search(args):
        return ToolOutput(content="hit")

    collector = _collector(tmp_path, [_tool(web_search)], disable_mcp=True)
    await collector.start()

    _, stats = await collector.collect("q")

    assert stats.harness["mcp_setup_attempts"] is None
