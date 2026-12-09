"""MCP tools are exposed under bare names and recorded with the mcp__daloopa__ prefix."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent

import finretrieval_v2.harness.collection.collectors.harness.tools.mcp as mcp_module
from finretrieval_v2.harness.collection.collectors.harness.tools.mcp import (
    MCP_OUTPUT_MAX_CHARS,
    McpUnavailableError,
    daloopa_mcp_tools,
    wrap_mcp_tool,
)


class FakeSession:
    def __init__(self, result: CallToolResult):
        self.result = result
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return self.result


MCP_TOOL = SimpleNamespace(
    name="get_company_fundamentals",
    description="Get fundamentals",
    inputSchema={"type": "object", "properties": {"company_id": {"type": "integer"}}},
)


@pytest.mark.anyio
async def test_wrap_mcp_tool_names_and_output():
    session = FakeSession(CallToolResult(content=[TextContent(type="text", text="rev=1")]))
    tool = wrap_mcp_tool(session, MCP_TOOL, call_timeout=5)

    assert tool.name == "get_company_fundamentals"
    assert tool.stats_name == "mcp__daloopa__get_company_fundamentals"
    assert tool.spec.parameters == MCP_TOOL.inputSchema

    out = await tool.run({"company_id": 1})
    assert session.calls == [("get_company_fundamentals", {"company_id": 1})]
    assert out.content == "rev=1"
    assert out.is_error is False


@pytest.mark.anyio
async def test_wrap_mcp_tool_truncates_long_output():
    text = "x" * (MCP_OUTPUT_MAX_CHARS + 500)
    session = FakeSession(CallToolResult(content=[TextContent(type="text", text=text)]))
    tool = wrap_mcp_tool(session, MCP_TOOL, call_timeout=5)

    out = await tool.run({})
    assert MCP_OUTPUT_MAX_CHARS == 50_000
    assert out.content == (
        "x" * MCP_OUTPUT_MAX_CHARS + f"\n\n[truncated at {MCP_OUTPUT_MAX_CHARS} characters]"
    )


@pytest.mark.anyio
async def test_wrap_mcp_tool_keeps_output_at_cap():
    text = "y" * MCP_OUTPUT_MAX_CHARS
    session = FakeSession(CallToolResult(content=[TextContent(type="text", text=text)]))
    out = await wrap_mcp_tool(session, MCP_TOOL, call_timeout=5).run({})
    assert out.content == text


@pytest.mark.anyio
async def test_wrap_mcp_tool_propagates_is_error():
    session = FakeSession(
        CallToolResult(content=[TextContent(type="text", text="bad id")], isError=True)
    )
    out = await wrap_mcp_tool(session, MCP_TOOL, call_timeout=5).run({"company_id": -1})
    assert out.is_error is True


@pytest.mark.anyio
async def test_daloopa_mcp_tools_unreachable_raises_mcp_unavailable():
    """A closed port produces an ExceptionGroup from the anyio task group inside
    streamable_http_client; it must be classified as McpUnavailableError, not leak as-is."""
    with pytest.raises(McpUnavailableError) as exc_info:
        async with daloopa_mcp_tools(
            {"type": "http", "url": "http://127.0.0.1:9/mcp", "timeout": 2}
        ):
            pass
    assert "mcp_unavailable" in str(exc_info.value)


@pytest.mark.anyio
async def test_daloopa_mcp_tools_body_exception_propagates_unchanged(monkeypatch):
    """Once setup succeeded, an exception raised by the caller's `async with` body
    must propagate unchanged -- it is not a connection failure."""

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None, terminate_on_close=True):
        yield ("read", "write", lambda: None)

    class FakeSetupSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return False

        async def initialize(self):
            pass

        async def list_tools(self):
            return SimpleNamespace(tools=[])

    monkeypatch.setattr(mcp_module, "streamable_http_client", fake_streamable_http_client)
    monkeypatch.setattr(mcp_module, "ClientSession", lambda read, write: FakeSetupSession())

    class BoomError(Exception):
        pass

    with pytest.raises(BoomError):
        async with daloopa_mcp_tools({"type": "http", "url": "http://example.invalid/mcp"}):
            raise BoomError("boom from caller body")


# --- session-setup retries ---

import httpx  # noqa: E402

from finretrieval_v2.harness.collection.collectors.harness.tools.mcp import (  # noqa: E402
    MCP_SETUP_BACKOFF_S,
    MCP_SETUP_MAX_ATTEMPTS,
)


class _SetupSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def initialize(self):
        pass

    async def list_tools(self):
        return SimpleNamespace(tools=[MCP_TOOL])


def _flaky_transport(monkeypatch, failures: int, error=None):
    """streamable_http_client that fails the first `failures` setups, then works."""
    attempts = {"n": 0}

    @asynccontextmanager
    async def fake(url, *, http_client=None, terminate_on_close=True):
        attempts["n"] += 1
        if attempts["n"] <= failures:
            raise error or httpx.ConnectError("")
        yield ("read", "write", lambda: None)

    monkeypatch.setattr(mcp_module, "streamable_http_client", fake)
    monkeypatch.setattr(mcp_module, "ClientSession", lambda read, write: _SetupSession())
    return attempts


CONFIG = {"type": "http", "url": "http://example.invalid/mcp"}


@pytest.mark.anyio
async def test_setup_retries_then_succeeds(monkeypatch):
    attempts = _flaky_transport(monkeypatch, failures=2)
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async with daloopa_mcp_tools(CONFIG, sleep=fake_sleep) as tools:
        assert [t.name for t in tools] == ["get_company_fundamentals"]
        assert tools.setup_attempts == 3

    assert attempts["n"] == 3
    assert MCP_SETUP_MAX_ATTEMPTS == 3 and MCP_SETUP_BACKOFF_S == (1.0, 2.0)
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] < 1.3 and 2.0 <= sleeps[1] < 2.3  # backoff + small jitter


@pytest.mark.anyio
async def test_first_try_success_records_one_attempt(monkeypatch):
    _flaky_transport(monkeypatch, failures=0)

    async with daloopa_mcp_tools(CONFIG, sleep=None) as tools:
        assert tools.setup_attempts == 1


@pytest.mark.parametrize("error", [
    httpx.ConnectError(""),
    TimeoutError("setup timed out"),
    ExceptionGroup("unhandled errors in a TaskGroup", [httpx.ConnectError("refused")]),
])
@pytest.mark.anyio
async def test_setup_fails_three_times_is_mcp_unavailable(error, monkeypatch):
    attempts = _flaky_transport(monkeypatch, failures=10, error=error)
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    with pytest.raises(McpUnavailableError, match="mcp_unavailable") as info:
        async with daloopa_mcp_tools(CONFIG, sleep=fake_sleep):
            pass

    assert attempts["n"] == 3 and len(sleeps) == 2
    assert "3 setup attempts" in str(info.value)


@pytest.mark.anyio
async def test_failure_after_setup_is_never_retried(monkeypatch):
    attempts = _flaky_transport(monkeypatch, failures=0)

    async def fake_sleep(seconds):
        raise AssertionError("must not back off after setup succeeded")

    with pytest.raises(httpx.ConnectError):
        async with daloopa_mcp_tools(CONFIG, sleep=fake_sleep):
            raise httpx.ConnectError("transport died mid-question")

    assert attempts["n"] == 1
