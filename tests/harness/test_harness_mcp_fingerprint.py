"""FinRetrieval v2: the MCP server's identity and tool-list fingerprint are recorded per question."""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from finretrieval_v2.harness.collection.collectors.harness.tools import mcp as mcp_module
from finretrieval_v2.harness.collection.collectors.harness.tools.mcp import daloopa_mcp_tools, tool_list_fingerprint

T1 = SimpleNamespace(name="get_company_fundamentals", title=None, description="Fundamentals for a company.",
                     inputSchema={"type": "object", "properties": {"company_id": {"type": "integer"}}},
                     outputSchema=None, annotations=None)
T2 = SimpleNamespace(name="search_series", title=None, description="Find series by name.",
                     inputSchema={"type": "object"}, outputSchema=None, annotations=None)


def test_fingerprint_ignores_order_and_catches_any_change():
    h, snap = tool_list_fingerprint([T1, T2])
    assert len(h) == 16 and [d["name"] for d in snap] == ["get_company_fundamentals", "search_series"]
    assert tool_list_fingerprint([T2, T1])[0] == h                     # order doesn't matter
    reworded = SimpleNamespace(**{**vars(T2), "description": "Find series by their name."})
    assert tool_list_fingerprint([T1, reworded])[0] != h               # a reworded description does
    schema = SimpleNamespace(**{**vars(T1), "inputSchema": {"type": "object", "properties": {}}})
    assert tool_list_fingerprint([schema, T2])[0] != h                 # so does a schema change
    assert tool_list_fingerprint([T1])[0] != h                         # and a removed tool


class _Session:
    def __init__(self, init):
        self.init = init

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def initialize(self):
        return self.init

    async def list_tools(self):
        return SimpleNamespace(tools=[T1, T2])


def _transport(monkeypatch, init):
    @asynccontextmanager
    async def fake(url, *, http_client=None, terminate_on_close=True):
        yield ("read", "write", lambda: None)
    monkeypatch.setattr(mcp_module, "streamable_http_client", fake)
    monkeypatch.setattr(mcp_module, "ClientSession", lambda read, write: _Session(init))


CONFIG = {"type": "http", "url": "http://example.invalid/mcp"}


@pytest.mark.anyio
async def test_session_records_server_and_fingerprint(monkeypatch):
    _transport(monkeypatch, SimpleNamespace(serverInfo=SimpleNamespace(name="daloopa", version="3.2.1")))
    async with daloopa_mcp_tools(CONFIG, sleep=None) as tools:
        assert (tools.server_name, tools.server_version) == ("daloopa", "3.2.1")
        assert tools.tools_hash == tool_list_fingerprint([T1, T2])[0] and tools.tool_count == 2
        assert len(tools.tools_snapshot) == 2


@pytest.mark.anyio
async def test_server_without_info_still_fingerprints(monkeypatch):
    _transport(monkeypatch, None)                                      # as servers without serverInfo return
    async with daloopa_mcp_tools(CONFIG, sleep=None) as tools:
        assert tools.server_version is None and tools.tools_hash is not None


# Loop level: the fields reach the saved stats row (MCP arm), and stay empty on the web-only arm.
from finretrieval_v2.harness.collection.collectors.harness import loop as loop_module  # noqa: E402
from test_harness_cancel_faults import _collector, _tool  # noqa: E402  (same folder, as pytest imports it)
from finretrieval_v2.harness.collection.collectors.harness.tools.registry import ToolOutput  # noqa: E402


@pytest.mark.anyio
async def test_fingerprint_reaches_the_stats_row(tmp_path, monkeypatch):
    class Tools(list):
        setup_attempts = 1
        server_name, server_version = "daloopa", "3.2.1"
        tools_hash, tool_count = "abcdef0123456789", 7

    @asynccontextmanager
    async def fake(server_config):
        yield Tools()
    monkeypatch.setattr(loop_module, "daloopa_mcp_tools", fake)

    async def web_search(args):
        return ToolOutput(content="hit")

    collector = _collector(tmp_path, [_tool(web_search)], disable_mcp=False)
    await collector.start()
    _, stats = await collector.collect("q")
    h = stats.harness
    assert (h["mcp_server_name"], h["mcp_server_version"]) == ("daloopa", "3.2.1")
    assert (h["mcp_tools_hash"], h["mcp_tool_count"]) == ("abcdef0123456789", 7)


@pytest.mark.anyio
async def test_webonly_has_no_fingerprint(tmp_path):
    async def web_search(args):
        return ToolOutput(content="hit")

    collector = _collector(tmp_path, [_tool(web_search)], disable_mcp=True)
    await collector.start()
    _, stats = await collector.collect("q")
    assert stats.harness["mcp_tools_hash"] is None and stats.harness["mcp_server_version"] is None
