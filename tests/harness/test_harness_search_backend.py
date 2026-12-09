"""HarnessCollector with --search-backend openai: start-up checks, cost, provenance."""

import json

import httpx
import openai
import pytest

import finretrieval_v2.harness.collection.collectors.harness.loop as loop_module
from finretrieval_v2.harness.collection.collectors.harness.loop import HarnessCollector
from finretrieval_v2.harness.collection.collectors.harness.prompt import HARNESS_VERSION
from finretrieval_v2.harness.collection.collectors.harness.tools import Tool, ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.tools.openai_search import (
    OPENAI_SEARCH_CONFIG,
    OPENAI_WEB_SEARCH_USD_PER_CALL,
    fetch_instructions_hash,
    search_instructions_hash,
)
from finretrieval_v2.harness.collection.collectors.harness.tools.web import SEARCH_CONFIG
from finretrieval_v2.harness.collection.collectors.harness.types import PendingToolCall, Turn, TurnUsage


class FakeAdapter:
    def __init__(self, turns):
        self.turns = list(turns)

    async def start(self, system, question, tools):
        self.tools = [t.name for t in tools]
        return self.turns.pop(0)

    async def send(self, results):
        self.results = results
        return self.turns.pop(0)

    async def aclose(self):
        pass


def _turns():
    return [
        Turn(tool_calls=[PendingToolCall(call_id="c1", name="web_search", arguments={"query": "q"}),
                         PendingToolCall(call_id="c2", name="web_fetch", arguments={"url": "u"})],
             usage=TurnUsage(input_tokens=10, output_tokens=5)),
        Turn(text="Answer", usage=TurnUsage(input_tokens=20, output_tokens=7)),
    ]


def _tool(name, output):
    async def run(args):
        return output

    return Tool(name=name, description=name, parameters={"type": "object"}, run=run)


def _registry(tmp_path, luna=True):
    models = {"opus-5.5": {"provider": "anthropic", "family": "claude",
                           "launch_date": "2026-09-01", "display_name": "Opus 5.5"}}
    if luna:
        models["gpt-6-luna"] = {"provider": "openai", "family": "gpt",
                                "launch_date": "2026-09-22", "display_name": "GPT-6 Luna",
                                "input_price_per_mtok": 0.1, "output_price_per_mtok": 0.5,
                                "cache_read_price_per_mtok": 0.01}
    path = tmp_path / "registry.yaml"
    path.write_text(json.dumps({"models": models}))  # JSON is valid YAML
    return path


def test_default_backend_is_tavily():
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False)
    assert collector.search_backend == "tavily"


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="search_backend"):
        HarnessCollector(model="opus-5.5", search_backend="bing")


def test_search_model_must_be_openai_alias():
    with pytest.raises(ValueError, match="OpenAI"):
        HarnessCollector(model="opus-5.5", search_backend="openai", search_model="opus-5.5")
    with pytest.raises(ValueError, match="Unknown model"):
        HarnessCollector(model="opus-5.5", search_backend="openai", search_model="nope")


def test_search_model_id_resolves_to_alias():
    collector = HarnessCollector(model="opus-5.5", search_backend="openai",
                                 search_model="gpt-6-luna")
    assert (collector.search_model, collector.search_model_id) == ("gpt-6-luna", "gpt-6-luna")


@pytest.mark.anyio
async def test_tool_cost_sums_tavily_credits_and_tool_cost_usd():
    tools = [_tool("web_search", ToolOutput(content="hit", cost_usd=0.0123, hosted_search_calls=1)),
             _tool("web_fetch", ToolOutput(content="page", credits=1))]
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(_turns()), tools=tools,
                                 search_backend="openai")
    await collector.start()

    stats = (await collector._collect_once("q")).stats

    assert stats.tool_cost_usd == pytest.approx(0.008 + 0.0123)


@pytest.mark.anyio
async def test_openai_provenance_fields():
    tools = [_tool("web_search", ToolOutput(content="hit", cost_usd=0.02, hosted_search_calls=2,
                                            contamination=True)),
             _tool("web_fetch", ToolOutput(content="page", cost_usd=0.01, hosted_search_calls=3,
                                           fetch_mismatch=True))]
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(_turns()), tools=tools,
                                 search_backend="openai")
    await collector.start()

    h = (await collector._collect_once("q")).stats.harness

    assert h["version"] == HARNESS_VERSION == "1.6.0"
    assert h["search_backend"] == "openai"
    assert h["search_model"] == "gpt-6-luna"
    assert h["search_model_id"] == "gpt-6-luna"
    assert h["search_effort"] == "medium"
    assert h["search_instructions_hash"] == search_instructions_hash()
    assert h["openai_search_calls"] == 2
    assert h["openai_fetch_calls"] == 3
    assert h["fetch_backend"] == "direct"  # direct fetch, proxy only as fallback
    assert h["fetch_config"]["fallback"] == "openai_proxy"
    assert h["fetch_instructions_hash"] == fetch_instructions_hash()
    assert h["openai_fetch_mismatches"] == 1
    assert h["fetch_mismatch_call_ids"] == ["c2"]
    assert h["search_config"] == {**OPENAI_SEARCH_CONFIG, "search_depth": "deep"}
    assert h["search_depth"] == "deep"
    assert h["tavily_credits"] == 0
    assert h["contamination"] is True


@pytest.mark.anyio
async def test_openai_provenance_counts_backend_events():
    turns = [
        Turn(tool_calls=[PendingToolCall(call_id=f"c{i}", name=n, arguments={})
                         for i, n in enumerate(["web_search", "web_search", "web_fetch",
                                                "web_fetch", "web_search"])]),
        Turn(text="Answer"),
    ]
    outputs = {
        "web_search": iter([
            ToolOutput(content="Error: x", is_error=True, flags=["search_no_call"]),
            ToolOutput(content="No results.", contamination=True, flags=["unparsed", "withheld"]),
            ToolOutput(content="ok", flags=["unparsed"]),
        ]),
        "web_fetch": iter([
            ToolOutput(content="Error: y", is_error=True, flags=["fetch_not_opened"]),
            ToolOutput(content="Error: z", is_error=True, contamination=True, flags=["withheld"]),
        ]),
    }

    def tool(name):
        async def run(args):
            return next(outputs[name])
        return Tool(name=name, description=name, parameters={"type": "object"}, run=run)

    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(turns),
                                 tools=[tool("web_search"), tool("web_fetch")],
                                 search_backend="openai")
    await collector.start()

    h = (await collector._collect_once("q")).stats.harness

    assert h["openai_search_no_call"] == 1
    assert h["openai_fetch_not_opened"] == 1
    assert h["openai_withheld"] == 2
    assert h["openai_search_unparsed"] == 2


@pytest.mark.anyio
async def test_tavily_provenance_has_no_openai_fields():
    tools = [_tool("web_search", ToolOutput(content="hit", credits=1)),
             _tool("web_fetch", ToolOutput(content="page", credits=1))]
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(_turns()), tools=tools)
    await collector.start()

    stats = (await collector._collect_once("q")).stats

    assert stats.tool_cost_usd == pytest.approx(0.016)
    h = stats.harness
    assert h["search_backend"] == "tavily"
    assert h["search_config"] == SEARCH_CONFIG
    assert h["fetch_backend"] == "direct"
    assert h["fetch_config"]["fallback"] == "tavily_extract"
    for key in ("search_model", "search_model_id", "search_effort",
                "search_instructions_hash", "openai_search_calls", "openai_fetch_calls",
                "fetch_instructions_hash", "openai_fetch_mismatches",
                "fetch_mismatch_call_ids", "openai_search_no_call", "openai_fetch_not_opened",
                "openai_withheld", "openai_search_unparsed", "openai_hosted_actions"):
        assert key not in h


@pytest.mark.anyio
async def test_start_requires_openai_key_for_openai_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: None, search_backend="openai",
                                 registry_path=_registry(tmp_path))

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        await collector.start()


@pytest.mark.anyio
async def test_start_on_openai_backend_needs_no_tavily(monkeypatch, tmp_path):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    created = []
    monkeypatch.setattr(loop_module, "TavilyClient", lambda *a, **k: created.append(a))
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: None, search_backend="openai",
                                 registry_path=_registry(tmp_path))

    await collector.start()
    try:
        assert collector._tavily is None and created == []
        assert [t.name for t in collector._web_tools] == [
            "web_search", "web_fetch", "find_in_page"
        ]
    finally:
        await collector.stop()


@pytest.mark.anyio
async def test_tavily_backend_still_requires_tavily_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: None)

    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        await collector.start()


@pytest.mark.anyio
async def test_start_requires_search_model_pricing(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: None, search_backend="openai",
                                 registry_path=_registry(tmp_path, luna=False))

    with pytest.raises(ValueError, match="gpt-6-luna"):
        await collector.start()


def _forbidden_fetcher():
    """Direct fetcher whose every request gets HTTP 403 (forces the proxy fallback)."""
    from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import DirectFetcher

    return DirectFetcher(http_client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(403))))


@pytest.mark.anyio
async def test_end_to_end_openai_search_and_fetch_through_loop(monkeypatch, tmp_path):
    """Real OpenAISearchBackend on a mocked client serves both tools; no Tavily key at all."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if body["input"].startswith("http"):  # web_fetch: opens a different page (mismatch)
            output = [
                {"type": "web_search_call", "id": "ws_f", "status": "completed",
                 "action": {"type": "open_page", "url": "https://www.sec.gov/other"}},
                {"type": "message", "id": "m_f", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "annotations": [], "text": "page text"}]},
            ]
        else:
            output = [
                {"type": "web_search_call", "id": "ws", "status": "completed",
                 "action": {"type": "search", "query": "q", "sources": []}},
                {"type": "message", "id": "m", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "annotations": [],
                              "text": "[1] T\nhttps://www.sec.gov/x\n\"e\""}]},
            ]
        return httpx.Response(200, json={
            "id": "r", "object": "response", "created_at": 0, "model": "gpt-6-luna",
            "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
            "output": output,
        })

    client = openai.AsyncOpenAI(api_key="sk-test", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    turns = [
        Turn(tool_calls=[
            PendingToolCall(call_id="c1", name="web_search", arguments={"query": "q"}),
            PendingToolCall(call_id="c2", name="web_fetch",
                            arguments={"url": "https://www.sec.gov/x"}),
        ]),
        Turn(text="Answer"),
    ]
    adapter = FakeAdapter(turns)
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: adapter, search_backend="openai",
                                 search_client=client, registry_path=_registry(tmp_path),
                                 fetcher=_forbidden_fetcher())
    await collector.start()
    try:
        stats = (await collector._collect_once("q")).stats
    finally:
        await collector.stop()

    assert adapter.tools == ["web_search", "web_fetch", "find_in_page"]
    assert stats.harness["fetch_paths"] == {"c2": "proxy"}  # direct 403 -> proxy fallback
    assert [r.content for r in adapter.results] == [
        "[1] T\nhttps://www.sec.gov/x\n\"e\"",
        "Note: the requested page could not be opened directly; this text is from "
        "https://www.sec.gov/other.\n\npage text",
    ]
    assert {r["model"] for r in requests} == {"gpt-6-luna"}
    # the $0.010 hosted-call fee applies to every item: the search AND the fetch's open_page
    assert stats.tool_cost_usd == pytest.approx(2 * (0.1 + OPENAI_WEB_SEARCH_USD_PER_CALL))
    h = stats.harness
    assert (h["openai_search_calls"], h["openai_fetch_calls"]) == (1, 1)
    assert h["openai_fetch_mismatches"] == 1
    assert h["fetch_mismatch_call_ids"] == ["c2"]
    assert h["tavily_credits"] == 0
    assert h["openai_hosted_actions"] == {"search": 1, "open_page": 1, "find_in_page": 0}


# --- search depth ---


def test_search_depth_defaults_to_deep_and_basic_needs_openai():
    assert HarnessCollector(model="opus-5.5", search_backend="openai").search_depth == "deep"
    with pytest.raises(ValueError, match="search_depth"):
        HarnessCollector(model="opus-5.5", search_depth="basic")  # tavily
    with pytest.raises(ValueError, match="search_depth"):
        HarnessCollector(model="opus-5.5", search_backend="openai", search_depth="shallow")


@pytest.mark.anyio
@pytest.mark.parametrize("depth", ["deep", "basic"])
async def test_search_depth_is_recorded_in_provenance(depth):
    from finretrieval_v2.harness.collection.collectors.harness.tools.openai_search import search_config

    tools = [_tool("web_search", ToolOutput(content="hit", cost_usd=0.02, hosted_search_calls=1)),
             _tool("web_fetch", ToolOutput(content="page"))]
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(_turns()), tools=tools,
                                 search_backend="openai", search_depth=depth)
    await collector.start()

    h = (await collector._collect_once("q")).stats.harness

    assert h["search_depth"] == depth
    assert h["search_config"] == search_config(depth)
    assert h["search_config"]["search_depth"] == depth
    assert h["search_instructions_hash"] == search_instructions_hash(depth)
    assert h["search_effort"] == ("low" if depth == "basic" else "medium")
    assert h["fetch_instructions_hash"] == fetch_instructions_hash()  # fetch unchanged


@pytest.mark.anyio
async def test_basic_depth_reaches_the_search_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(_turns()),
                                 search_backend="openai", search_depth="basic",
                                 search_client=object(), registry_path=_registry(tmp_path))
    backend = collector._build_openai_search()
    assert backend.search_depth == "basic" and backend.profile.effort == "low"


@pytest.mark.anyio
async def test_tavily_provenance_has_no_search_depth():
    tools = [_tool("web_search", ToolOutput(content="hit", credits=1))]
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: FakeAdapter(_turns()), tools=tools)
    await collector.start()
    assert "search_depth" not in (await collector._collect_once("q")).stats.harness
