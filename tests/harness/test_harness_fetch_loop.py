"""Direct fetch wired into HarnessCollector: per-question cache, provenance, identical tools."""

import asyncio
import json

import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.loop import HarnessCollector
from finretrieval_v2.harness.collection.collectors.harness.tools import ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import DirectFetcher, fetch_config
from finretrieval_v2.harness.collection.collectors.harness.types import PendingToolCall, Turn

URL = "https://data.example.com/filing.txt"
TEXT = ("Net sales 391,035. " * 3000).encode()  # ~57k chars: 3 pages


class Site:
    def __init__(self, pages):
        self.pages = pages
        self.requests: list[str] = []

    def handler(self, request):
        # Requests are pinned to the vetted IP: rebuild the URL the tool asked for from Host
        original = f"{request.url.scheme}://{request.headers['host']}{request.url.raw_path.decode()}"
        self.requests.append(original)
        status, headers, body = self.pages.get(original, (404, {}, b""))
        return httpx.Response(status, headers=headers, content=body)

    def fetcher(self):
        return DirectFetcher(http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(self.handler)))


class ScriptedAdapter:
    """Turn 1: web_fetch page 0 + find; turn 2: web_fetch page 2; then answer."""

    def __init__(self, url=URL, delay=0.0):
        self.url = url
        self.delay = delay
        self.results = []

    async def start(self, system, question, tools):
        self.tools = [t.name for t in tools]
        return Turn(tool_calls=[
            PendingToolCall(call_id="f1", name="web_fetch", arguments={"url": self.url}),
            PendingToolCall(call_id="s1", name="find_in_page",
                            arguments={"url": self.url, "text": "net sales"}),
        ])

    async def send(self, results, final_instruction=None):
        self.results.append(results)
        await asyncio.sleep(self.delay)
        if len(self.results) == 1:
            return Turn(tool_calls=[PendingToolCall(
                call_id="f2", name="web_fetch", arguments={"url": self.url, "start": 40_000})])
        return Turn(text="Answer")

    async def aclose(self):
        pass


def _registry(tmp_path):
    path = tmp_path / "registry.yaml"
    path.write_text(json.dumps({"models": {"gpt-6-luna": {
        "provider": "openai", "family": "gpt", "launch_date": "2026-09-22",
        "display_name": "GPT-6 Luna", "input_price_per_mtok": 0.1,
        "output_price_per_mtok": 0.5, "cache_read_price_per_mtok": 0.01}}}))
    return path


def _tavily_collector(site, adapter_factory, monkeypatch, model="opus-5.5"):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    return HarnessCollector(model=model, disable_mcp=True, verbose=False,
                            adapter_factory=adapter_factory, fetcher=site.fetcher())


@pytest.mark.anyio
async def test_question_fetches_once_and_records_fetch_provenance(monkeypatch):
    site = Site({URL: (200, {"content-type": "text/plain"}, TEXT)})
    adapter = ScriptedAdapter()
    collector = _tavily_collector(site, lambda: adapter, monkeypatch)
    await collector.start()
    try:
        stats = (await collector._collect_once("q")).stats
    finally:
        await collector.stop()

    assert adapter.tools == ["web_search", "web_fetch", "find_in_page"]
    assert site.requests == [URL]  # one GET serves 2 pages + a find
    first, find = adapter.results[0]
    assert "call web_fetch again with start=20000" in first.content
    assert "matches for \"net sales\"" in find.content
    h = stats.harness
    assert h["fetch_config"] == fetch_config("tavily_extract")
    assert (h["fetch_direct"], h["fetch_fallback"], h["fetch_failed"]) == (1, 0, 0)
    assert h["fetch_cache_hits"] == 2
    assert h["fetch_paths"] == {"f1": "direct", "s1": "direct", "f2": "direct"}
    assert h["fetch_backend"] == "direct"
    assert stats.tool_cost_usd == 0


@pytest.mark.anyio
async def test_cache_is_isolated_across_concurrent_questions(monkeypatch):
    site = Site({URL: (200, {"content-type": "text/plain"}, TEXT)})
    collector = _tavily_collector(site, lambda: ScriptedAdapter(delay=0.02), monkeypatch)
    await collector.start()
    try:
        results = await asyncio.gather(*(collector._collect_once(f"q{i}") for i in range(3)))
    finally:
        await collector.stop()

    assert len(site.requests) == 3  # one fetch per question, none shared between them
    for r in results:
        assert r.stats.harness["fetch_direct"] == 1
        assert r.stats.harness["fetch_cache_hits"] == 2


@pytest.mark.anyio
async def test_sequential_questions_do_not_share_cache(monkeypatch):
    site = Site({URL: (200, {"content-type": "text/plain"}, TEXT)})
    collector = _tavily_collector(site, lambda: ScriptedAdapter(), monkeypatch)
    await collector.start()
    try:
        await collector._collect_once("q1")
        await collector._collect_once("q2")
    finally:
        await collector.stop()

    assert len(site.requests) == 2


@pytest.mark.anyio
async def test_openai_backend_falls_back_to_proxy_without_tavily(monkeypatch, tmp_path):
    """403 direct -> gpt-6-luna proxy (full text, paged); recorded as fetch_path=proxy."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    site = Site({URL: (403, {}, b"forbidden")})
    proxy_bodies = []

    def openai_handler(request):
        body = json.loads(request.content)
        proxy_bodies.append(body)
        return httpx.Response(200, json={
            "id": "r", "object": "response", "created_at": 0, "model": "gpt-6-luna",
            "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto",
            "tools": [], "output": [
                {"type": "web_search_call", "id": "ws", "status": "completed",
                 "action": {"type": "open_page", "url": URL}},
                {"type": "message", "id": "m", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "annotations": [],
                              "text": "Net sales 391,035. " * 2000}]}],
            "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}})

    import openai

    client = openai.AsyncOpenAI(api_key="sk-test", max_retries=0, http_client=httpx.AsyncClient(
        transport=httpx.MockTransport(openai_handler)))
    adapter = ScriptedAdapter()
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: adapter, search_backend="openai",
                                 search_client=client, registry_path=_registry(tmp_path),
                                 fetcher=site.fetcher())
    await collector.start()
    try:
        stats = (await collector._collect_once("q")).stats
    finally:
        await collector.stop()

    assert collector._tavily is None
    assert len(proxy_bodies) == 1 and site.requests == [URL]  # one fallback serves all calls
    assert "call web_fetch again with start=20000" in adapter.results[0][0].content
    h = stats.harness
    assert (h["fetch_direct"], h["fetch_fallback"]) == (0, 1)
    assert h["fetch_paths"] == {"f1": "proxy", "s1": "proxy", "f2": "proxy"}
    assert h["fetch_config"]["fallback"] == "openai_proxy"
    # tokens + the hosted-call fee for the one open_page item (every item is billed)
    assert stats.tool_cost_usd == pytest.approx((1000 * 0.1 + 100 * 0.5) / 1e6 + 0.010)


@pytest.mark.anyio
async def test_blocked_redirect_counts_as_failed_and_contaminated(monkeypatch):
    site = Site({URL: (302, {"location": "https://github.com/leak"}, b"")})
    adapter = ScriptedAdapter()
    collector = _tavily_collector(site, lambda: adapter, monkeypatch)
    await collector.start()
    try:
        stats = (await collector._collect_once("q")).stats
    finally:
        await collector.stop()

    h = stats.harness
    assert h["contamination"] is True
    assert h["fetch_failed"] == 1 and h["fetch_direct"] == 0
    assert site.requests == [URL]


def _openai_client():
    import openai

    return openai.AsyncOpenAI(api_key="sk-test", max_retries=0, http_client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(500))))


@pytest.mark.anyio
async def test_tool_schemas_identical_for_all_models_and_backends(monkeypatch, tmp_path):
    """Fairness: every model, on either backend, gets the same three web tool schemas."""
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    specs = []
    for model in ("opus-5.5", "gpt-6-sol", "gemini-3.8-flash-or", "deepseek-v4-flash-0731"):
        for backend in ("tavily", "openai"):
            collector = HarnessCollector(
                model=model, disable_mcp=True, verbose=False, adapter_factory=lambda: None,
                search_backend=backend, search_client=_openai_client(),
                registry_path=_registry(tmp_path), fetcher=Site({}).fetcher())
            await collector.start()
            specs.append([t.spec.model_dump() for t in collector._web_tools])
            await collector.stop()

    assert all(s == specs[0] for s in specs)
    assert [s["name"] for s in specs[0]] == ["web_search", "web_fetch", "find_in_page"]


@pytest.mark.anyio
async def test_start_builds_and_stop_closes_its_own_fetcher(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    collector = HarnessCollector(model="opus-5.5", disable_mcp=True, verbose=False,
                                 adapter_factory=lambda: None)
    await collector.start()
    assert isinstance(collector._fetcher, DirectFetcher)

    await collector.stop()

    assert collector._fetcher is None


@pytest.mark.anyio
async def test_tool_output_defaults_do_not_count_as_fetches(monkeypatch):
    """Injected non-fetch tools leave all fetch counters at zero."""
    async def run(args):
        return ToolOutput(content="hit")

    from finretrieval_v2.harness.collection.collectors.harness.tools import Tool

    class OneSearch:
        async def start(self, system, question, tools):
            return Turn(tool_calls=[PendingToolCall(call_id="c", name="web_search", arguments={})])

        async def send(self, results, final_instruction=None):
            return Turn(text="done")

        async def aclose(self):
            pass

    collector = HarnessCollector(
        model="opus-5.5", disable_mcp=True, verbose=False, adapter_factory=OneSearch,
        tools=[Tool(name="web_search", description="s", parameters={"type": "object"}, run=run)])
    await collector.start()

    h = (await collector._collect_once("q")).stats.harness

    assert (h["fetch_direct"], h["fetch_fallback"], h["fetch_failed"], h["fetch_cache_hits"]) == (
        0, 0, 0, 0)
    assert h["fetch_paths"] == {}
