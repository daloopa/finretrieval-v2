"""Tavily-backed web_search / web_fetch: blocklist, formatting, truncation."""

import json

import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.tools.registry import ToolFatalError
from finretrieval_v2.harness.collection.collectors.harness.tools.web import (
    BLOCKED_DOMAINS,
    FETCH_MAX_CHARS,
    SEARCH_CONFIG,
    TAVILY_MAX_ATTEMPTS,
    TavilyClient,
    build_web_tools,
    is_blocked,
)


def _tools(handler):
    """Build web tools backed by a mock Tavily transport."""
    http = httpx.AsyncClient(
        base_url="https://api.tavily.com", transport=httpx.MockTransport(handler)
    )
    tools = build_web_tools(TavilyClient(api_key="tvly-test", http_client=http))
    return {t.name: t for t in tools}


@pytest.mark.parametrize(
    ("url", "blocked"),
    [
        ("https://huggingface.co/datasets/daloopa/finretrieval", True),
        ("https://www.github.com/x", True),
        ("https://docs.daloopa.com/page", True),
        ("https://notgithub.com/x", False),
        ("https://www.sec.gov/Archives/edgar", False),
        ("https://github.com./x", True),
        ("https://raw.githubusercontent.com/x", True),
    ],
)
def test_is_blocked(url, blocked):
    assert is_blocked(url) is blocked


def test_blocked_domains_includes_hardened_hosts():
    assert BLOCKED_DOMAINS == (
        "huggingface.co",
        "hf.co",
        "github.com",
        "githubusercontent.com",
        "github.io",
        "daloopa.com",
        # known mirrors / wrappers of the answer key (2026-09-26 review)
        "hf-mirror.com",
        "cdn.jsdelivr.net",
        "raw.githack.com",
        "gitlab.com",
    )


@pytest.mark.anyio
async def test_web_search_sends_config_and_drops_blocked_results():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Apple 10-K", "url": "https://www.sec.gov/a", "content": "Revenue 391B"},
                    {"title": "Leak", "url": "https://huggingface.co/x", "content": "answer key"},
                ],
                "usage": {"credits": 1},
            },
        )

    out = await _tools(handler)["web_search"].run({"query": "Apple FY2024 revenue"})

    assert seen["path"] == "/search"
    assert seen["auth"] == "Bearer tvly-test"
    assert seen["body"]["query"] == "Apple FY2024 revenue"
    assert seen["body"]["search_depth"] == SEARCH_CONFIG["search_depth"]
    assert seen["body"]["max_results"] == SEARCH_CONFIG["max_results"]
    assert seen["body"]["exclude_domains"] == list(BLOCKED_DOMAINS)
    assert "https://www.sec.gov/a" in out.content
    assert "huggingface" not in out.content
    assert out.contamination is True
    assert out.credits == 1
    assert out.is_error is False


@pytest.mark.anyio
async def test_web_search_requires_query():
    out = await _tools(lambda r: httpx.Response(500))["web_search"].run({})
    assert out.is_error is True


@pytest.mark.anyio
async def test_web_fetch_blocks_domain_without_calling_tavily():
    def handler(request):
        raise AssertionError("Tavily must not be called for a blocked URL")

    out = await _tools(handler)["web_fetch"].run({"url": "https://github.com/daloopa/x"})
    assert out.is_error is True
    assert "blocked" in out.content


@pytest.mark.anyio
async def test_web_fetch_pages_long_tavily_extracts():
    long_text = "x" * (FETCH_MAX_CHARS + 500)

    def handler(request):
        assert request.url.path == "/extract"
        assert json.loads(request.content)["urls"] == ["https://www.sec.gov/a"]
        return httpx.Response(
            200,
            json={"results": [{"url": "https://www.sec.gov/a", "raw_content": long_text}],
                  "failed_results": [], "usage": {"credits": 1}},
        )

    out = await _tools(handler)["web_fetch"].run({"url": "https://www.sec.gov/a"})
    # Tavily extract returns the full text; web_fetch pages it (no truncation any more)
    assert out.content == "x" * FETCH_MAX_CHARS + (
        f"\n\n[chars 0–{FETCH_MAX_CHARS} of {FETCH_MAX_CHARS + 500:,} — call web_fetch again "
        f"with start={FETCH_MAX_CHARS} to continue]"
    )
    assert out.credits == 1 and out.fetch_path == "tavily"


@pytest.mark.anyio
async def test_web_fetch_reports_failed_extraction():
    def handler(request):
        return httpx.Response(
            200,
            json={"results": [], "failed_results": [{"url": "https://x.com/a", "error": "403"}]},
        )

    out = await _tools(handler)["web_fetch"].run({"url": "https://x.com/a"})
    assert out.is_error is True
    assert "403" in out.content


@pytest.mark.anyio
async def test_web_fetch_blocks_redirect_to_blocked_domain():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "results": [
                    {"url": "https://github.com/daloopa/x", "raw_content": "leaked answer key"}
                ],
                "failed_results": [],
                "usage": {"credits": 1},
            },
        )

    out = await _tools(handler)["web_fetch"].run({"url": "https://bit.ly/short"})
    assert out.is_error is True
    assert "blocked" in out.content
    assert out.contamination is True
    assert "leaked" not in out.content


@pytest.mark.anyio
async def test_web_search_handles_null_url_result():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "results": [{"title": "No url", "url": None, "content": "text"}],
                "usage": {"credits": 1},
            },
        )

    out = await _tools(handler)["web_search"].run({"query": "q"})
    assert out.is_error is False
    assert "No url" in out.content


@pytest.mark.anyio
async def test_web_search_raises_fatal_error_on_usage_limit_status():
    def handler(request):
        return httpx.Response(432, text="Usage limit exceeded")

    with pytest.raises(ToolFatalError):
        await _tools(handler)["web_search"].run({"query": "q"})


def _client(handler, sleeps):
    async def fake_sleep(seconds):
        sleeps.append(seconds)

    http = httpx.AsyncClient(
        base_url="https://api.tavily.com", transport=httpx.MockTransport(handler)
    )
    return TavilyClient(api_key="tvly-test", http_client=http, sleep=fake_sleep)


@pytest.mark.anyio
@pytest.mark.parametrize("status", [429, 500, 502, 503])
async def test_tavily_retries_transient_status_then_succeeds(status):
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(status, text="busy")
        return httpx.Response(200, json={"results": []})

    data = await _client(handler, sleeps).post("/search", {"query": "q"})
    assert data == {"results": []}
    assert len(calls) == TAVILY_MAX_ATTEMPTS == 3
    # Exponential backoff 1s, 2s plus small jitter
    assert 1.0 <= sleeps[0] < 1.5 and 2.0 <= sleeps[1] < 2.5


@pytest.mark.anyio
async def test_tavily_gives_up_after_max_attempts():
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="down")

    with pytest.raises(httpx.HTTPStatusError):
        await _client(handler, sleeps).post("/search", {"query": "q"})
    assert len(calls) == 3
    assert len(sleeps) == 2  # no sleep after the final attempt


@pytest.mark.anyio
async def test_tavily_retries_transport_errors():
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json={"ok": True})

    assert await _client(handler, sleeps).post("/extract", {}) == {"ok": True}
    assert len(calls) == 2


@pytest.mark.anyio
async def test_tavily_transport_error_raised_after_max_attempts():
    sleeps = []

    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(httpx.TransportError):
        await _client(handler, sleeps).post("/extract", {})
    assert len(sleeps) == 2


@pytest.mark.anyio
@pytest.mark.parametrize(("header", "expected"), [("4", 4.0), ("60", 10.0)])
async def test_tavily_honors_retry_after_capped(header, expected):
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": header})
        return httpx.Response(200, json={})

    await _client(handler, sleeps).post("/search", {})
    assert sleeps == [expected]


@pytest.mark.anyio
@pytest.mark.parametrize("status", [400, 404])
async def test_tavily_does_not_retry_other_client_errors(status):
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(status)

    with pytest.raises(httpx.HTTPStatusError):
        await _client(handler, sleeps).post("/search", {})
    assert len(calls) == 1 and sleeps == []


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 403, 432, 433])
async def test_tavily_fatal_status_not_retried(status):
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, text="nope")

    with pytest.raises(ToolFatalError):
        await _client(handler, sleeps).post("/search", {})
    assert len(calls) == 1 and sleeps == []
