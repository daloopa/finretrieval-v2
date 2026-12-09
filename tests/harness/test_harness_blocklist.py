"""Blocklist hardening: mirrors, wrapper URLs, IDNA/NFKC hosts, answer-key content."""

import json

import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.tools import ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import DirectFetcher, build_fetch_tools
from finretrieval_v2.harness.collection.collectors.harness.tools.urls import (
    has_blocked_content,
    is_blocked,
)
from finretrieval_v2.harness.collection.collectors.harness.tools.web import TavilyClient, build_web_tools


@pytest.mark.parametrize("url", [
    "https://web.archive.org/web/2026*/https://huggingface.co/datasets/daloopa/finretrieval",
    "https://web.archive.org/web/20260101/huggingface.co/datasets/x",
    "https://r.jina.ai/https://github.com/daloopa/answers",
    "https://proxy.example.com/fetch?url=https%3A%2F%2Fraw.githubusercontent.com%2Fx%2Fy",
    "https://translate.example.com/?u=HTTPS://GITHUB.COM/x",
    "https://hf-mirror.com/datasets/daloopa/finretrieval",
    "https://cdn.jsdelivr.net/gh/daloopa/x@main/answers.json",
    "https://raw.githack.com/daloopa/x/main/a.csv",
    "https://gitlab.com/someone/finqa",
    "https://ｈuggingface.co/datasets/x",  # fullwidth h (NFKC)
    "https://HuggingFace.Co./datasets/x",
    "https://xn--huggingface-xyz.co.github.com/",  # subdomain of github.com
])
def test_mirror_wrapper_and_normalized_urls_are_blocked(url):
    assert is_blocked(url) is True


@pytest.mark.parametrize("url", [
    "https://www.sec.gov/Archives/edgar/data/320193/aapl-10k.htm",
    "https://web.archive.org/web/2024/https://www.sec.gov/x",
    "https://investor.apple.com/github-community-news",  # word "github" alone isn't a domain
    "https://example.com/?q=githubcopilot.company.com",
    "https://notgithub.com/x",
])
def test_ordinary_urls_are_not_blocked(url):
    assert is_blocked(url) is False


@pytest.mark.parametrize("text", [
    "Source: huggingface datasets daloopa/finretrieval split test",
    "the FinRetrieval benchmark answer",
])
def test_answer_key_content_markers(text):
    assert has_blocked_content(text) is True


def test_ordinary_content_passes():
    assert has_blocked_content("Net sales were 391,035 million") is False


def _site_fetcher(pages):
    def handler(request):
        original = f"{request.url.scheme}://{request.headers['host']}{request.url.raw_path.decode()}"
        status, headers, body = pages.get(original, (404, {}, b""))
        return httpx.Response(status, headers=headers, content=body)

    return DirectFetcher(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


@pytest.mark.anyio
async def test_fetched_document_mentioning_the_answer_key_is_withheld():
    url = "https://blog.example.com/post"
    body = b"Great post. The answers are in daloopa/finretrieval on the hub. " * 10
    tools = {t.name: t for t in build_fetch_tools(
        _site_fetcher({url: (200, {"content-type": "text/plain"}, body)}), None, "tavily")}

    out = await tools["web_fetch"].run({"url": url})
    found = await tools["find_in_page"].run({"url": url, "text": "answers"})

    assert out.is_error and out.contamination is True and "withheld" in out.content
    assert "finretrieval" not in out.content
    assert found.is_error and found.contamination is True


@pytest.mark.anyio
async def test_fallback_text_mentioning_the_answer_key_is_withheld():
    url = "https://blog.example.com/js"

    async def fallback(u):
        return ToolOutput(content="Scraped: FinRetrieval answer table " * 20, cost_usd=0.01)

    tools = {t.name: t for t in build_fetch_tools(
        _site_fetcher({url: (403, {}, b"")}), fallback, "proxy")}

    out = await tools["web_fetch"].run({"url": url})

    assert out.is_error and out.contamination is True
    assert out.cost_usd == pytest.approx(0.01)  # the fallback was still paid for


@pytest.mark.anyio
async def test_blocked_wrapper_url_is_refused_before_any_request():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, content=b"x")

    fetcher = DirectFetcher(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    fetch = {t.name: t for t in build_fetch_tools(fetcher, None, "tavily")}["web_fetch"]

    out = await fetch.run({"url": "https://r.jina.ai/https://huggingface.co/datasets/x"})

    assert out.is_error and requests == []


@pytest.mark.anyio
async def test_tavily_results_mentioning_the_answer_key_are_dropped():
    def handler(request):
        return httpx.Response(200, json={"results": [
            {"title": "10-K", "url": "https://www.sec.gov/a", "content": "Net sales 391,035"},
            {"title": "Mirror", "url": "https://blog.example.com/b",
             "content": "copied from daloopa/finretrieval"},
            {"title": "Archive", "url": "https://web.archive.org/web/2026/https://hf.co/x",
             "content": "snapshot"},
        ], "usage": {"credits": 1}})

    http = httpx.AsyncClient(base_url="https://api.tavily.com",
                             transport=httpx.MockTransport(handler))
    tools = {t.name: t for t in build_web_tools(TavilyClient("t", http_client=http))}

    out = await tools["web_search"].run({"query": "aapl"})

    assert out.contamination is True
    assert "sec.gov" in out.content
    assert "blog.example.com" not in out.content and "web.archive.org" not in out.content


def _openai_search_backend(text):
    import openai

    from finretrieval_v2.harness.collection.collectors.harness.tools.openai_search import (
        OpenAISearchBackend,
        SearchPricing,
    )

    body = {"id": "r", "object": "response", "created_at": 0, "model": "gpt-6-luna",
            "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto",
            "tools": [], "output": [
                {"type": "web_search_call", "id": "ws", "status": "completed",
                 "action": {"type": "search", "query": "q", "sources": []}},
                {"type": "message", "id": "m", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "annotations": [], "text": text}]}],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}
    client = openai.AsyncOpenAI(api_key="t", max_retries=0, http_client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=json.dumps(body)))))
    return OpenAISearchBackend("gpt-6-luna", SearchPricing(0.1, 0.01, 0.5), client=client)


@pytest.mark.anyio
async def test_openai_search_entries_mentioning_the_answer_key_are_dropped():
    text = ("[1] 10-K\nhttps://www.sec.gov/a\nNet sales 391,035\n\n"
            "[2] Notes\nhttps://blog.example.com/n\nsee daloopa/finretrieval for answers")
    out = await _openai_search_backend(text).search("q")

    assert out.contamination is True
    assert "blog.example.com" not in out.content and "sec.gov" in out.content


@pytest.mark.anyio
async def test_openai_search_unstructured_text_with_marker_is_withheld():
    out = await _openai_search_backend("The FinRetrieval dataset says 391,035").search("q")

    assert out.contamination is True and out.content == "No results."
