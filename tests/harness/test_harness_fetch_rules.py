"""Fallback rules, cost preservation, cache rules and paging-argument parsing."""

import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.tools import ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import (
    DirectFetcher,
    build_fetch_tools,
    document_cache,
)

URL = "https://www.example.com/report"
TEXT = b"annual report text " * 2000  # 38,000 chars


class Site:
    def __init__(self, pages):
        self.pages = pages  # url -> list of responses (consumed in order; last repeats)
        self.urls: list[str] = []

    def handler(self, request):
        original = f"{request.url.scheme}://{request.headers['host']}{request.url.raw_path.decode()}"
        self.urls.append(original)
        queue = self.pages.get(original, [(404, {}, b"")])
        status, headers, body = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(status, headers=headers, content=body)

    def fetcher(self, **kw):
        return DirectFetcher(http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(self.handler)), **kw)


class Fallback:
    def __init__(self, out: ToolOutput | None = None):
        self.calls: list[str] = []
        self.out = out or ToolOutput(content="fallback page text " * 50, cost_usd=0.03,
                                     credits=1.0)

    async def __call__(self, url):
        self.calls.append(url)
        return self.out


def _tools(site, fallback=None, **kw):
    return {t.name: t for t in build_fetch_tools(site.fetcher(**kw), fallback, "proxy")}


OK = (200, {"content-type": "text/plain"}, TEXT)


# --- item 5: fallback only on 403/429/5xx, transport and JS-only ---


@pytest.mark.parametrize("status", [404, 410, 400, 401])
@pytest.mark.anyio
async def test_client_errors_other_than_403_429_do_not_fall_back(status):
    site = Site({URL: [(status, {}, b"")]})
    fallback = Fallback()

    out = await _tools(site, fallback)["web_fetch"].run({"url": URL})

    assert out.is_error and f"HTTP {status}" in out.content
    assert fallback.calls == []


@pytest.mark.parametrize("status", [403, 429, 500, 502, 503])
@pytest.mark.anyio
async def test_bot_blocks_and_server_errors_fall_back(status):
    site = Site({URL: [(status, {}, b"")]})
    fallback = Fallback()

    out = await _tools(site, fallback)["web_fetch"].run({"url": URL})

    assert fallback.calls == [URL] and not out.is_error


@pytest.mark.anyio
async def test_empty_non_html_text_does_not_fall_back():
    site = Site({URL: [(200, {"content-type": "text/plain"}, b"   ")]})
    fallback = Fallback()

    out = await _tools(site, fallback)["web_fetch"].run({"url": URL})

    assert out.is_error and fallback.calls == []


@pytest.mark.anyio
async def test_proxy_mismatch_is_prefixed_with_a_note():
    site = Site({URL: [(403, {}, b"")]})
    other = "https://www.example.com/other-page"
    fallback = Fallback(ToolOutput(content="text of another page " * 20, cost_usd=0.02,
                                   fetch_mismatch=True, source_url=other))

    out = await _tools(site, fallback)["web_fetch"].run({"url": URL})

    assert out.content.startswith(
        f"Note: the requested page could not be opened directly; this text is from {other}."
    )
    assert out.fetch_mismatch is True


# --- item 6: first read past the end keeps cost and counts ---


@pytest.mark.anyio
async def test_first_read_past_the_end_keeps_fallback_cost_and_path():
    site = Site({URL: [(403, {}, b"")]})
    fallback = Fallback()

    with document_cache({}):
        out = await _tools(site, fallback)["web_fetch"].run({"url": URL, "start": 999_999})

    assert out.is_error and "past the end" in out.content
    assert out.cost_usd == pytest.approx(0.03) and out.credits == 1.0
    assert out.fetch_path == "proxy" and out.fetch_cached is False


# --- item 7: cache only successes and deterministic failures; scheme-aware ---


@pytest.mark.parametrize("transient", [
    (429, {}, b""), (403, {}, b""), (503, {}, b""),
])
@pytest.mark.anyio
async def test_transient_failures_are_not_cached(transient):
    site = Site({URL: [transient, OK]})
    t = _tools(site, None)  # no fallback: the transient failure is returned as an error

    with document_cache({}):
        first = await t["web_fetch"].run({"url": URL})
        second = await t["web_fetch"].run({"url": URL})

    assert first.is_error and not second.is_error
    assert len(site.urls) == 2


@pytest.mark.anyio
async def test_transport_error_is_not_cached():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("reset")
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=TEXT)

    fetcher = DirectFetcher(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    fetch = {t.name: t for t in build_fetch_tools(fetcher, None, "proxy")}["web_fetch"]

    with document_cache({}):
        assert (await fetch.run({"url": URL})).is_error
        assert not (await fetch.run({"url": URL})).is_error

    assert calls["n"] == 2


@pytest.mark.anyio
async def test_failed_fallback_is_not_cached():
    site = Site({URL: [(403, {}, b"")]})
    fallback = Fallback(ToolOutput(content="Error: could not open", is_error=True, cost_usd=0.01))
    t = _tools(site, fallback)

    with document_cache({}):
        await t["web_fetch"].run({"url": URL})
        await t["web_fetch"].run({"url": URL})

    assert len(fallback.calls) == 2


@pytest.mark.parametrize("pages,url", [
    ({URL: [(302, {"location": "https://github.com/x"}, b"")]}, URL),  # blocked hop
    ({URL: [(200, {"content-type": "image/png"}, b"\x89PNG\x00\x01")]}, URL),  # unsupported
    ({URL: [(404, {}, b"")]}, URL),  # not found
    ({}, "http://10.0.0.1/"),  # SSRF-rejected
])
@pytest.mark.anyio
async def test_deterministic_failures_are_cached(pages, url):
    site = Site(pages)
    t = _tools(site, None)

    with document_cache({}):
        first = await t["web_fetch"].run({"url": url})
        second = await t["web_fetch"].run({"url": url})

    assert first.is_error and second.is_error and second.fetch_cached
    assert len(site.urls) <= 1


@pytest.mark.anyio
async def test_too_large_is_cached():
    site = Site({URL: [(200, {"content-type": "text/plain", "content-length": "5000"},
                        b"x" * 5000)]})
    t = _tools(site, None, max_bytes=100)

    with document_cache({}):
        await t["web_fetch"].run({"url": URL})
        second = await t["web_fetch"].run({"url": URL})

    assert second.fetch_cached and len(site.urls) == 1


@pytest.mark.anyio
async def test_cache_key_is_scheme_aware():
    http_url = URL.replace("https://", "http://")
    site = Site({URL: [OK], http_url: [OK]})
    t = _tools(site, None)

    with document_cache({}):
        await t["web_fetch"].run({"url": URL})
        second = await t["web_fetch"].run({"url": http_url})
        third = await t["find_in_page"].run({"url": URL + "/", "text": "annual"})

    assert not second.fetch_cached and third.fetch_cached
    assert site.urls == [URL, http_url]


# --- item 10: start argument forms ---


@pytest.mark.parametrize("start", [20000, 20000.0, "20000", " 20000 "])
@pytest.mark.anyio
async def test_start_accepts_ints_integral_floats_and_digit_strings(start):
    site = Site({URL: [OK]})

    out = await _tools(site)["web_fetch"].run({"url": URL, "start": start})

    assert out.content.startswith("t text annual report")  # offset 20000 is mid-repeat
    # the text body is stripped: 37,999 chars
    assert "[chars 20000–37999 of 37,999 (end of document)]" in out.content


@pytest.mark.parametrize("start", [20000.5, "20k", "-5", -1, True, [1], "1e4", ""])
@pytest.mark.anyio
async def test_other_start_values_are_errors(start):
    site = Site({URL: [OK]})

    out = await _tools(site)["web_fetch"].run({"url": URL, "start": start})

    assert out.is_error and "'start'" in out.content
    assert site.urls == []
