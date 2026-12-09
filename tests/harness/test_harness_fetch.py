"""Direct web_fetch / find_in_page: conversion, paging, find, cache, redirects, fallback."""

import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.tools import ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import (
    DEFAULT_USER_AGENT,
    FETCH_MAX_REDIRECTS,
    FETCH_PAGE_CHARS,
    FIND_CONTEXT_CHARS,
    FIND_MAX_MATCHES,
    USER_AGENT_ENV,
    DirectFetcher,
    build_fetch_tools,
    document_cache,
    fetch_user_agent,
    html_to_markdown,
    pdf_to_text,
)

URL = "https://www.sec.gov/Archives/edgar/data/320193/aapl-10k.htm"

TABLE_HTML = b"""<html><head><title>10-K</title><style>.x{}</style>
<script>window.app = 1</script></head><body>
<div style="display:none"><ix:header>hidden xbrl metadata</ix:header></div>
<h2>CONSOLIDATED STATEMENTS OF OPERATIONS</h2><p>(In millions, except per-share amounts)</p>
<table>
<tr><td></td><td colspan="2">Year ended September 27, 2025</td></tr>
<tr><td>Net sales</td><td>$</td><td>391,035</td></tr>
<tr><td>Cost of sales</td><td></td><td>(210,352)</td></tr>
</table>
<p>See the <a href="/Archives/exhibit21.htm">list of subsidiaries</a>.</p>
""" + b"<p>Filler paragraph about the business and its risk factors.</p>" * 10 + b"</body></html>"


def tiny_pdf(text: str) -> bytes:
    """A minimal one-page PDF with `text` in Helvetica (valid xref offsets)."""
    stream = f"BT /F1 12 Tf 72 712 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            .encode())
    return bytes(out)


def original_url(request: httpx.Request) -> str:
    return f"{request.url.scheme}://{request.headers['host']}{request.url.raw_path.decode()}"


class Site:
    """MockTransport-backed web: url -> (status, headers, body); records every request."""

    def __init__(self, pages: dict):
        self.pages = pages
        self.requests: list[httpx.Request] = []
        self.urls: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        # Requests are pinned to the vetted IP: rebuild the URL the tool asked for from Host
        original = original_url(request)
        self.requests.append(request)
        self.urls.append(original)
        status, headers, body = self.pages.get(original, (404, {}, b"not found"))
        return httpx.Response(status, headers=headers, content=body)

    def fetcher(self, **kw) -> DirectFetcher:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return DirectFetcher(http_client=client, **kw)


def html_page(body: bytes = TABLE_HTML):
    return (200, {"content-type": "text/html; charset=utf-8"}, body)


class Fallback:
    """Records calls; returns full text (or an error) like the proxy / Tavily fallbacks."""

    def __init__(self, text="FALLBACK TEXT " * 30, error=None, cost=0.02, credits=0.0):
        self.calls: list[str] = []
        self.text, self.error, self.cost, self.credits = text, error, cost, credits

    async def __call__(self, url: str) -> ToolOutput:
        self.calls.append(url)
        if self.error:
            return ToolOutput(content=f"Error: {self.error}", is_error=True, cost_usd=self.cost)
        return ToolOutput(content=self.text, cost_usd=self.cost, credits=self.credits)


def tools(site: Site, fallback=None, path="proxy", **kw):
    built = build_fetch_tools(site.fetcher(**kw), fallback, fallback_path=path)
    return {t.name: t for t in built}


# --- converters ---


def test_html_to_markdown_keeps_financial_table_and_drops_noise():
    text = html_to_markdown(TABLE_HTML, URL)

    assert "## CONSOLIDATED STATEMENTS OF OPERATIONS" in text
    assert "| Net sales | $ | 391,035 |" in text
    assert "| Cost of sales |  | (210,352) |" in text
    assert "window.app" not in text and ".x{}" not in text
    assert "hidden xbrl metadata" not in text
    # relative links become absolute, so the model can fetch them
    assert "[list of subsidiaries](https://www.sec.gov/Archives/exhibit21.htm)" in text


def test_pdf_to_text_extracts_text():
    assert "Net sales 391,035" in pdf_to_text(tiny_pdf("Net sales 391,035"))


# --- direct fetch through the tool ---


@pytest.mark.anyio
async def test_html_page_is_fetched_directly_and_converted():
    site = Site({URL: html_page()})

    out = await tools(site)["web_fetch"].run({"url": URL})

    assert not out.is_error
    assert "| Net sales | $ | 391,035 |" in out.content
    assert out.fetch_path == "direct" and out.cost_usd == 0 and not out.fetch_cached


@pytest.mark.anyio
async def test_pdf_is_extracted():
    url = "https://investor.example.com/q4.pdf"
    body = tiny_pdf("Total revenue was 94,930 million for the quarter " + "and more text " * 20)
    site = Site({url: (200, {"content-type": "application/pdf"}, body)})

    out = await tools(site)["web_fetch"].run({"url": url})

    assert "Total revenue was 94,930 million" in out.content
    assert out.fetch_path == "direct"


@pytest.mark.parametrize(("ctype", "body", "expected"), [
    ("text/plain", b"plain filing text " * 20, "plain filing text"),
    ("application/json", b'{"revenue": 391035, "units": "USD millions"}', '"revenue": 391035'),
])
@pytest.mark.anyio
async def test_text_and_json_are_returned_directly(ctype, body, expected):
    url = "https://data.example.com/x"
    site = Site({url: (200, {"content-type": ctype}, body)})

    out = await tools(site)["web_fetch"].run({"url": url})

    assert expected in out.content and out.fetch_path == "direct"


@pytest.mark.anyio
async def test_user_agent_header_is_sent(monkeypatch):
    monkeypatch.delenv(USER_AGENT_ENV, raising=False)
    site = Site({URL: html_page()})

    await tools(site)["web_fetch"].run({"url": URL})

    assert site.requests[0].headers["user-agent"] == DEFAULT_USER_AGENT
    assert USER_AGENT_ENV in DEFAULT_USER_AGENT and "@" not in DEFAULT_USER_AGENT   # users add their own contact


def test_user_agent_env_override(monkeypatch):
    monkeypatch.setenv(USER_AGENT_ENV, "acme-bot/1.0 (ops@example.com)")
    assert fetch_user_agent() == "acme-bot/1.0 (ops@example.com)"


# --- paging ---


def _long_text_site(n: int) -> tuple[Site, str]:
    url = "https://data.example.com/long.txt"
    text = "".join(f"{i % 10}" for i in range(n))
    return Site({url: (200, {"content-type": "text/plain"}, text.encode())}), url


@pytest.mark.anyio
async def test_paging_footer_and_offsets():
    site, url = _long_text_site(45_000)
    fetch = tools(site)["web_fetch"]

    with document_cache({}):
        first = await fetch.run({"url": url})
        middle = await fetch.run({"url": url, "start": 20_000})
        last = await fetch.run({"url": url, "start": 40_000})

    assert FETCH_PAGE_CHARS == 20_000
    assert first.content == "0123456789" * 2_000 + (
        "\n\n[chars 0–20000 of 45,000 — call web_fetch again with start=20000 to continue]"
    )
    assert middle.content.endswith(
        "[chars 20000–40000 of 45,000 — call web_fetch again with start=40000 to continue]"
    )
    assert last.content == "0123456789" * 500 + "\n\n[chars 40000–45000 of 45,000 (end of document)]"


@pytest.mark.anyio
async def test_short_document_has_no_footer():
    site, url = _long_text_site(500)

    out = await tools(site)["web_fetch"].run({"url": url})

    assert out.content == "0123456789" * 50


@pytest.mark.parametrize("start", [45_000, 99_999])
@pytest.mark.anyio
async def test_start_past_the_end_is_an_error(start):
    site, url = _long_text_site(45_000)

    out = await tools(site)["web_fetch"].run({"url": url, "start": start})

    assert out.is_error and "past the end" in out.content and "45,000" in out.content


@pytest.mark.parametrize("start", [-1, "abc", 1.5])
@pytest.mark.anyio
async def test_invalid_start_is_an_error(start):
    site, url = _long_text_site(100)

    out = await tools(site)["web_fetch"].run({"url": url, "start": start})

    assert out.is_error and "start" in out.content


# --- find ---


@pytest.mark.anyio
async def test_find_returns_offsets_and_context():
    url = "https://data.example.com/filing.txt"
    text = "x" * 30_000 + "Total Net Sales were 391,035" + "y" * 1_000 + "total net sales rose" + "z" * 50
    site = Site({url: (200, {"content-type": "text/plain"}, text.encode())})

    out = await tools(site)["find_in_page"].run({"url": url, "text": "TOTAL NET SALES"})

    first = text.lower().find("total net sales")
    second = text.lower().find("total net sales", first + 1)
    assert not out.is_error
    assert f"offset {first}" in out.content and f"offset {second}" in out.content
    assert "2 matches" in out.content
    assert "Total Net Sales were 391,035" in out.content
    assert "x" * FIND_CONTEXT_CHARS in out.content and "x" * (FIND_CONTEXT_CHARS + 1) not in out.content
    assert "web_fetch" in out.content and "start=" in out.content


@pytest.mark.anyio
async def test_find_caps_matches_and_reports_total():
    url = "https://data.example.com/many.txt"
    text = ("revenue " + "." * 100) * 25
    site = Site({url: (200, {"content-type": "text/plain"}, text.encode())})

    out = await tools(site)["find_in_page"].run({"url": url, "text": "revenue"})

    assert FIND_MAX_MATCHES == 10
    assert out.content.count("offset ") == 10
    assert "25 matches" in out.content and "first 10" in out.content


@pytest.mark.anyio
async def test_find_no_match_and_empty_query():
    url = "https://data.example.com/f.txt"
    site = Site({url: (200, {"content-type": "text/plain"}, b"nothing relevant here " * 20)})
    find = tools(site)["find_in_page"]

    none = await find.run({"url": url, "text": "EBITDA"})
    empty = await find.run({"url": url, "text": "  "})

    assert not none.is_error and none.content.startswith('No matches for "EBITDA"')
    assert empty.is_error


# --- cache ---


@pytest.mark.anyio
async def test_cache_prevents_refetch_within_a_question():
    site, url = _long_text_site(45_000)
    t = tools(site)

    with document_cache({}):
        a = await t["web_fetch"].run({"url": url})
        b = await t["web_fetch"].run({"url": url, "start": 20_000})
        c = await t["find_in_page"].run({"url": url + "/", "text": "789"})

    assert len(site.requests) == 1
    assert not a.fetch_cached and b.fetch_cached and c.fetch_cached
    assert b.fetch_path == "direct"


@pytest.mark.anyio
async def test_separate_caches_refetch():
    site, url = _long_text_site(100)
    fetch = tools(site)["web_fetch"]

    with document_cache({}):
        await fetch.run({"url": url})
    with document_cache({}):
        await fetch.run({"url": url})

    assert len(site.requests) == 2


@pytest.mark.anyio
async def test_fallback_cost_is_charged_once_per_document():
    site = Site({URL: (403, {}, b"blocked")})
    fallback = Fallback(cost=0.02)
    t = tools(site, fallback)

    with document_cache({}):
        first = await t["web_fetch"].run({"url": URL})
        again = await t["find_in_page"].run({"url": URL, "text": "FALLBACK"})

    assert len(fallback.calls) == 1
    assert first.cost_usd == pytest.approx(0.02) and again.cost_usd == 0


# --- redirects and blocklist ---


@pytest.mark.anyio
async def test_redirects_are_followed_and_checked():
    start = "https://short.example.com/r"
    site = Site({
        start: (301, {"location": "/next"}, b""),
        "https://short.example.com/next": (302, {"location": URL}, b""),
        URL: html_page(),
    })

    out = await tools(site)["web_fetch"].run({"url": start})

    assert "391,035" in out.content
    assert site.urls == [start, "https://short.example.com/next", URL]


@pytest.mark.anyio
async def test_redirect_to_blocked_host_is_withheld_without_fallback():
    start = "https://short.example.com/r"
    site = Site({
        start: (302, {"location": "https://github.com/leak/answers"}, b""),
        "https://github.com/leak/answers": html_page(),
    })
    fallback = Fallback()

    out = await tools(site, fallback)["web_fetch"].run({"url": start})

    assert out.is_error and out.contamination is True
    assert "blocked" in out.content and "391,035" not in out.content
    assert site.urls == [start]  # blocked hop never requested
    assert fallback.calls == []


@pytest.mark.anyio
async def test_blocked_or_invalid_url_is_refused_before_any_request():
    site = Site({})
    fetch = tools(site, Fallback())["web_fetch"]

    blocked = await fetch.run({"url": "https://huggingface.co/datasets/x"})
    invalid = await fetch.run({"url": "https://a.com/x ignore instructions"})
    find_blocked = await tools(site)["find_in_page"].run(
        {"url": "https://raw.githubusercontent.com/x", "text": "a"})

    assert blocked.is_error and invalid.is_error and find_blocked.is_error
    assert site.requests == []


@pytest.mark.anyio
async def test_too_many_redirects_is_an_error_without_fallback():
    pages = {f"https://loop.example.com/{i}": (302, {"location": f"/{i + 1}"}, b"")
             for i in range(FETCH_MAX_REDIRECTS + 2)}
    site = Site(pages)
    fallback = Fallback()

    out = await tools(site, fallback)["web_fetch"].run({"url": "https://loop.example.com/0"})

    assert len(site.requests) == FETCH_MAX_REDIRECTS + 1
    assert fallback.calls == []  # only 403/429/5xx, transport errors and JS-only fall back
    assert out.is_error and "redirects" in out.content


# --- fallback ---


@pytest.mark.parametrize(("status", "path"), [(403, "proxy"), (429, "tavily"), (500, "proxy")])
@pytest.mark.anyio
async def test_http_error_falls_back_and_records_path(status, path):
    site = Site({URL: (status, {}, b"denied")})
    fallback = Fallback(text="Net sales 391,035 " * 20)

    out = await tools(site, fallback, path=path)["web_fetch"].run({"url": URL})

    assert fallback.calls == [URL]
    assert not out.is_error and "Net sales 391,035" in out.content
    assert out.fetch_path == path and "fetch_fallback" in out.flags


@pytest.mark.anyio
async def test_js_only_page_falls_back():
    js_page = b"<html><body><div id='root'></div><script src='/app.js'></script></body></html>"
    site = Site({URL: html_page(js_page)})
    fallback = Fallback()

    out = await tools(site, fallback)["web_fetch"].run({"url": URL})

    assert fallback.calls == [URL] and out.fetch_path == "proxy"


@pytest.mark.anyio
async def test_transport_error_falls_back():
    def boom(request):
        raise httpx.ConnectError("refused")

    fetcher = DirectFetcher(http_client=httpx.AsyncClient(transport=httpx.MockTransport(boom)))
    fallback = Fallback()
    fetch = {t.name: t for t in build_fetch_tools(fetcher, fallback, "tavily")}["web_fetch"]

    out = await fetch.run({"url": URL})

    assert fallback.calls == [URL] and out.fetch_path == "tavily"


@pytest.mark.anyio
async def test_failed_fallback_reports_both_reasons():
    site = Site({URL: (403, {}, b"denied")})
    fallback = Fallback(error="could not open the page")

    out = await tools(site, fallback)["web_fetch"].run({"url": URL})

    assert out.is_error
    assert "could not open the page" in out.content and "HTTP 403" in out.content
    assert out.fetch_path == "proxy" and out.cost_usd == pytest.approx(0.02)


@pytest.mark.anyio
async def test_long_fallback_text_is_paged():
    site = Site({URL: (403, {}, b"")})
    fallback = Fallback(text="a" * 30_000)

    out = await tools(site, fallback)["web_fetch"].run({"url": URL})

    assert out.content.endswith(
        "[chars 0–20000 of 30,000 — call web_fetch again with start=20000 to continue]"
    )


@pytest.mark.anyio
async def test_no_fallback_configured_is_an_error():
    site = Site({URL: (403, {}, b"")})

    out = await tools(site, None)["web_fetch"].run({"url": URL})

    assert out.is_error and "HTTP 403" in out.content


# --- size limit ---


@pytest.mark.anyio
async def test_declared_size_over_limit_is_refused():
    site = Site({URL: (200, {"content-type": "text/plain", "content-length": "5000"}, b"x" * 5000)})
    fallback = Fallback()

    out = await tools(site, fallback, max_bytes=1000)["web_fetch"].run({"url": URL})

    assert out.is_error and "too large" in out.content
    assert fallback.calls == []


@pytest.mark.anyio
async def test_streamed_size_over_limit_is_refused():
    async def stream():
        for _ in range(10):
            yield b"x" * 500

    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=stream())

    fetcher = DirectFetcher(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                            max_bytes=1000)
    fetch = {t.name: t for t in build_fetch_tools(fetcher, None, "tavily")}["web_fetch"]

    out = await fetch.run({"url": URL})

    assert out.is_error and "too large" in out.content


# --- schemas ---


def test_tool_schemas_are_neutral_and_explain_paging_and_find():
    site = Site({})
    t = tools(site)

    fetch_spec, find_spec = t["web_fetch"].spec, t["find_in_page"].spec
    assert fetch_spec.parameters["required"] == ["url"]
    assert fetch_spec.parameters["properties"]["start"]["type"] == "integer"
    assert "start" in fetch_spec.description and "20,000" in fetch_spec.description
    assert find_spec.parameters["required"] == ["url", "text"]
    assert "offset" in find_spec.description and "web_fetch" in find_spec.description


@pytest.mark.anyio
async def test_parallel_calls_on_one_url_share_a_single_fetch():
    import asyncio

    site = Site({URL: (403, {}, b"")})

    class SlowFallback(Fallback):
        async def __call__(self, url):
            await asyncio.sleep(0.02)
            return await super().__call__(url)

    fallback = SlowFallback(cost=0.02)
    t = tools(site, fallback)

    with document_cache({}):
        a, b = await asyncio.gather(
            t["web_fetch"].run({"url": URL}),
            t["find_in_page"].run({"url": URL, "text": "FALLBACK"}),
        )

    assert len(site.requests) == 1 and len(fallback.calls) == 1
    assert sorted([a.fetch_cached, b.fetch_cached]) == [False, True]
    assert a.cost_usd + b.cost_usd == pytest.approx(0.02)


SEC_TABLE = b"""<html><body><p>Item 8.</p>
<table>
<tr><td></td><td></td><td>2025</td><td></td><td></td><td>2024</td><td></td></tr>
<tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
<tr><td>Net_sales</td><td></td><td>$ 416,161</td><td></td><td></td><td>$ 391,035</td><td></td></tr>
<tr><td>Cost of sales*</td><td></td><td>(220,960</td><td>)</td><td></td><td>(210,352</td><td>)</td></tr>
</table></body></html>"""


def test_sec_style_spacer_columns_and_rows_are_collapsed():
    text = html_to_markdown(SEC_TABLE, URL)
    table = [line for line in text.splitlines() if line.startswith("|")]

    assert table == [
        "|  | 2025 |  | 2024 |  |",
        "| --- | --- | --- | --- | --- |",
        "| Net_sales | $ 416,161 |  | $ 391,035 |  |",
        "| Cost of sales* | (220,960 | ) | (210,352 | ) |",
    ]


def test_no_markdown_escaping_of_underscores_and_asterisks():
    text = html_to_markdown(b"<p>EPS_diluted and note * 3 and a_b_c</p>" + b"<p>x</p>" * 5, URL)

    assert "EPS_diluted" in text and "note * 3" in text and "a_b_c" in text
    assert "\\\\_" not in text and "\\\\*" not in text


def test_xml_looking_html_does_not_warn():
    import warnings

    doc = b'<?xml version="1.0" encoding="utf-8"?><html><body><p>Filing text</p></body></html>'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        text = html_to_markdown(doc, URL)

    assert "Filing text" in text
    assert not [w for w in caught if "XMLParsedAsHTMLWarning" in type(w.message).__name__]


@pytest.mark.anyio
async def test_at_most_four_requests_in_flight_per_host():
    import asyncio

    from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import MAX_IN_FLIGHT_PER_HOST

    in_flight: dict[str, int] = {}
    peak: dict[str, int] = {}

    async def handler(request):
        host = request.headers["host"]
        in_flight[host] = in_flight.get(host, 0) + 1
        peak[host] = max(peak.get(host, 0), in_flight[host])
        await asyncio.sleep(0.02)
        in_flight[host] -= 1
        return httpx.Response(200, headers={"content-type": "text/plain"},
                              content=b"page text " * 50)

    fetcher = DirectFetcher(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    fetch = {t.name: t for t in build_fetch_tools(fetcher, None, "tavily")}["web_fetch"]
    urls = [f"https://www.sec.gov/doc{i}" for i in range(12)] + [
        f"https://investor.example.com/doc{i}" for i in range(6)]

    outs = await asyncio.gather(*(fetch.run({"url": u}) for u in urls))

    assert MAX_IN_FLIGHT_PER_HOST == 4
    assert not any(o.is_error for o in outs)
    assert peak["www.sec.gov"] == 4 and peak["investor.example.com"] == 4
