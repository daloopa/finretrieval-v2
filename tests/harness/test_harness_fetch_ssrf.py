"""SSRF guard: only public addresses on ports 80/443, vetted and pinned on every hop."""

import httpx
import pytest

from finretrieval_v2.harness.collection.collectors.harness.tools import ToolOutput
from finretrieval_v2.harness.collection.collectors.harness.tools.fetch import DirectFetcher, build_fetch_tools
from finretrieval_v2.harness.collection.collectors.harness.tools.netguard import (
    UnsafeUrlError,
    is_public_address,
    vet_url,
)

PUBLIC = "93.184.216.34"


class Resolver:
    """Fake getaddrinfo: host -> list of answers (one list consumed per call)."""

    def __init__(self, answers: dict[str, list[list[str]]], default=(PUBLIC,)):
        self.answers = {h: list(a) for h, a in answers.items()}
        self.default = list(default)
        self.calls: list[str] = []

    async def __call__(self, host: str, port: int) -> list[str]:
        self.calls.append(host)
        queue = self.answers.get(host)
        if queue:
            return queue.pop(0) if len(queue) > 1 else queue[0]
        return self.default


class Recorder:
    def __init__(self, pages: dict[str, tuple[int, dict, bytes]]):
        self.pages = pages
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        original = f"{request.url.scheme}://{request.headers['host']}{request.url.raw_path.decode()}"
        status, headers, body = self.pages.get(original, (404, {}, b""))
        return httpx.Response(status, headers=headers, content=body)


class Fallback:
    def __init__(self):
        self.calls: list[str] = []

    async def __call__(self, url):
        self.calls.append(url)
        return ToolOutput(content="fallback text " * 30)


def _tools(recorder, resolver, fallback=None, with_fetcher=True):
    fetcher = DirectFetcher(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder.handler)),
        resolver=resolver,
    ) if with_fetcher else None
    built = build_fetch_tools(fetcher, fallback, "proxy", resolver=resolver)
    return {t.name: t for t in built}


PAGE = (200, {"content-type": "text/plain"}, b"public page text " * 20)


@pytest.mark.parametrize("addr", [
    "127.0.0.1", "::ffff:127.0.0.1", "169.254.169.254", "10.0.0.1", "172.16.5.4",
    "192.168.1.1", "100.64.0.1", "::1", "fc00::1", "fd12::1", "fe80::1", "0.0.0.0",
    "224.0.0.1", "ff02::1", "240.0.0.1", "64:ff9b::7f00:1", "64:ff9b:1::a00:1",
    "2002:7f00:1::1", "2001::1",
])
def test_non_public_addresses_are_rejected(addr):
    import ipaddress

    assert is_public_address(ipaddress.ip_address(addr)) is False


@pytest.mark.parametrize("addr", ["93.184.216.34", "8.8.8.8", "2606:2800:220:1::",
                                  "64:ff9b::808:808"])
def test_public_addresses_are_allowed(addr):
    import ipaddress

    assert is_public_address(ipaddress.ip_address(addr)) is True


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin",
    "http://[::ffff:127.0.0.1]/",
    "http://[::1]/",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.1.2.3/",
    "http://192.168.0.10/",
    "http://100.64.1.1/",
    "http://[fc00::1]/",
    "http://[fe80::1]/",
    "http://0x7f000001/",
    "http://2130706433/",
    "http://0177.0.0.1/",
    "http://127.1/",
    "http://0/",
])
@pytest.mark.anyio
async def test_internal_urls_in_every_notation_are_refused_before_any_request(url):
    recorder = Recorder({})
    fallback = Fallback()
    # the real getaddrinfo normalizes numeric literals without touching the network
    tools = _tools(recorder, resolver=None, fallback=fallback)

    out = await tools["web_fetch"].run({"url": url})

    assert out.is_error and "not allowed" in out.content
    assert recorder.requests == [] and fallback.calls == []


@pytest.mark.anyio
async def test_hostname_resolving_to_any_private_address_is_refused():
    recorder = Recorder({"https://intranet.example.com/": PAGE})
    resolver = Resolver({"intranet.example.com": [[PUBLIC, "10.0.0.5"]]})
    fallback = Fallback()

    out = await _tools(recorder, resolver, fallback)["web_fetch"].run(
        {"url": "https://intranet.example.com/"})

    assert out.is_error and recorder.requests == [] and fallback.calls == []


@pytest.mark.parametrize("url", ["http://www.example.com:8080/x", "https://www.example.com:22/",
                                 "https://user:pw@www.example.com/"])
@pytest.mark.anyio
async def test_other_ports_and_userinfo_are_refused(url):
    recorder = Recorder({})

    out = await _tools(recorder, Resolver({}), Fallback())["web_fetch"].run({"url": url})

    assert out.is_error and recorder.requests == []


@pytest.mark.anyio
async def test_explicit_default_ports_are_allowed():
    recorder = Recorder({"https://www.example.com/x": PAGE})  # Host omits the default port

    out = await _tools(recorder, Resolver({}))["web_fetch"].run(
        {"url": "https://www.example.com:443/x"})

    assert not out.is_error


@pytest.mark.anyio
async def test_redirect_to_internal_address_is_refused_without_fallback():
    recorder = Recorder({
        "https://short.example.com/r": (302, {"location": "http://169.254.169.254/latest"}, b""),
    })
    fallback = Fallback()

    out = await _tools(recorder, Resolver({}), fallback)["web_fetch"].run(
        {"url": "https://short.example.com/r"})

    assert out.is_error and "not allowed" in out.content
    assert len(recorder.requests) == 1 and fallback.calls == []


@pytest.mark.anyio
async def test_redirect_to_hostname_that_resolves_private_is_refused():
    recorder = Recorder({
        "https://short.example.com/r": (302, {"location": "https://evil.example.net/x"}, b""),
    })
    resolver = Resolver({"evil.example.net": [["127.0.0.1"]]})

    out = await _tools(recorder, resolver, Fallback())["web_fetch"].run(
        {"url": "https://short.example.com/r"})

    assert out.is_error and len(recorder.requests) == 1


@pytest.mark.anyio
async def test_connection_is_pinned_to_the_vetted_ip_against_rebinding():
    """The host resolves public first, private later: the vetted public IP is the one used."""
    recorder = Recorder({"https://rebind.example.com/page": PAGE})
    resolver = Resolver({"rebind.example.com": [[PUBLIC], ["127.0.0.1"]]})

    out = await _tools(recorder, resolver)["web_fetch"].run(
        {"url": "https://rebind.example.com/page"})

    assert not out.is_error
    (request,) = recorder.requests
    assert request.url.host == PUBLIC  # connected to the vetted address, not re-resolved
    assert request.headers["host"] == "rebind.example.com"
    assert request.extensions["sni_hostname"] == "rebind.example.com"  # TLS SNI + cert check
    assert resolver.calls == ["rebind.example.com"]


@pytest.mark.anyio
async def test_ipv6_vetted_address_is_bracketed_and_pinned():
    recorder = Recorder({"https://v6.example.com/": PAGE})
    resolver = Resolver({"v6.example.com": [["2606:2800:220:1::"]]})

    out = await _tools(recorder, resolver)["web_fetch"].run({"url": "https://v6.example.com/"})

    assert not out.is_error
    assert recorder.requests[0].url.host == "2606:2800:220:1::"


@pytest.mark.anyio
async def test_fallback_only_mode_still_vets_before_the_fallback():
    fallback = Fallback()
    tools = _tools(Recorder({}), resolver=None, fallback=fallback, with_fetcher=False)

    out = await tools["find_in_page"].run({"url": "http://169.254.169.254/", "text": "x"})

    assert out.is_error and fallback.calls == []


@pytest.mark.anyio
async def test_vet_url_returns_the_pinned_target():
    target = await vet_url("https://www.example.com/a?b=1", Resolver({}))

    assert (target.hostname, target.port, target.ip) == ("www.example.com", 443, PUBLIC)
    assert target.pinned_url == f"https://{PUBLIC}:443/a?b=1"
    assert target.host_header == "www.example.com"


@pytest.mark.anyio
async def test_unresolvable_host_is_a_transient_failure_not_unsafe():
    async def fail(host, port):
        raise OSError("nodename nor servname provided")

    with pytest.raises(OSError):
        await vet_url("https://nx.example.com/", fail)
    with pytest.raises(UnsafeUrlError):
        await vet_url("https://127.0.0.1/", fail)
