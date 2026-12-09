"""SSRF guard for the direct fetcher: model-chosen URLs may only reach public hosts.

Every hop of a direct fetch is vetted here before it's requested:
- port 80 or 443 only (explicit or implied by the scheme); no userinfo in the URL;
- IP literals must be in canonical form: decimal / hex / octal / short forms (0x7f000001,
  2130706433, 0177.0.0.1, 127.1) are refused outright, since resolvers disagree on them;
- the host is resolved here (async getaddrinfo) and EVERY address must be public: not private,
  loopback, link-local, CGNAT, multicast, reserved or unspecified, with IPv4-mapped, NAT64
  (64:ff9b::/96, 64:ff9b:1::/48) and 6to4 forms judged by their embedded IPv4 address and
  Teredo refused;
- the request is then PINNED to the vetted address (DNS-rebinding safe): the URL carries the IP,
  the Host header carries the hostname, and httpcore's `sni_hostname` request extension makes
  TLS use the hostname for SNI and certificate verification. No second resolution happens.

A rejected URL is never handed to a fallback (Tavily / the OpenAI proxy) either.
"""

import asyncio
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

ALLOWED_PORTS = frozenset({80, 443})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
# Hosts that look numeric but aren't a canonical dotted quad (hex, decimal, octal, short)
_NUMERIC_HOST_RE = re.compile(r"^(0x[0-9a-f]+|[0-9.]+|[0-9a-fx.]*0x[0-9a-fx.]*)$", re.I)

Resolver = Callable[[str, int], Awaitable[list[str]]]


class UnsafeUrlError(ValueError):
    """The URL may not be fetched directly (non-public address, port, notation, userinfo)."""


@dataclass(frozen=True)
class Target:
    """A vetted URL and the address its connection is pinned to."""

    url: str
    hostname: str
    port: int
    ip: str

    @property
    def pinned_url(self) -> str:
        """The URL with its host replaced by the vetted IP (explicit port)."""
        parts = urlsplit(self.url)
        host = f"[{self.ip}]" if ":" in self.ip else self.ip
        return urlunsplit((parts.scheme, f"{host}:{self.port}", parts.path or "/",
                           parts.query, ""))

    @property
    def host_header(self) -> str:
        default = _DEFAULT_PORTS.get(urlsplit(self.url).scheme)
        return self.hostname if self.port == default else f"{self.hostname}:{self.port}"


def is_public_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True only for globally routable unicast addresses (embedded IPv4 forms judged as IPv4)."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public_address(ip.ipv4_mapped)
        if ip in _NAT64_WELL_KNOWN:
            return is_public_address(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip in _NAT64_LOCAL or ip.teredo is not None:
            return False
        if ip.sixtofour is not None:
            return is_public_address(ip.sixtofour)
    return bool(
        ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_private
    )


async def system_resolver(host: str, port: int) -> list[str]:
    """All addresses getaddrinfo returns for host (async, no caching)."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return sorted({info[4][0] for info in infos})


async def vet_url(url: str, resolver: Resolver | None = None) -> Target:
    """Vet one URL (one hop); raise UnsafeUrlError if it may not be fetched directly.

    Resolution failures (e.g. an unknown host) propagate as OSError: that's transient, not
    unsafe, and the caller treats it like any other connection failure.
    """
    parts = urlsplit(url)
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise UnsafeUrlError("only absolute http(s) URLs are allowed")
    if parts.username is not None or parts.password is not None:
        raise UnsafeUrlError("URLs with credentials are not allowed")
    try:
        port = parts.port or _DEFAULT_PORTS[parts.scheme]
    except ValueError as err:
        raise UnsafeUrlError("invalid port") from err
    if port not in ALLOWED_PORTS:
        raise UnsafeUrlError(f"port {port} is not allowed (80 and 443 only)")
    hostname = parts.hostname.rstrip(".").lower()

    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is None and _NUMERIC_HOST_RE.match(hostname):
        raise UnsafeUrlError(f"non-canonical IP address {hostname!r} is not allowed")

    if literal is not None:
        addresses = [str(literal)]
    else:
        addresses = await (resolver or system_resolver)(hostname, port)
        if not addresses:
            raise OSError(f"could not resolve {hostname}")
    for address in addresses:
        if not is_public_address(ipaddress.ip_address(address.split("%")[0])):
            raise UnsafeUrlError(f"address {address} of {hostname} is not public: not allowed")
    return Target(url=url, hostname=hostname, port=port, ip=addresses[0].split("%")[0])
