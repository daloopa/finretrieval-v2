"""web_fetch / find_in_page: our own HTTP fetcher, paged reads and find, identical for every model.

Both backends use the same direct fetcher; only the fallback differs (Tavily extract on the
tavily backend, the OpenAI search-model proxy on the openai backend). Documents are cached per
QUESTION (never across questions or models), so paging and find don't refetch.

Converter: markdownify + BeautifulSoup (lxml). It converts the WHOLE page deterministically,
turning <table> into markdown tables, instead of a main-content extractor such as trafilatura
whose boilerplate heuristics can drop tables, footnotes and statement pages -- exactly the
parts financial questions need. bs4 and lxml were already dependencies.
"""

import asyncio
import hashlib
import io
import os
import re
import warnings
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from markdownify import markdownify

from .netguard import Resolver, UnsafeUrlError, vet_url
from .registry import Tool, ToolOutput
from .urls import has_blocked_content, is_blocked, is_valid_fetch_url, normalize_url

FETCH_PAGE_CHARS = 20_000
FETCH_MAX_BYTES = 25 * 1024 * 1024
FETCH_TIMEOUT_S = 30.0  # whole fetch, all redirect hops
FETCH_MAX_REDIRECTS = 5
JS_ONLY_MIN_CHARS = 200  # HTML with less extracted text than this is treated as JS-rendered
FIND_MAX_MATCHES = 10
FIND_CONTEXT_CHARS = 500
# Politeness: at most this many direct requests in flight per host, across every concurrent
# question of a collector (SEC EDGAR asks for no more than 10 requests per second)
MAX_IN_FLIGHT_PER_HOST = 4

# SEC EDGAR (and good manners) require a descriptive User-Agent with a contact: set
# HARNESS_FETCH_USER_AGENT to one with your own contact email before a run
USER_AGENT_ENV = "HARNESS_FETCH_USER_AGENT"
DEFAULT_USER_AGENT = "FinRetrieval research bot (set HARNESS_FETCH_USER_AGENT to add a contact email)"
ACCEPT = "text/html,application/xhtml+xml,application/pdf,text/plain,application/json;q=0.9,*/*;q=0.5"

_NOISE_TAGS = ("script", "style", "noscript", "template", "svg", "head", "iframe", "canvas")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}

INVALID_URL_ERROR = "Error: 'url' must be a single absolute http(s) URL with no whitespace"


def fetch_user_agent() -> str:
    """User-Agent for direct fetches (HARNESS_FETCH_USER_AGENT overrides the default)."""
    return os.environ.get(USER_AGENT_ENV) or DEFAULT_USER_AGENT


def fetch_config(fallback: str) -> dict[str, Any]:
    """Provenance: everything that shapes what web_fetch / find_in_page return."""
    return {
        "page_chars": FETCH_PAGE_CHARS,
        "timeout_s": FETCH_TIMEOUT_S,
        "max_bytes": FETCH_MAX_BYTES,
        "max_redirects": FETCH_MAX_REDIRECTS,
        "js_only_min_chars": JS_ONLY_MIN_CHARS,
        "find_max_matches": FIND_MAX_MATCHES,
        "find_context_chars": FIND_CONTEXT_CHARS,
        "max_in_flight_per_host": MAX_IN_FLIGHT_PER_HOST,
        "user_agent_hash": hashlib.sha256(fetch_user_agent().encode()).hexdigest()[:12],
        "converter": (
            f"markdownify {version('markdownify')} + beautifulsoup4 {version('beautifulsoup4')}"
            f" (lxml {version('lxml')})"
        ),
        "pdf": f"pypdf {version('pypdf')}",
        "fallback": fallback,
    }


# --- conversion ---


_SEPARATOR_CELL = re.compile(r"^\s*:?-{3,}:?\s*$")


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _compact_table(lines: list[str]) -> list[str]:
    """Drop fully empty rows and columns of one markdown table (SEC spacer cells)."""
    rows = [_split_row(line) for line in lines]
    body = [r for r in rows if not all(_SEPARATOR_CELL.match(c) for c in r)]
    width = max((len(r) for r in body), default=0)
    body = [r + [""] * (width - len(r)) for r in body]
    body = [r for r in body if any(body_cell for body_cell in r)]
    keep = [j for j in range(width) if any(r[j] for r in body)]
    if not body or not keep:
        return []
    out = ["| " + " | ".join(r[j] for j in keep) + " |" for r in body]
    out.insert(1, "| " + " | ".join("---" for _ in keep) + " |")
    return out


def compact_markdown_tables(text: str) -> str:
    """Collapse empty table rows/columns (token bloat in SEC filings); other lines as-is."""
    out: list[str] = []
    block: list[str] = []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            block.append(line)
            continue
        if block:
            out.extend(_compact_table(block))
            block = []
        out.append(line)
    return "\n".join(out[:-1])


def html_to_markdown(html: bytes | str, base_url: str) -> str:
    """Whole-page HTML -> markdown: tables kept as markdown tables, links made absolute."""
    with warnings.catch_warnings():
        # Filings often start with an XML declaration; parsing them as HTML is intended
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(list(_NOISE_TAGS)):
        tag.decompose()
    # Inline-XBRL filings carry a hidden ix:header block of machine metadata
    for tag in soup.find_all(lambda t: (t.name or "").startswith("ix:header")):
        tag.decompose()
    for a in soup.find_all("a", href=True):
        a["href"] = urljoin(base_url, a["href"])
    text = markdownify(
        str(soup),
        heading_style="ATX",
        strip=["img"],
        # verbatim text: EPS_diluted, footnote markers (*) stay as they are
        escape_underscores=False,
        escape_asterisks=False,
    )
    text = compact_markdown_tables("\n".join(line.rstrip() for line in text.splitlines()))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pdf_to_text(data: bytes) -> str:
    """Text of every PDF page, in order."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()


def _kind(content_type: str, body: bytes) -> str:
    """pdf | html | text | other, from the Content-Type (sniffed when missing or generic)."""
    head = body[:1024].lstrip().lower()
    if content_type == "application/pdf" or body.startswith(b"%PDF"):
        return "pdf"
    if "html" in content_type:
        return "html"
    if (
        content_type.startswith("text/")
        or content_type in ("application/json", "application/xml")
        or content_type.endswith(("+json", "+xml"))
    ):
        return "text"
    if content_type in ("", "application/octet-stream"):
        if head.startswith((b"<!doctype html", b"<html")):
            return "html"
        try:
            body.decode("utf-8")
            return "text"
        except UnicodeDecodeError:
            return "other"
    return "other"


# --- direct fetcher ---


@dataclass
class Document:
    """One fetched document's full text and which path served it."""

    url: str
    final_url: str
    text: str
    path: str  # direct | proxy | tavily


@dataclass
class DirectOutcome:
    """Result of one direct fetch: a document, or why not.

    fallback: whether the backend fallback may try (bot blocks, server errors, transport
    errors, JS-only pages). deterministic: the same URL would fail the same way again in this
    question (blocked, not allowed, too large, unsupported, 404...), so the failure is cached.
    """

    document: Document | None = None
    reason: str | None = None
    blocked_url: str | None = None
    fallback: bool = False
    deterministic: bool = False


class _TooLargeError(Exception):
    pass


class DirectFetcher:
    """httpx GET with a descriptive User-Agent, manual redirects, size and time limits."""

    def __init__(
        self,
        http_client: httpx.AsyncClient | None = None,
        user_agent: str | None = None,
        max_bytes: int = FETCH_MAX_BYTES,
        timeout_s: float = FETCH_TIMEOUT_S,
        max_redirects: int = FETCH_MAX_REDIRECTS,
        resolver: Resolver | None = None,
    ):
        self._owns_client = http_client is None
        # No keep-alive: requests are pinned to an IP, so a pooled connection could otherwise
        # be reused for a different hostname on the same IP without its own SNI/cert check.
        self._http = http_client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_s),
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        self.resolver = resolver  # None: the system resolver (tests inject a fake)
        # One fetcher per collector, shared by its concurrent questions: so is this limit
        self._host_slots: dict[str, asyncio.Semaphore] = {}
        self._headers = {"User-Agent": user_agent or fetch_user_agent(), "Accept": ACCEPT}
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s
        self.max_redirects = max_redirects

    async def fetch(self, url: str) -> DirectOutcome:
        """Fetch and convert `url`; never raises for network or content problems."""
        try:
            async with asyncio.timeout(self.timeout_s):
                return await self._fetch(url)
        except TimeoutError:
            return DirectOutcome(reason=f"timed out after {self.timeout_s:.0f}s", fallback=True)
        except _TooLargeError:
            return DirectOutcome(
                reason=f"document too large (over {self.max_bytes:,} bytes)", deterministic=True
            )
        except httpx.HTTPError as e:
            return DirectOutcome(reason=f"{type(e).__name__}: {e}".rstrip(": "), fallback=True)
        except OSError as e:
            # We couldn't resolve it, so we can't vet it: never hand it to a fallback either
            # (transient: not cached, a later call may resolve it)
            return DirectOutcome(reason=f"could not resolve host: {e}")

    async def _fetch(self, url: str) -> DirectOutcome:
        current = url
        for _ in range(self.max_redirects + 1):
            # Blocklist at EVERY hop, before requesting it (the final URL included)
            if is_blocked(current):
                return DirectOutcome(
                    blocked_url=current, reason="redirected to a blocked domain", deterministic=True
                )
            # SSRF guard, every hop: public addresses on 80/443 only, connection pinned to the
            # vetted IP (Host header + TLS SNI/cert check keep using the hostname)
            try:
                target = await vet_url(current, self.resolver)
            except UnsafeUrlError as e:
                return DirectOutcome(reason=f"URL not allowed: {e}", deterministic=True)
            slot = self._host_slots.setdefault(
                target.hostname, asyncio.Semaphore(MAX_IN_FLIGHT_PER_HOST)
            )
            async with slot, self._http.stream(
                "GET",
                target.pinned_url,
                headers={**self._headers, "Host": target.host_header},
                extensions={"sni_hostname": target.hostname},
            ) as resp:
                location = resp.headers.get("location")
                if resp.status_code in _REDIRECT_STATUSES and location:
                    current = urljoin(current, location)
                    if not is_valid_fetch_url(current):
                        return DirectOutcome(
                            reason=f"redirected to an invalid URL: {current}", deterministic=True
                        )
                    continue
                if not 200 <= resp.status_code < 300:
                    # Bot blocks and server errors may work through the fallback (and later);
                    # anything else (404, 410, 401...) won't, and is the same next time
                    retryable = resp.status_code in (403, 429) or resp.status_code >= 500
                    return DirectOutcome(
                        reason=f"HTTP {resp.status_code}",
                        fallback=retryable,
                        deterministic=not retryable,
                    )
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > self.max_bytes:
                    raise _TooLargeError
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body += chunk
                    if len(body) > self.max_bytes:
                        raise _TooLargeError
                content_type = (resp.headers.get("content-type") or "").split(";")[0]
                return await self._convert(
                    url, current, content_type.strip().lower(), bytes(body), resp.charset_encoding
                )
        return DirectOutcome(
            reason=f"more than {self.max_redirects} redirects", deterministic=True
        )

    async def _convert(
        self, url: str, final_url: str, content_type: str, body: bytes, encoding: str | None
    ) -> DirectOutcome:
        kind = _kind(content_type, body)
        if kind == "other":
            return DirectOutcome(
                reason=f"unsupported content type: {content_type or 'unknown'}", deterministic=True
            )
        try:
            if kind == "pdf":
                text = await asyncio.to_thread(pdf_to_text, body)
            elif kind == "html":
                # CPU-bound on big filings: keep it off the event loop
                text = await asyncio.to_thread(html_to_markdown, body, final_url)
            else:
                text = body.decode(encoding or "utf-8", errors="replace").strip()
        except Exception as e:  # malformed PDF/HTML
            return DirectOutcome(
                reason=f"could not extract text: {type(e).__name__}: {e}", deterministic=True
            )
        if kind == "html" and len(text) < JS_ONLY_MIN_CHARS:
            return DirectOutcome(
                reason="near-empty page text (JavaScript-rendered page?)",
                fallback=True,
                deterministic=True,
            )
        if not text:
            return DirectOutcome(reason="no text extracted", deterministic=True)
        return DirectOutcome(document=Document(url, final_url, text, "direct"))

    async def aclose(self) -> None:
        """Release the HTTP client if we created it."""
        if self._owns_client:
            await self._http.aclose()


# --- per-question document cache ---

_documents: ContextVar[dict[str, Any] | None] = ContextVar("harness_documents", default=None)


def set_document_cache(documents: dict[str, Any]) -> None:
    """Bind the current (per-question) context to `documents` (the loop's _RunState dict)."""
    _documents.set(documents)


@contextmanager
def document_cache(documents: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Scope a document cache to a block (tests; the loop uses set_document_cache per task)."""
    token = _documents.set(documents)
    try:
        yield documents
    finally:
        _documents.reset(token)


def _cache() -> dict[str, Any]:
    # Outside a question (no cache bound) every call gets a throwaway dict: never shared
    cache = _documents.get()
    return cache if cache is not None else {}


# --- rendering ---


def render_page(text: str, start: int) -> ToolOutput | str:
    """Up to FETCH_PAGE_CHARS from `start`, with a footer saying where the next page starts."""
    total = len(text)
    if start >= total and total:
        return ToolOutput(
            content=f"Error: start={start} is past the end of the document ({total:,} chars)",
            is_error=True,
        )
    end = min(start + FETCH_PAGE_CHARS, total)
    page = text[start:end]
    if end < total:
        return page + (
            f"\n\n[chars {start}–{end} of {total:,} — call web_fetch again with "
            f"start={end} to continue]"
        )
    if start > 0:
        return page + f"\n\n[chars {start}–{end} of {total:,} (end of document)]"
    return page


def find_matches(text: str, query: str, url: str) -> str:
    """Case-insensitive matches of `query`, each with its offset and surrounding text."""
    haystack, needle = text.lower(), query.lower()
    offsets = []
    pos = haystack.find(needle)
    while pos != -1:
        offsets.append(pos)
        pos = haystack.find(needle, pos + 1)
    if not offsets:
        return f'No matches for "{query}" in {url} ({len(text):,} chars).'
    shown = offsets[:FIND_MAX_MATCHES]
    header = f'{len(offsets)} matches for "{query}" in {url} ({len(text):,} chars)'
    if len(offsets) > len(shown):
        header += f"; showing the first {len(shown)}"
    blocks = [
        f"[{i}] offset {o}\n"
        f"{text[max(0, o - FIND_CONTEXT_CHARS):o + len(query) + FIND_CONTEXT_CHARS]}"
        for i, o in enumerate(shown, 1)
    ]
    return (
        header + ". Read around a match with web_fetch(url, start=offset).\n\n"
        + "\n\n".join(blocks)
    )


# --- tools ---

FallbackFetch = Callable[[str], Awaitable[ToolOutput]]


def _cache_key(url: str) -> str:
    """Per-question cache key: scheme-aware (http and https may serve different pages)."""
    return f"{url.split(':', 1)[0].lower()}://{normalize_url(url)}"


def _parse_start(value: Any) -> int | None:
    """start as a non-negative int: ints, integral floats (20000.0) and digit strings."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value >= 0 else None
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        return int(value.strip())
    return None


def build_fetch_tools(
    fetcher: DirectFetcher | None,
    fallback: FallbackFetch | None,
    fallback_path: str,
    resolver: Resolver | None = None,
) -> list[Tool]:
    """web_fetch + find_in_page over the direct fetcher, falling back to `fallback`.

    `fallback` returns the page's FULL text (it's paged here like a direct fetch).
    `fallback_path` ("proxy" or "tavily") is recorded as the call's fetch_path.
    """

    async def get_document(url: str) -> tuple[Document | None, ToolOutput]:
        """(document, usage) or (None, error), from the per-question cache when possible.

        Only successes and deterministic failures are cached; a transient failure (timeout,
        403/429/5xx, transport error, failed fallback) is shared with calls already waiting
        on it, then dropped so a later call can try again.
        """
        if not is_valid_fetch_url(url):
            return None, ToolOutput(content=INVALID_URL_ERROR, is_error=True)
        if is_blocked(url):
            return None, ToolOutput(content=f"Error: domain is blocked: {url}", is_error=True)
        cache = _cache()
        key = _cache_key(url)
        if key in cache:
            # Also covers a fetch still in flight: parallel calls in one turn (e.g. web_fetch
            # and find_in_page on the same URL) share it instead of paying for it twice
            doc, first = await asyncio.shield(cache[key])
            # Already paid for and counted: a cache hit carries no cost or event flags
            return doc, ToolOutput(
                content=first.content if doc is None else "",
                is_error=doc is None,
                contamination=first.contamination,
                fetch_path=first.fetch_path,
                fetch_cached=True,
            )
        pending: asyncio.Future = asyncio.get_running_loop().create_future()
        cache[key] = pending
        try:
            doc, out, cacheable = await fetch_document(url)
            doc, out = _withhold_answer_key(doc, out)
        except BaseException as e:
            cache.pop(key, None)  # nothing cached: a later call may try again
            if isinstance(e, Exception):
                pending.set_exception(e)
                pending.exception()  # mark retrieved: waiters (if any) re-raise it
            else:
                pending.cancel()
            raise
        pending.set_result((doc, out))
        if not cacheable:
            cache.pop(key, None)
        return doc, out

    def _withhold_answer_key(
        doc: Document | None, out: ToolOutput
    ) -> tuple[Document | None, ToolOutput]:
        """A document that mentions the answer key is withheld (its cost is kept)."""
        if doc is None or not has_blocked_content(doc.text):
            return doc, out
        return None, out.model_copy(update={
            "content": "Error: page content withheld: it references a blocked source",
            "is_error": True,
            "contamination": True,
            "flags": [*out.flags, "withheld"],
        })

    def _from_fallback(url: str, out: ToolOutput, flags: list[str]) -> Document:
        text = out.content
        if out.fetch_mismatch and out.source_url:
            # The proxy read a different page: say so, so the model doesn't mistake it
            text = (
                "Note: the requested page could not be opened directly; this text is from "
                f"{out.source_url}.\n\n{text}"
            )
        return Document(url, out.source_url or url, text, fallback_path)

    async def fetch_document(url: str) -> tuple[Document | None, ToolOutput, bool]:
        """(document or None, usage or error, cacheable)."""
        if fetcher is None:  # fallback engine only (no direct fetcher configured)
            # Vet first anyway: an internal URL must never be handed to Tavily or OpenAI
            try:
                await vet_url(url, resolver)
            except UnsafeUrlError as e:
                error = f"Error: could not fetch {url}: URL not allowed: {e}"
                return None, ToolOutput(content=error, is_error=True), True
            except OSError as e:
                error = f"Error: could not fetch {url}: could not resolve host: {e}"
                return None, ToolOutput(content=error, is_error=True), False
            out = await fallback(url)
            if out.is_error:
                return None, out.model_copy(update={"fetch_path": fallback_path}), False
            doc = _from_fallback(url, out, out.flags)
            return doc, out.model_copy(update={"content": "", "fetch_path": fallback_path}), True
        outcome = await fetcher.fetch(url)
        if outcome.document:
            return outcome.document, ToolOutput(content="", fetch_path="direct"), True
        if outcome.blocked_url:
            error = ToolOutput(
                content="Error: page redirected to a blocked domain",
                is_error=True,
                contamination=True,
                fetch_path="direct",
                flags=["withheld"],
            )
            return None, error, True
        if outcome.fallback and fallback is not None:
            out = await fallback(url)
            flags = [*out.flags, "fetch_fallback"]
            if out.is_error:
                content = f"{out.content} (direct fetch failed: {outcome.reason})"
                return None, out.model_copy(
                    update={"content": content, "fetch_path": fallback_path, "flags": flags}
                ), False
            doc = _from_fallback(url, out, flags)
            return doc, out.model_copy(
                update={"content": "", "fetch_path": fallback_path, "flags": flags}
            ), True
        error = ToolOutput(
            content=f"Error: could not fetch {url}: {outcome.reason}",
            is_error=True,
            fetch_path="direct",
        )
        return None, error, outcome.deterministic

    async def web_fetch(args: dict[str, Any]) -> ToolOutput:
        url = str(args.get("url", "")).strip()
        start = _parse_start(args.get("start"))
        if start is None:
            return ToolOutput(content="Error: 'start' must be a non-negative integer", is_error=True)
        doc, out = await get_document(url)
        if doc is None:
            return out
        page = render_page(doc.text, start)
        if isinstance(page, ToolOutput):
            # Keep the usage (a first read past the end still paid for the fetch)
            return out.model_copy(update={"content": page.content, "is_error": True})
        return out.model_copy(update={"content": page or "(empty page)"})

    async def find_in_page(args: dict[str, Any]) -> ToolOutput:
        url = str(args.get("url", "")).strip()
        query = str(args.get("text", "")).strip()
        if not query:
            return ToolOutput(content="Error: 'text' is required", is_error=True)
        doc, out = await get_document(url)
        if doc is None:
            return out
        return out.model_copy(update={"content": find_matches(doc.text, query, url)})

    return [
        Tool(
            name="web_fetch",
            description=(
                "Fetch a web page or document (HTML, PDF, text) by URL and return its text, "
                f"{FETCH_PAGE_CHARS:,} characters at a time. For longer documents a footer "
                "gives the next offset: call again with start=<offset> to continue reading."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute http(s) URL"},
                    "start": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Character offset to start reading from (default 0)",
                    },
                },
                "required": ["url"],
            },
            run=web_fetch,
        ),
        Tool(
            name="find_in_page",
            description=(
                "Search the text of a web page or document by URL for a phrase "
                f"(case-insensitive). Returns up to {FIND_MAX_MATCHES} matches with their "
                "character offsets and surrounding text; read on from a match with "
                "web_fetch(url, start=offset)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute http(s) URL"},
                    "text": {"type": "string", "description": "Phrase to search for"},
                },
                "required": ["url", "text"],
            },
            run=find_in_page,
        ),
    ]
