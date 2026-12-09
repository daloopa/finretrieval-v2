"""Alternative web backend: one fixed OpenAI search model serves every model's web tools.

Every model under test still sees the same `web_search(query)` and `web_fetch(url)` schemas;
only the engine behind them changes (no Tavily at all). Each call is one Responses API request
to a fixed search model (default alias gpt-6-luna, reasoning effort medium, store=False) with
OpenAI's hosted `web_search` tool, under fixed instructions: a search engine only for
web_search (no answering or summarizing), and "open exactly this URL, return its text
verbatim" for web_fetch.

OpenAI's hosted tool has no blocked-domains filter, so the blocklist is applied after the
fact: result entries whose URL, any URL in their text, or a url_citation inside them is blocked
are dropped; unstructured text involving a blocked source is withheld entirely; and
`contamination=True` is set if ANY cited or consulted source is blocked -- including sources
the search model read but did not list, which may have shaped an excerpt we cannot remove.
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import openai

from ....io import DEFAULT_SEARCH_DEPTH, SEARCH_DEPTHS  # noqa: F401  (re-exported)
from .registry import ToolFatalError, ToolOutput
from .urls import (  # noqa: F401  (is_valid_fetch_url / normalize_url re-exported)
    has_blocked_content,
    is_blocked,
    is_valid_fetch_url,
    normalize_url,
)
from .web import FETCH_MAX_CHARS

# OpenAI hosted web search tool-call fee: "$10.00 / 1k calls" (official pricing page,
# 2026-09-26). Search content tokens are billed as the search model's own input tokens,
# which are already in `usage`. Charged per web_search_call ITEM -- search, open_page and
# find_in_page alike -- the conservative reading of "per call"; openai_hosted_actions keeps
# the per-type counts, so a dashboard comparison after the smoke run can confirm it.
OPENAI_WEB_SEARCH_USD_PER_CALL = 0.010
ACTION_TYPES = ("search", "open_page", "find_in_page")
BILLED_ACTION_TYPES = ACTION_TYPES

DEFAULT_SEARCH_MODEL = "gpt-6-luna"
# Deep retrieval (decided 2026-09-26): the search model searches, opens the relevant pages and
# finds the passages, so it recovers roughly what a provider's native search would -- but it
# only ever copies text; it never answers. The proxy web_fetch fallback shares these settings.
SEARCH_EFFORT = "medium"
SEARCH_MAX_RESULTS = 5
SEARCH_MAX_RETURN_CHARS = 30_000  # cap on what one web_search returns to the model under test
SEARCH_INCLUDE = ["web_search_call.action.sources"]
OPENAI_SEARCH_TIMEOUT_S = 120.0
OPENAI_SEARCH_MAX_RETRIES = 2  # SDK retries: 429 / 5xx / connection errors
SEARCH_MAX_OUTPUT_TOKENS = 16_000
SEARCH_CONTEXT_SIZE = "high"  # WebSearchToolParam.search_context_size, pinned
SEARCH_TOOL: dict[str, Any] = {"type": "web_search", "search_context_size": SEARCH_CONTEXT_SIZE}

SEARCH_INSTRUCTIONS = (
    "Search the web for the query, then open the most relevant pages and use find-in-page to "
    "locate the passages, figures and tables relevant to the query. Return up to 5 sources, "
    "prioritising primary sources such as company filings and investor-relations pages. Format "
    "each source as: [n] title / URL / the relevant passages copied verbatim from the page "
    "(tables as plain-text rows). Never compute, infer, summarize, or state a final answer or "
    "conclusion, and never paraphrase numbers."
)

FETCH_INSTRUCTIONS = (
    "Open exactly this URL and return the page's main text content verbatim. Do not "
    "summarize, answer questions, or add commentary. If the page cannot be opened, reply "
    "exactly: FETCH_FAILED: <reason>."
)
FETCH_FAILED_PREFIX = "FETCH_FAILED:"

# Provider-visible request settings, recorded as the harness `search_config` provenance
OPENAI_SEARCH_CONFIG: dict[str, Any] = {
    "tool": SEARCH_TOOL,
    "reasoning_effort": SEARCH_EFFORT,
    "store": False,
    "include": SEARCH_INCLUDE,
    "max_results": SEARCH_MAX_RESULTS,
    "max_output_tokens": SEARCH_MAX_OUTPUT_TOKENS,
    "max_return_chars": SEARCH_MAX_RETURN_CHARS,
    "instructions_hash": hashlib.sha256(SEARCH_INSTRUCTIONS.encode()).hexdigest()[:12],
    "sdk_max_retries": OPENAI_SEARCH_MAX_RETRIES,
    "fee_usd_per_billed_action": OPENAI_WEB_SEARCH_USD_PER_CALL,
    "billed_action_types": list(BILLED_ACTION_TYPES),
}


# Search depth "basic" (decided 2026-09-26): a cheap search-only proxy. The search model only
# searches and copies result snippets; depth comes from the model under test's own web_fetch /
# find_in_page calls (direct fetch, free). Most deep-mode cost is the hosted-call fee, and most
# hosted calls there are the proxy's own open_page / find_in_page. web_fetch's proxy fallback
# keeps the deep settings either way.
BASIC_SEARCH_INSTRUCTIONS = (
    "Search the web for the query. Do not open pages. Return up to 5 results, each as: "
    "[n] title / URL / the search result's snippet or excerpt verbatim. Do not answer, "
    "summarize, compute, or add commentary."
)
BASIC_SEARCH_EFFORT = "low"
BASIC_SEARCH_CONTEXT_SIZE = "medium"
BASIC_SEARCH_MAX_OUTPUT_TOKENS = 4_000
BASIC_SEARCH_MAX_RETURN_CHARS = 10_000


@dataclass(frozen=True)
class SearchProfile:
    """Provider-visible settings of one web_search request, per search depth."""

    instructions: str
    effort: str
    context_size: str
    max_output_tokens: int
    max_return_chars: int

    @property
    def tool(self) -> dict[str, Any]:
        return {"type": "web_search", "search_context_size": self.context_size}


SEARCH_PROFILES: dict[str, SearchProfile] = {
    "deep": SearchProfile(SEARCH_INSTRUCTIONS, SEARCH_EFFORT, SEARCH_CONTEXT_SIZE,
                          SEARCH_MAX_OUTPUT_TOKENS, SEARCH_MAX_RETURN_CHARS),
    "basic": SearchProfile(BASIC_SEARCH_INSTRUCTIONS, BASIC_SEARCH_EFFORT,
                           BASIC_SEARCH_CONTEXT_SIZE, BASIC_SEARCH_MAX_OUTPUT_TOKENS,
                           BASIC_SEARCH_MAX_RETURN_CHARS),
}


def _profile(search_depth: str) -> SearchProfile:
    if search_depth not in SEARCH_PROFILES:
        raise ValueError(f"Unknown search_depth '{search_depth}' (deep or basic)")
    return SEARCH_PROFILES[search_depth]


def search_instructions_hash(search_depth: str = DEFAULT_SEARCH_DEPTH) -> str:
    """Short hash of the fixed search instructions for a depth (for provenance)."""
    return hashlib.sha256(_profile(search_depth).instructions.encode()).hexdigest()[:12]


def search_config(search_depth: str = DEFAULT_SEARCH_DEPTH) -> dict[str, Any]:
    """The web_search request settings recorded as provenance (`search_config`) for a depth."""
    if _profile(search_depth) is SEARCH_PROFILES["deep"]:
        return {**OPENAI_SEARCH_CONFIG, "search_depth": "deep"}
    p = SEARCH_PROFILES["basic"]
    return {
        **OPENAI_SEARCH_CONFIG,
        "search_depth": "basic",
        "tool": p.tool,
        "reasoning_effort": p.effort,
        "max_output_tokens": p.max_output_tokens,
        "max_return_chars": p.max_return_chars,
        "instructions_hash": search_instructions_hash("basic"),
    }


def fetch_instructions_hash() -> str:
    """Short hash of the fixed fetch instructions (for provenance)."""
    return hashlib.sha256(FETCH_INSTRUCTIONS.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class SearchPricing:
    """Search-model token prices, USD per million tokens."""

    input_per_mtok: float
    cached_input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float | None = None  # None: priced at the input rate

    @classmethod
    def from_meta(cls, alias: str, meta: Any) -> "SearchPricing":
        """Build from a pricing.registry.ModelMeta; cached falls back to the input price."""
        if meta is None or meta.input_price_per_mtok is None or meta.output_price_per_mtok is None:
            raise ValueError(
                f"Search model '{alias}' needs input/output prices in finretrieval_v2/harness/model_registry.yaml"
            )
        cached = meta.cache_read_price_per_mtok
        writes = meta.cache_write_price_per_mtok
        return cls(
            input_per_mtok=meta.input_price_per_mtok,
            cached_input_per_mtok=cached if cached is not None else meta.input_price_per_mtok,
            output_per_mtok=meta.output_price_per_mtok,
            cache_write_per_mtok=writes if writes is not None else meta.input_price_per_mtok,
        )


@dataclass
class SearchResult:
    """One parsed result entry and its character span in the search model's text."""

    title: str
    url: str
    excerpt: str
    start: int
    end: int

    def render(self, n: int) -> str:
        """Same layout as a Tavily result: [n] title / URL / excerpt on separate lines."""
        lines = [f"[{n}] {self.title}".rstrip(), self.url, self.excerpt]
        return "\n".join(line for line in lines if line)


_ENTRY_RE = re.compile(r"^[ \t]*\[(\d+)\][ \t]*", re.MULTILINE)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_SEPARATORS = " \t\r\n/|-–—:*"
_LEAD_LABEL_RE = re.compile(r"^(title|url|link|source|excerpt|quote|snippet)\s*:\s*", re.I)
_TRAIL_LABEL_RE = re.compile(r"\b(url|link|source)\s*:?\s*$", re.I)


_LEAD_SEPARATOR_RE = re.compile(r"^(?:[/–—]|-(?=\s)|:)\s*")
_PASSAGE_LABEL_RE = re.compile(r"^(excerpts?|quotes?|snippets?|passages?)\s*:\s*", re.I)


def _clean_passages(part: str) -> str:
    """Passages keep their text verbatim (tables, bullets): drop only a leading separator.

    A separator (" / ", " - ", ": ") only counts on the URL's own line; passages that start
    on the next line are left alone, so a leading "- " bullet or "|" table row survives.
    """
    same_line = not part.lstrip(" \t").startswith(("\n", "\r"))
    part = part.strip()
    if same_line:
        part = _LEAD_SEPARATOR_RE.sub("", part, count=1)
    return _PASSAGE_LABEL_RE.sub("", part, count=1).strip()


def _clean(part: str) -> str:
    part = part.strip(_SEPARATORS)
    part = _LEAD_LABEL_RE.sub("", part)
    part = _TRAIL_LABEL_RE.sub("", part)
    return part.strip(_SEPARATORS)


def _starts_source(text: str, marker: re.Match) -> bool:
    """A "[n]" line starts a source only if a URL follows on that line or the next one.

    Otherwise it's passage text, e.g. a "[1] Includes ..." footnote under a table. The next
    line only counts if it isn't itself an "[n]" line.
    """
    line_end = text.find("\n", marker.end())
    same_line = text[marker.end(): line_end if line_end != -1 else len(text)]
    if _URL_RE.search(same_line):
        return True
    if line_end == -1:
        return False
    next_end = text.find("\n", line_end + 1)
    next_line = text[line_end + 1: next_end if next_end != -1 else len(text)]
    return not _ENTRY_RE.match(next_line) and bool(_URL_RE.search(next_line))


def parse_results(text: str) -> list[SearchResult]:
    """Parse "[n] title / URL / passages" entries (newline or slash separated); at most 5.

    Passages run verbatim until the next "[n]" line that starts a source (see _starts_source),
    so footnote-style "[n]" lines stay inside the passage they belong to.
    """
    markers = [m for m in _ENTRY_RE.finditer(text) if _starts_source(text, m)]
    results = []
    for i, marker in enumerate(markers[:SEARCH_MAX_RESULTS]):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        body = text[marker.end():end]
        if link := _MD_LINK_RE.search(body):
            title, url = _clean(link.group(1)) or _clean(body[: link.start()]), link.group(2)
            rest = body[link.end():]
        elif match := _URL_RE.search(body):
            url = match.group(0).rstrip(".,;:")
            title = _clean(body[: match.start()])
            rest = body[match.start() + len(url):]
        else:
            url, title, rest = "", "", body
        results.append(
            SearchResult(
                title=title, url=url, excerpt=_clean_passages(rest), start=marker.start(), end=end
            )
        )
    return results


def _opened_urls(resp: Any) -> list[str]:
    """URLs the hosted tool opened (open_page / find_in_page actions)."""
    urls = []
    for item in resp.output or []:
        if getattr(item, "type", None) != "web_search_call":
            continue
        action = getattr(item, "action", None)
        if getattr(action, "type", None) in ("open_page", "find_in_page"):
            if url := getattr(action, "url", None):
                urls.append(url)
    return urls


def _action_types(resp: Any) -> list[str]:
    """Action type of each hosted web_search_call item (search / open_page / find_in_page)."""
    return [
        getattr(getattr(item, "action", None), "type", None) or "unknown"
        for item in resp.output or []
        if getattr(item, "type", None) == "web_search_call"
    ]


def _consulted_urls(resp: Any) -> list[str]:
    """URLs the hosted tool searched or opened (web_search_call actions)."""
    urls = []
    for item in resp.output or []:
        if getattr(item, "type", None) != "web_search_call":
            continue
        action = getattr(item, "action", None)
        if action is None:
            continue
        for source in getattr(action, "sources", None) or []:
            if url := getattr(source, "url", None):
                urls.append(url)
        if url := getattr(action, "url", None):  # open_page / find_in_page
            urls.append(url)
    return urls


def _message_text(resp: Any) -> tuple[str, list[tuple[int, int, str]]]:
    """Concatenated output_text and its url_citation spans (start, end, url) in that text."""
    texts: list[str] = []
    citations: list[tuple[int, int, str]] = []
    offset = 0
    for item in resp.output or []:
        if getattr(item, "type", None) != "message":
            continue
        for part in item.content or []:
            if getattr(part, "type", None) != "output_text":
                continue
            if texts:
                offset += 1  # the "\n" joining parts
            for ann in getattr(part, "annotations", None) or []:
                if getattr(ann, "type", None) == "url_citation":
                    citations.append((offset + ann.start_index, offset + ann.end_index, ann.url))
            texts.append(part.text or "")
            offset += len(part.text or "")
    return "\n".join(texts), citations


def _entry_tainted(
    entry: SearchResult, text: str, citations: list[tuple[int, int, str]]
) -> bool:
    """True if the entry's URL, any URL inside its text, or a citation within it is blocked."""
    if entry.url and is_blocked(entry.url):
        return True
    if has_blocked_content(text[entry.start:entry.end]):
        return True
    if any(is_blocked(m.group(0)) for m in _URL_RE.finditer(text[entry.start:entry.end])):
        return True
    return any(
        is_blocked(url) and start < entry.end and end > entry.start
        for start, end, url in citations
    )


def _join_capped(blocks: list[str], cap: int = SEARCH_MAX_RETURN_CHARS) -> str:
    """Join rendered sources, stopping at a source boundary before `cap` characters.

    A single source longer than the cap is left for the caller's hard cut.
    """
    parts: list[str] = []
    total = 0
    for i, block in enumerate(blocks):
        added = len(block) + (2 if parts else 0)
        # keep room for the marker, so the caller's hard cut never clips it
        if parts and total + added > cap - 100:
            omitted = len(blocks) - i
            return "\n\n".join(parts) + (
                f"\n\n[truncated at {cap:,} characters: "
                f"{omitted} more sources omitted]"
            )
        parts.append(block)
        total += added
    return "\n\n".join(parts)


class OpenAISearchBackend:
    """Serves web_search(query) and web_fetch(url), each as one fixed hosted-search request."""

    def __init__(
        self,
        model_id: str,
        pricing: SearchPricing,
        client: openai.AsyncOpenAI | None = None,
        search_depth: str = DEFAULT_SEARCH_DEPTH,
    ):
        """search_depth only changes web_search requests; fetch always uses the deep settings."""
        self.profile = _profile(search_depth)
        self.search_depth = search_depth
        self.model_id = model_id
        self.pricing = pricing
        self._owns_client = client is None
        self._client = client or openai.AsyncOpenAI(
            max_retries=OPENAI_SEARCH_MAX_RETRIES, timeout=OPENAI_SEARCH_TIMEOUT_S
        )

    def _cost(self, resp: Any, billed_actions: int) -> float:
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) or 0
        writes = getattr(details, "cache_write_tokens", None) or 0
        uncached = max((getattr(usage, "input_tokens", None) or 0) - cached - writes, 0)
        output = getattr(usage, "output_tokens", None) or 0
        p = self.pricing
        write_price = p.cache_write_per_mtok if p.cache_write_per_mtok is not None else (
            p.input_per_mtok)
        tokens = (
            uncached * p.input_per_mtok
            + cached * p.cached_input_per_mtok
            + writes * write_price
            + output * p.output_per_mtok
        ) / 1_000_000
        return tokens + billed_actions * OPENAI_WEB_SEARCH_USD_PER_CALL

    async def _request(
        self, instructions: str, text: str, label: str,
        profile: SearchProfile = SEARCH_PROFILES["deep"],
    ) -> Any:
        """One fixed hosted-search request: the response, or a ToolOutput error.

        Auth, quota and unknown-model failures raise ToolFatalError; any other API error
        that survived the SDK's retries comes back as a ToolOutput error for the model.
        """
        try:
            return await self._client.responses.create(
                model=self.model_id,
                instructions=instructions,
                input=text,
                tools=[profile.tool],
                reasoning={"effort": profile.effort},
                store=False,
                include=SEARCH_INCLUDE,
                max_output_tokens=profile.max_output_tokens,
            )
        except (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            # A malformed request is deterministic: every call would fail the same way and
            # silently turn the run into "no web" -- abort instead
            openai.BadRequestError,
            openai.UnprocessableEntityError,
        ) as e:
            raise ToolFatalError(f"openai_search_fatal: HTTP {e.status_code}: {e.message}") from e
        except openai.NotFoundError as e:  # unknown/unavailable search model: every call fails
            raise ToolFatalError(f"openai_search_fatal: HTTP 404: {e.message}") from e
        except openai.RateLimitError as e:
            if "insufficient_quota" in (e.code, getattr(e, "type", None)):
                raise ToolFatalError(f"openai_search_fatal: insufficient_quota: {e.message}") from e
            return ToolOutput(content=f"Error: {label} failed: {e.message}", is_error=True)
        except openai.APIError as e:  # survived the SDK's own retries
            return ToolOutput(
                content=f"Error: {label} failed: {type(e).__name__}: {e.message}",
                is_error=True,
            )

    def _usage(self, resp: Any, label: str) -> tuple[dict[str, Any], ToolOutput | None]:
        """(usage fields for ToolOutput, error output if the response didn't complete)."""
        types = _action_types(resp)
        actions = {t: types.count(t) for t in ACTION_TYPES}
        actions.update({t: types.count(t) for t in types if t not in ACTION_TYPES})
        cost = self._cost(resp, len(types))  # every web_search_call item (all action types)
        usage = {"cost_usd": cost, "hosted_search_calls": len(types), "hosted_actions": actions}
        if resp.status == "completed":
            return usage, None
        reason = getattr(resp.incomplete_details, "reason", None) if resp.incomplete_details else None
        detail = reason or getattr(resp.error, "message", None) or resp.status
        return usage, ToolOutput(
            content=f"Error: {label} failed: {resp.status}: {detail}", is_error=True, **usage
        )

    async def search(self, query: str) -> ToolOutput:
        """Run one search; auth/quota failures raise ToolFatalError, others are tool errors.

        A response with no hosted `search` action (answered from memory) is an error result.
        """
        query = query.strip()
        if not query:
            return ToolOutput(content="Error: 'query' is required", is_error=True)
        profile = self.profile
        resp = await self._request(profile.instructions, query, "web search", profile)
        if isinstance(resp, ToolOutput):
            return resp
        usage, failed = self._usage(resp, "web search")
        if failed:
            return failed
        if not usage["hosted_actions"]["search"]:
            # The search model answered from its own memory: never let that stand in for the web
            return ToolOutput(
                content="Error: search model returned no web results (no search performed)",
                is_error=True,
                flags=["search_no_call"],
                **usage,
            )

        text, citations = _message_text(resp)
        # Same policy as web_fetch: if a blocked page was opened or cited, it may have shaped
        # any passage, so the whole response is withheld
        if any(is_blocked(u) for u in _opened_urls(resp) + [u for _, _, u in citations]):
            return ToolOutput(
                content="No results.", contamination=True, flags=["withheld"], **usage
            )
        entries = parse_results(text)
        consulted = _consulted_urls(resp) + [url for _, _, url in citations]
        contamination = has_blocked_content(text) or any(
            is_blocked(u) for u in consulted + [e.url for e in entries if e.url]
        )

        flags: list[str] = []
        if entries:
            kept = [e for e in entries if not _entry_tainted(e, text, citations)]
            contamination = contamination or len(kept) < len(entries)
            content = _join_capped(
                [e.render(i) for i, e in enumerate(kept, 1)], profile.max_return_chars
            ) or "No results."
        elif contamination:
            # No [n] entries to drop individually and a blocked source is involved: the text
            # can't be cleaned, so withhold all of it rather than leak the blocked content
            content = "No results."
            flags = ["unparsed", "withheld"]
        else:
            content = text.strip() or "No results."
            flags = ["unparsed"] if text.strip() else []

        cap = profile.max_return_chars
        if len(content) > cap:  # unstructured text, or one huge source
            content = content[:cap] + f"\n\n[truncated at {cap:,} characters]"
        return ToolOutput(content=content, contamination=contamination, flags=flags, **usage)

    async def fetch(self, url: str, max_chars: int | None = FETCH_MAX_CHARS) -> ToolOutput:
        """Have the search model open `url` and return its text verbatim.

        The URL must be one absolute http(s) URL with no whitespace, and is checked against
        the blocklist, before any request. If any page the search model opened (including a
        redirect target) or cited is blocked, the content is withheld (error +
        contamination); a blocked URL that only appeared in a search's sources is ignored. If it never opened the requested
        URL but opened another page, the text is still returned but flagged fetch_mismatch;
        if it opened no page at all, it's an error ("could not open"). `FETCH_FAILED:
        <reason>` becomes an error result.
        """
        url = url.strip()
        if not is_valid_fetch_url(url):
            # The URL is the search model's whole input: anything beyond one clean http(s) URL
            # (spaces, newlines, other schemes) could smuggle instructions into it
            return ToolOutput(
                content="Error: 'url' must be a single absolute http(s) URL with no whitespace",
                is_error=True,
            )
        if is_blocked(url):
            return ToolOutput(content=f"Error: domain is blocked: {url}", is_error=True)
        resp = await self._request(FETCH_INSTRUCTIONS, url, "web fetch")
        if isinstance(resp, ToolOutput):
            return resp
        usage, failed = self._usage(resp, "web fetch")
        if failed:
            return failed

        text, citations = _message_text(resp)
        opened = _opened_urls(resp)
        # Only pages actually opened (incl. redirect targets) or cited can have supplied the
        # text; a blocked URL merely listed in a search's action.sources did not
        if any(is_blocked(u) for u in opened + [u for _, _, u in citations]):
            return ToolOutput(
                content="Error: page content withheld: a blocked domain was opened or cited",
                is_error=True,
                contamination=True,
                flags=["withheld"],
                **usage,
            )

        if not opened:
            # Nothing was opened, so any text is the search model's memory or a search snippet
            return ToolOutput(
                content=f"Error: could not open {url}",
                is_error=True,
                flags=["fetch_not_opened"],
                **usage,
            )

        text = text.strip()
        if text.startswith(FETCH_FAILED_PREFIX):
            reason = text.removeprefix(FETCH_FAILED_PREFIX).strip() or "no reason given"
            return ToolOutput(
                content=f"Error: could not fetch {url}: {reason}", is_error=True, **usage
            )

        wanted = normalize_url(url)
        mismatch = all(normalize_url(u) != wanted for u in opened)
        if max_chars is not None and len(text) > max_chars:
            # As the web_fetch fallback it returns the full text (max_chars=None), paged there
            text = text[:max_chars] + f"\n\n[truncated at {max_chars} characters]"
        return ToolOutput(
            content=text or "(empty page)",
            fetch_mismatch=mismatch,
            source_url=opened[0] if mismatch else None,
            **usage,
        )

    async def aclose(self) -> None:
        """Release client resources."""
        if self._owns_client:
            await self._client.close()
