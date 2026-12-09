"""web_search / web_fetch backed by Tavily, identical for every model."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from .fetch import FETCH_PAGE_CHARS, DirectFetcher, FallbackFetch, build_fetch_tools
from .registry import Tool, ToolFatalError, ToolOutput
from .urls import BLOCKED_DOMAINS, has_blocked_content, is_blocked  # noqa: F401  (re-exported)

TAVILY_BASE_URL = "https://api.tavily.com"
# Pay-as-you-go list price per API credit (verify against tavily.com/pricing before reporting)
TAVILY_USD_PER_CREDIT = 0.008

SEARCH_CONFIG: dict[str, Any] = {"search_depth": "basic", "max_results": 5}
FETCH_MAX_CHARS = FETCH_PAGE_CHARS  # web_fetch page size (provenance: fetch_max_chars)

# Tavily statuses that mean the backend is unusable for the rest of the run (bad key,
# exhausted plan) rather than a per-request failure -- abort instead of degrading silently.
_FATAL_STATUS_CODES = {401, 403, 432, 433}

# Transient failures (429, 5xx, transport errors) are retried: 3 attempts total, sleeping
# 1s then 2s (plus up to 0.25s jitter), or the server's Retry-After capped at 10s.
TAVILY_MAX_ATTEMPTS = 3
TAVILY_BACKOFF_S: tuple[float, ...] = (1.0, 2.0)
TAVILY_JITTER_S = 0.25
TAVILY_RETRY_AFTER_CAP_S = 10.0


def _is_transient(status: int) -> bool:
    return status == 429 or status >= 500


def _retry_after_s(response: httpx.Response) -> float | None:
    """Retry-After in seconds (numeric form only), or None if absent/unparsable."""
    try:
        value = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


class TavilyClient:
    """Minimal async client for Tavily's /search and /extract endpoints."""

    def __init__(
        self,
        api_key: str,
        http_client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ):
        self._http = http_client or httpx.AsyncClient(base_url=TAVILY_BASE_URL, timeout=60.0)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._sleep = sleep  # injectable so tests don't actually wait

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST JSON and return the decoded response (raises on HTTP errors).

        Auth/credit-exhaustion statuses raise ToolFatalError immediately: they mean every
        subsequent call will fail the same way, so the question should abort rather than
        have the model silently receive tool-error results for the rest of the run.
        HTTP 429/5xx and transport errors are retried (TAVILY_MAX_ATTEMPTS total) before
        the last error is raised (the loop then reports it to the model as a tool error).
        """
        for attempt in range(1, TAVILY_MAX_ATTEMPTS + 1):
            last = attempt == TAVILY_MAX_ATTEMPTS
            try:
                response = await self._http.post(path, json=body, headers=self._headers)
            except httpx.TransportError:
                if last:
                    raise
                await self._sleep(self._backoff(attempt, None))
                continue
            if response.status_code in _FATAL_STATUS_CODES:
                raise ToolFatalError(
                    f"tavily_fatal: HTTP {response.status_code}: {response.text[:200]}"
                )
            if _is_transient(response.status_code) and not last:
                await self._sleep(self._backoff(attempt, response))
                continue
            response.raise_for_status()
            return response.json()
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _backoff(attempt: int, response: httpx.Response | None) -> float:
        """Seconds to wait before retry `attempt + 1`: Retry-After if given, else exponential."""
        retry_after = _retry_after_s(response) if response is not None else None
        if retry_after is not None:
            return min(retry_after, TAVILY_RETRY_AFTER_CAP_S)
        base = TAVILY_BACKOFF_S[min(attempt, len(TAVILY_BACKOFF_S)) - 1]
        return min(base + random.uniform(0, TAVILY_JITTER_S), TAVILY_RETRY_AFTER_CAP_S)

    async def aclose(self) -> None:
        await self._http.aclose()


def _credits(data: dict[str, Any]) -> float:
    return float((data.get("usage") or {}).get("credits") or 0)


def tavily_extract(client: TavilyClient) -> FallbackFetch:
    """web_fetch fallback on the tavily backend: Tavily /extract, FULL text (paged by the tool)."""

    async def extract(url: str) -> ToolOutput:
        data = await client.post(
            "/extract",
            {"urls": [url], "extract_depth": "basic", "format": "markdown", "include_usage": True},
        )
        results = data.get("results") or []
        if not results:
            failed = data.get("failed_results") or [{}]
            reason = failed[0].get("error") or "no content returned"
            return ToolOutput(
                content=f"Error: could not fetch {url}: {reason}",
                is_error=True,
                credits=_credits(data),
            )
        final_url = results[0].get("url") or url
        if is_blocked(final_url):
            return ToolOutput(
                content="Error: page redirected to a blocked domain",
                is_error=True,
                contamination=True,
                credits=_credits(data),
                flags=["withheld"],
            )
        text = results[0].get("raw_content") or ""
        return ToolOutput(content=text or "(empty page)", credits=_credits(data))

    return extract


def build_web_tools(
    client: TavilyClient | None,
    search: Callable[[str], Awaitable[ToolOutput]] | None = None,
    fetch: FallbackFetch | None = None,
    fetcher: DirectFetcher | None = None,
) -> list[Tool]:
    """Build web_search, web_fetch and find_in_page: the same three tools on every backend.

    `search` swaps the engine behind web_search (the OpenAI backend); without it, Tavily.
    web_fetch / find_in_page use the direct `fetcher` (paged, cached per question) and fall
    back to `fetch` (the OpenAI proxy) or, without it, Tavily extract. The tool schemas the
    model sees are identical either way; URL validation and the blocklist always run first.
    """
    if client is None and search is None:
        raise ValueError("build_web_tools needs a Tavily client unless search is given")
    fallback = fetch if fetch is not None else (tavily_extract(client) if client else None)
    if fallback is None and fetcher is None:
        raise ValueError("web_fetch needs a direct fetcher, a fetch fallback or a Tavily client")
    fallback_path = "proxy" if fetch is not None else "tavily"

    async def web_search(args: dict[str, Any]) -> ToolOutput:
        query = str(args.get("query", "")).strip()
        if not query:
            return ToolOutput(content="Error: 'query' is required", is_error=True)
        if search is not None:
            return await search(query)
        data = await client.post(
            "/search",
            {
                "query": query,
                **SEARCH_CONFIG,
                "exclude_domains": list(BLOCKED_DOMAINS),
                "include_usage": True,
            },
        )
        results = data.get("results") or []
        kept = [
            r for r in results
            if not is_blocked(r.get("url") or "")
            and not has_blocked_content(f"{r.get('title', '')} {r.get('content', '')}")
        ]
        blocks = [
            f"[{i}] {r.get('title', '')}\n{r.get('url', '')}\n{r.get('content', '')}"
            for i, r in enumerate(kept, 1)
        ]
        return ToolOutput(
            content="\n\n".join(blocks) or "No results.",
            credits=_credits(data),
            contamination=len(kept) < len(results),
        )

    return [
        Tool(
            name="web_search",
            description=(
                "Search the web. Returns up to 5 results, each with a title, URL and text snippet."
            ),
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
            run=web_search,
        ),
        *build_fetch_tools(fetcher, fallback, fallback_path),
    ]
