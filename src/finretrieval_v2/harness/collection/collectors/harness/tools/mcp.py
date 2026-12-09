"""Expose the Daloopa MCP server's tools as harness function tools."""

import asyncio
import hashlib
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from ....mcp_config import expand_headers
from .registry import Tool, ToolOutput

MCP_CALL_TIMEOUT_S = 120
MCP_SETUP_TIMEOUT_S = 30
# Session-setup retries (before any model call): 3 attempts, 1s then 2s + up to 0.25s jitter
MCP_SETUP_MAX_ATTEMPTS = 3
MCP_SETUP_BACKOFF_S: tuple[float, ...] = (1.0, 2.0)
MCP_SETUP_JITTER_S = 0.25
# Cap on one MCP result sent to the model (same marker style as web_fetch's cap), so a
# huge fundamentals/document dump cannot blow the context window for some models only.
MCP_OUTPUT_MAX_CHARS = 50_000


class McpUnavailableError(RuntimeError):
    """The Daloopa MCP session could not be opened (server down, bad token)."""


def wrap_mcp_tool(session: Any, mcp_tool: Any, call_timeout: float = MCP_CALL_TIMEOUT_S) -> Tool:
    """Wrap one MCP tool; the model sees the bare name, stats get mcp__daloopa__<name>."""

    async def run(args: dict[str, Any]) -> ToolOutput:
        result = await asyncio.wait_for(
            session.call_tool(mcp_tool.name, args), timeout=call_timeout
        )
        parts = [
            c.text if getattr(c, "type", None) == "text" else json.dumps(c.model_dump(mode="json"))
            for c in result.content
        ]
        text = "\n".join(parts)
        if len(text) > MCP_OUTPUT_MAX_CHARS:
            text = (
                text[:MCP_OUTPUT_MAX_CHARS]
                + f"\n\n[truncated at {MCP_OUTPUT_MAX_CHARS} characters]"
            )
        return ToolOutput(content=text, is_error=bool(result.isError))

    return Tool(
        name=mcp_tool.name,
        description=mcp_tool.description or "",
        parameters=mcp_tool.inputSchema,
        run=run,
        record_name=f"mcp__daloopa__{mcp_tool.name}",
    )


class McpToolList(list):
    """The session's tools, plus how many setup attempts it took to open and which server and
    tool list answered (for provenance)."""

    setup_attempts: int = 1
    server_name: str | None = None
    server_version: str | None = None
    tools_hash: str | None = None
    tool_count: int | None = None
    tools_snapshot: list[dict] | None = None


# The tool fields the model sees or that shape its calls; order-free (sorted by name).
FINGERPRINT_FIELDS = ("name", "title", "description", "inputSchema", "outputSchema", "annotations")


def _jsonable(x: Any) -> Any:
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json", exclude_none=True)
    return x


def tool_list_fingerprint(tools: Any) -> tuple[str, list[dict]]:
    """(16-hex SHA-256, snapshot) of the server's tool list: every tool's name, title,
    description, input and output schemas and annotations, sorted by name. Equal hashes
    mean the model saw identical tools; any rewording or schema change changes the hash."""
    snapshot = sorted(
        ({f: _jsonable(getattr(t, f, None)) for f in FINGERPRINT_FIELDS} for t in tools),
        key=lambda d: str(d.get("name")),
    )
    blob = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16], snapshot


def _setup_backoff(attempt: int) -> float:
    """Seconds before setup attempt `attempt + 1`: 1s then 2s, plus up to 0.25s jitter."""
    base = MCP_SETUP_BACKOFF_S[min(attempt, len(MCP_SETUP_BACKOFF_S)) - 1]
    return base + random.uniform(0, MCP_SETUP_JITTER_S)


@asynccontextmanager
async def daloopa_mcp_tools(
    server_config: dict[str, Any],
    sleep: Callable[[float], Awaitable[Any]] | None = asyncio.sleep,
) -> AsyncIterator[McpToolList]:
    """Open one MCP session (per question) and yield its tools.

    Session SETUP is retried (MCP_SETUP_MAX_ATTEMPTS total, backoff 1s then 2s + jitter):
    the Daloopa server intermittently refuses connections (empty httpx.ConnectError) even
    at low load. Setup runs before any model call, so a retry can't favor one model. Once
    setup has completed (`entered`), nothing is ever retried: a failure mid-question is
    re-raised unchanged. `sleep` is injectable for tests (None: don't wait).

    A connection failure during setup (e.g. the server is unreachable) can surface as an
    ``ExceptionGroup`` raised from ``AsyncExitStack.__aexit__`` -- via the anyio task group
    inside ``streamable_http_client`` -- rather than directly from the awaited setup calls.
    So the whole ``async with AsyncExitStack()`` block (not just the setup calls) is wrapped
    in the try, and ``entered`` distinguishes "setup never completed" (-> retry, then
    McpUnavailableError) from "setup succeeded, something failed later" (-> re-raised
    unchanged, e.g. an exception raised by the caller's own `async with` body).
    """
    if server_config.get("type") != "http":
        raise ValueError("Only HTTP-based MCP servers are supported")
    for attempt in range(1, MCP_SETUP_MAX_ATTEMPTS + 1):
        entered = False
        try:
            async with AsyncExitStack() as stack:
                http = await stack.enter_async_context(
                    httpx.AsyncClient(
                        headers=expand_headers(server_config.get("headers", {})),
                        timeout=httpx.Timeout(server_config.get("timeout", 30), read=300),
                    )
                )
                read, write, _ = await stack.enter_async_context(
                    streamable_http_client(server_config["url"], http_client=http)
                )
                session = await stack.enter_async_context(ClientSession(read, write))
                async with asyncio.timeout(MCP_SETUP_TIMEOUT_S):
                    init = await session.initialize()
                    listed = await session.list_tools()
                entered = True
                tools = McpToolList(wrap_mcp_tool(session, t) for t in listed.tools)
                tools.setup_attempts = attempt
                info = getattr(init, "serverInfo", None)
                tools.server_name = getattr(info, "name", None)
                tools.server_version = getattr(info, "version", None)
                tools.tools_hash, tools.tools_snapshot = tool_list_fingerprint(listed.tools)
                tools.tool_count = len(listed.tools)
                yield tools
                return
        except Exception as e:
            if entered:
                raise
            if attempt == MCP_SETUP_MAX_ATTEMPTS:
                raise McpUnavailableError(
                    f"mcp_unavailable: {type(e).__name__}: {e} "
                    f"(after {MCP_SETUP_MAX_ATTEMPTS} setup attempts)"
                ) from e
            if sleep is not None:
                await sleep(_setup_backoff(attempt))
