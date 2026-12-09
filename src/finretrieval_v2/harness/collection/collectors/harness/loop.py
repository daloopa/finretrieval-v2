"""HarnessCollector: one agent loop, one prompt and one tool set for every model."""

import asyncio
import contextvars
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ....llm_config import ModelProvider
from ...api_collector import APICollector
from ...errors import ModelFailureError
from ...mcp_config import check_mcp_env_vars, load_mcp_config
from ...types import AgentStats, CollectionResult, ToolCall
from .adapters import EFFORT, MAX_OUTPUT_TOKENS, ModelAdapter, find_model_config
from .cli_args import canonical_search_model, check_search_depth
from .prompt import (
    FINAL_TURN_MESSAGE,
    HARNESS_VERSION,
    MAX_TURNS,
    build_system_prompt,
    final_turn_message_hash,
    prompt_hash,
)
from .tools import TavilyClient, Tool, ToolFatalError, ToolOutput, build_web_tools
from .tools.fetch import DirectFetcher, fetch_config, set_document_cache
from .tools.mcp import MCP_OUTPUT_MAX_CHARS, McpUnavailableError, daloopa_mcp_tools
from .tools.openai_search import (
    ACTION_TYPES,
    DEFAULT_SEARCH_MODEL,
    SEARCH_PROFILES,
    OpenAISearchBackend,
    SearchPricing,
    fetch_instructions_hash,
    search_config,
    search_instructions_hash,
)
from .tools.web import (
    BLOCKED_DOMAINS,
    FETCH_MAX_CHARS,
    SEARCH_CONFIG,
    TAVILY_USD_PER_CREDIT,
)
from .types import PendingToolCall, ToolResult, Turn


def _sum_counts(counts: Any) -> dict[str, int]:
    """Sum per-key counts; always reports search / open_page / find_in_page."""
    total = dict.fromkeys(ACTION_TYPES, 0)
    for c in counts:
        for key, n in c.items():
            total[key] = total.get(key, 0) + n
    return total


# Marker adapters put in PendingToolCall.arguments when a call's arguments aren't a JSON object
INVALID_JSON_KEY = "_invalid_json"
INVALID_ARGS_PREVIEW_CHARS = 200


class LeakedCancellationError(RuntimeError):
    """A CancelledError escaped a tool or library although no timeout cancelled the question."""


def _externally_cancelled() -> bool:
    """True if someone (e.g. the response timeout) asked the current task to cancel."""
    current = asyncio.current_task()
    return current is not None and current.cancelling() > 0


def _root_cause(group: BaseExceptionGroup) -> BaseException:
    """First leaf exception in a (nested) group that isn't a cancellation."""
    for exc in group.exceptions:
        if isinstance(exc, BaseExceptionGroup):
            leaf = _root_cause(exc)
            if not isinstance(leaf, asyncio.CancelledError):
                return leaf
        elif not isinstance(exc, asyncio.CancelledError):
            return exc
    return group


class MaxTurnsError(ModelFailureError):
    """The model kept calling tools past the turn cap without a final answer."""

    failure_type = "max_turns"


class EmptyAnswerError(ModelFailureError):
    """The model's final turn had no text and no further tool calls."""

    failure_type = "empty_answer"


# Default env var per provider; a model's own ModelConfig.api_key_env overrides this.
_DEFAULT_PROVIDER_ENV_VARS: dict[ModelProvider, str] = {
    ModelProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
    ModelProvider.OPENAI: "OPENAI_API_KEY",
    ModelProvider.OPENROUTER: "OPENROUTER_API_KEY",
    ModelProvider.GOOGLE: "GOOGLE_API_KEY",
}


@dataclass
class _RunState:
    """Per-question accumulator for turns/records/outputs, threaded through the loop.

    Created fresh in _collect_once and passed down as a parameter rather than stored on
    self, because the concurrent workflow shares one HarnessCollector across questions.
    _run_loop appends into it as it goes, so a timeout (which reaches _collect_once as a
    CancelledError/TimeoutError, bypassing _run_loop's own except-Exception handler) can
    still build partial stats from whatever was captured before the cancellation.
    """

    request_start: float
    # Fixed once per question: the system prompt and provenance always agree on the date,
    # even when a question runs across midnight.
    prompt_date: date = field(default_factory=lambda: date.today())
    turns: list[Turn] = field(default_factory=list)
    records: list[ToolCall] = field(default_factory=list)
    outputs: list[ToolOutput] = field(default_factory=list)
    final_turn_nudge: bool = False  # the last allowed request carried FINAL_TURN_MESSAGE
    mcp_setup_attempts: int | None = None  # MCP arm: attempts to open the session
    # MCP arm: which server and tool list answered (recorded only; nothing else depends on them)
    mcp_server_name: str | None = None
    mcp_server_version: str | None = None
    mcp_tools_hash: str | None = None
    mcp_tool_count: int | None = None
    # web_fetch / find_in_page document cache: per QUESTION, never shared across questions
    documents: dict[str, Any] = field(default_factory=dict)


class HarnessCollector(APICollector):
    """Controlled-track collector: the model is the only variable."""

    def __init__(
        self,
        model: str = "opus-5.5",
        mcp_config_path: Path | None = None,
        disable_mcp: bool = False,
        max_retries: int = 0,
        response_timeout: int = 600,
        enable_reasoning: bool = True,  # accepted for CLI compatibility; effort is fixed
        verbose: bool = True,
        adapter_factory: Callable[[], ModelAdapter] | None = None,
        tools: list[Tool] | None = None,
        search_backend: str = "tavily",
        search_model: str = DEFAULT_SEARCH_MODEL,
        search_depth: str = "deep",
        search_client: Any = None,
        registry_path: Path | None = None,
        fetcher: DirectFetcher | None = None,
    ):
        """Initialize with a MODEL_REGISTRY alias or full model ID.

        search_backend: "tavily" (default) or "openai" (a fixed OpenAI search model serves
        both web_search and web_fetch; no Tavily). search_model is only used for "openai" and
        must be an OpenAI-provider alias; search_depth ("deep" default, or "basic": a cheap
        search-only proxy) is openai-only and changes web_search requests only; search_client / registry_path are injectable for
        tests (the registry supplies the search model's token prices).
        """
        super().__init__(
            max_retries=max_retries, response_timeout=response_timeout, verbose=verbose
        )
        self.alias, self.model_config = find_model_config(model)
        self.model = self.model_config.model_id
        self.mcp_config_path = mcp_config_path or Path(".mcp.json")
        self.disable_mcp = disable_mcp
        self._adapter_factory = adapter_factory
        self._injected_tools = tools
        self._web_tools: list[Tool] = []
        self._tavily: TavilyClient | None = None
        self._mcp_server_config: dict[str, Any] | None = None

        if search_backend not in ("tavily", "openai"):
            raise ValueError(f"Unknown search_backend '{search_backend}' (tavily or openai)")
        self.search_backend = search_backend
        check_search_depth(search_backend, search_depth)
        self.search_depth = search_depth
        self.search_model: str | None = None
        self.search_model_id: str | None = None
        if search_backend == "openai":
            self.search_model = canonical_search_model(search_backend, search_model)
            self.search_model_id = find_model_config(self.search_model)[1].model_id
        self._search_client = search_client
        self._registry_path = registry_path
        self._search: OpenAISearchBackend | None = None
        self._injected_fetcher = fetcher
        self._fetcher: DirectFetcher | None = None
        # web_fetch / find_in_page fallback when the direct fetch fails, per backend
        self._fetch_fallback = "openai_proxy" if search_backend == "openai" else "tavily_extract"

    @property
    def chatbot_name(self) -> str:
        """Identify this collector as 'harness' for output paths and logs."""
        return "harness"

    async def start(self) -> None:
        """Validate MCP config (if enabled), then build the web tools; MCP sessions are per question.

        The tavily backend needs TAVILY_API_KEY; the openai backend needs OPENAI_API_KEY and
        never touches Tavily (both web tools go through the fixed search model).
        """
        if not self.disable_mcp:
            servers = load_mcp_config(self.mcp_config_path).get("mcpServers", {})
            if "daloopa" not in servers:
                raise ValueError(f"No 'daloopa' server in {self.mcp_config_path} (use --no-mcp)")
            check_mcp_env_vars(servers["daloopa"])
            self._mcp_server_config = servers["daloopa"]

        if self._adapter_factory is None:
            from .adapters import create_adapter

            # Fail fast on a provider with no harness adapter (e.g. native Google) before the
            # key check below, which would otherwise report a misleading "key not set" for a
            # model that can never run here regardless of the key. create_adapter() always
            # raises NotImplementedError for GOOGLE, without constructing anything.
            if self.model_config.provider == ModelProvider.GOOGLE:
                create_adapter(self.model_config)

            # Real adapter will be constructed lazily below; fail fast if its key is missing
            # rather than mid-question. Skipped when a factory is injected (e.g. tests).
            var = self.model_config.api_key_env or _DEFAULT_PROVIDER_ENV_VARS[self.model_config.provider]
            if not os.environ.get(var):
                raise ValueError(f"Environment variable {var} is not set")

            # Build the real adapter once here (deliberately no try/except) so a genuine
            # construction error -- bad base_url, an SDK TypeError, an auth error the SDK
            # raises eagerly -- surfaces now, at start(), instead of being swallowed only to
            # fail every subsequent question.
            probe = create_adapter(self.model_config)
            await probe.aclose()

        if self._injected_tools is not None:
            self._web_tools = self._injected_tools
        elif self.search_backend == "openai":
            # web_search: the fixed OpenAI search model. web_fetch / find_in_page: our direct
            # fetcher, falling back to the same model's proxy fetch (full text, paged). No Tavily.
            backend = self._build_openai_search()
            self._fetcher = self._injected_fetcher or DirectFetcher()
            self._web_tools = build_web_tools(
                None,
                search=backend.search,
                fetch=lambda url: backend.fetch(url, max_chars=None),
                fetcher=self._fetcher,
            )
        else:
            api_key = os.environ.get("TAVILY_API_KEY")
            if not api_key:
                raise ValueError("Environment variable TAVILY_API_KEY is not set")
            self._tavily = TavilyClient(api_key)
            # web_fetch / find_in_page: direct fetcher, falling back to Tavily extract
            self._fetcher = self._injected_fetcher or DirectFetcher()
            self._web_tools = build_web_tools(self._tavily, fetcher=self._fetcher)

        if self._adapter_factory is None:
            self._adapter_factory = lambda: create_adapter(self.model_config)
        arm = "webonly" if self.disable_mcp else "mcp"
        search = ("tavily" if self.search_backend == "tavily"
                  else f"openai ({self.search_model}, {self.search_depth})")
        print(
            f"Harness collector ready (model: {self.alias} -> {self.model}, arm: {arm}, "
            f"search: {search})"
        )

    def _build_openai_search(self) -> OpenAISearchBackend:
        """Check the key and search-model pricing, then build the OpenAI search backend."""
        if self._search_client is None and not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "Environment variable OPENAI_API_KEY is not set (needed by --search-backend openai)"
            )
        from ....pricing.registry import DEFAULT_REGISTRY_PATH, load_registry

        path = self._registry_path or DEFAULT_REGISTRY_PATH
        try:
            registry = load_registry(path)
        except FileNotFoundError as err:
            raise ValueError(f"Model registry not found at {path} (search-model pricing)") from err
        pricing = SearchPricing.from_meta(self.search_model, registry.get(self.search_model))
        self._search = OpenAISearchBackend(
            self.search_model_id, pricing, client=self._search_client,
            search_depth=self.search_depth,
        )
        return self._search

    async def stop(self) -> None:
        """Close the Tavily, OpenAI search and direct-fetch clients, if they were created."""
        if self._fetcher:
            if self._fetcher is not self._injected_fetcher:
                await self._fetcher.aclose()
            self._fetcher = None
        if self._tavily:
            await self._tavily.aclose()
            self._tavily = None
        if self._search:
            await self._search.aclose()
            self._search = None

    async def _collect_once(self, question: str) -> CollectionResult:
        """Run one question through the harness loop within the response timeout."""
        state = _RunState(request_start=time.perf_counter())
        try:
            return await asyncio.wait_for(self._run(question, state), timeout=self.response_timeout)
        except TimeoutError as err:
            timeout_err = TimeoutError("Harness response timeout exceeded")
            if state.turns:
                # A timeout reaches us as CancelledError (a BaseException), so _run_loop's own
                # except-Exception handler never ran -- attach partial stats here instead.
                timeout_err.stats = self._build_stats(state)
            raise timeout_err from err

    async def _run(self, question: str, state: "_RunState") -> CollectionResult:
        """Dispatch to the mcp or web-only arm, in a child task on both arms.

        A tool, a library or anyio's cancel-scope teardown can leak a CancelledError out of
        the child task even when nothing asked *this* task to cancel. A genuine
        response-timeout cancellation, by contrast, is requested directly on this task (by
        asyncio.wait_for in _collect_once) and cascades down into the child task -- so
        cancelling() > 0 here means a real external cancellation (re-raised, becomes a
        timeout), and cancelling() == 0 means the child cancelled itself (an error row).
        """
        if self.disable_mcp:
            coro = self._run_loop(question, self._web_tools, state)
        elif self._mcp_server_config is None:
            raise RuntimeError("start() not called")
        else:
            coro = self._run_with_mcp(question, state)

        # The shared web tools find this question's document cache through a context variable:
        # bind it in a fresh copy of the context, so concurrent questions never share one.
        ctx = contextvars.copy_context()
        ctx.run(set_document_cache, state.documents)
        task = asyncio.create_task(coro, context=ctx)
        try:
            return await task
        except asyncio.CancelledError:
            if _externally_cancelled():
                raise
            err: Exception = (
                LeakedCancellationError(
                    "cancelled: a tool or library raised CancelledError mid-question"
                )
                if self.disable_mcp
                else McpUnavailableError("mcp_unavailable: MCP session aborted")
            )
            raise self._with_partial_stats(err, state) from None

    def _with_partial_stats(self, err: Exception, state: "_RunState") -> Exception:
        """Attach stats for whatever ran before a failure that bypassed _run_loop's handler."""
        if state.turns and getattr(err, "stats", None) is None:
            err.stats = self._build_stats(state)
        return err

    async def _run_with_mcp(self, question: str, state: "_RunState") -> CollectionResult:
        """Open one MCP session for this question and run the loop with its tools added.

        mcp's streamable_http_client and ClientSession hold anyio task groups with live
        child tasks, so an exception raised by the loop comes back out of the `async with`
        wrapped in an ExceptionGroup. Re-raise the loop's own exception unwrapped, so
        ModelFailureError (model_error, never retried) and the partial stats it carries
        survive the MCP arm exactly as on the web-only arm.

        If the transport dies mid-question instead, the loop is cancelled and the group
        carries the transport's error: that becomes `mcp_unavailable: <root cause>`. If the
        session's own cancel scope swallows the loop's cancellation, the `async with` exits
        without a result: that is `mcp_unavailable` too, never an implicit None. Both keep
        partial stats. A real response timeout still propagates as a cancellation.
        """
        body_exc: BaseException | None = None
        try:
            async with daloopa_mcp_tools(self._mcp_server_config) as mcp_tools:
                state.mcp_setup_attempts = getattr(mcp_tools, "setup_attempts", 1)
                state.mcp_server_name = getattr(mcp_tools, "server_name", None)
                state.mcp_server_version = getattr(mcp_tools, "server_version", None)
                state.mcp_tools_hash = getattr(mcp_tools, "tools_hash", None)
                state.mcp_tool_count = getattr(mcp_tools, "tool_count", None)
                try:
                    return await self._run_loop(question, self._web_tools + mcp_tools, state)
                except Exception as e:
                    body_exc = e
                    raise
        except BaseExceptionGroup as eg:
            if body_exc is not None:
                raise body_exc from None
            if _externally_cancelled():
                raise
            root = _root_cause(eg)
            err = McpUnavailableError(f"mcp_unavailable: {type(root).__name__}: {root}")
            raise self._with_partial_stats(err, state) from eg
        # Only reached when the session's cancel scope swallowed the loop's cancellation
        if _externally_cancelled():
            raise asyncio.CancelledError()
        err = McpUnavailableError("mcp_unavailable: MCP session cancelled mid-question")
        raise self._with_partial_stats(err, state)

    async def _run_loop(
        self, question: str, tools: list[Tool], state: "_RunState"
    ) -> CollectionResult:
        names = [t.name for t in tools]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate tool names: {', '.join(dupes)}")

        by_name = {t.name: t for t in tools}
        adapter = self._adapter_factory()
        try:
            turn = await adapter.start(
                build_system_prompt(state.prompt_date), question, [t.spec for t in tools]
            )
            state.turns.append(turn)
            while turn.tool_calls:
                if len(state.turns) >= MAX_TURNS:
                    raise MaxTurnsError(
                        f"max_turns: no final answer after {MAX_TURNS} model turns"
                    )
                try:
                    async with asyncio.TaskGroup() as tg:
                        tasks = [
                            tg.create_task(self._execute(by_name, call, state.request_start))
                            for call in turn.tool_calls
                        ]
                except* ToolFatalError as eg:
                    # Backend unusable (auth/credits): fail the question. TaskGroup has already
                    # cancelled any still-running sibling tool calls.
                    raise eg.exceptions[0] from None
                executed = [t.result() for t in tasks]
                state.records.extend(record for _, record, _ in executed)
                state.outputs.extend(output for _, _, output in executed)
                results = [result for result, _, _ in executed]
                if len(state.turns) == MAX_TURNS - 1:
                    # The next request is the last one allowed: send the results with one
                    # fixed instruction and tool calls disabled, identically for every model.
                    # Tool calls or no text after this are still max_turns / empty_answer.
                    state.final_turn_nudge = True
                    turn = await adapter.send(results, final_instruction=FINAL_TURN_MESSAGE)
                else:
                    turn = await adapter.send(results)
                state.turns.append(turn)

            if not turn.text:
                raise EmptyAnswerError("empty_answer: final turn had no text")

            return CollectionResult(
                response_text=turn.text,
                stats=self._build_stats(state),
            )
        except Exception as e:
            # A refusal/truncation error carries the turn the adapter already built (tokens,
            # cost, stop_reason) -- fold it in before it's otherwise lost.
            if (t := getattr(e, "turn", None)) is not None:
                state.turns.append(t)
            # Attach whatever we captured so far, so a failed question (max-turns, a fatal tool
            # error, an adapter error) still yields tool/token/cost provenance for analysis.
            e.stats = self._build_stats(state)
            raise
        finally:
            close = getattr(adapter, "aclose", None)
            if close:
                await close()

    async def _execute(
        self, by_name: dict[str, Tool], call: PendingToolCall, request_start: float
    ) -> tuple[ToolResult, ToolCall, ToolOutput]:
        """Run one tool call; any failure becomes an error result for the model."""
        wall_started = time.time()
        perf_started = time.perf_counter()
        tool = by_name.get(call.name)
        if tool is None:
            output = ToolOutput(content=f"Error: unknown tool '{call.name}'", is_error=True)
        elif INVALID_JSON_KEY in call.arguments:
            # Adapters mark undecodable arguments; don't run the tool on them
            raw = str(call.arguments[INVALID_JSON_KEY])[:INVALID_ARGS_PREVIEW_CHARS]
            output = ToolOutput(
                content=f"Error: tool arguments were not valid JSON: {raw}", is_error=True
            )
        else:
            try:
                output = await tool.run(call.arguments)
            except ToolFatalError:
                raise  # backend unusable (auth/credits): fail the question, don't tell the model
            except Exception as e:
                output = ToolOutput(content=f"Error: {type(e).__name__}: {e}", is_error=True)
        if output.is_error and not output.content.startswith("Error:"):
            # Only the Anthropic API carries an is_error flag; OpenAI/OpenRouter see content
            # alone. Mark every error result in-band (e.g. MCP isError results) so all
            # providers receive the same signal.
            output = output.model_copy(update={"content": f"Error: {output.content}"})
        record = ToolCall(
            id=call.call_id,
            name=tool.stats_name if tool else call.name,
            timestamp=datetime.fromtimestamp(wall_started).isoformat(),
            start_ms=(perf_started - request_start) * 1000,
            duration_ms=(time.perf_counter() - perf_started) * 1000,
            input=call.arguments,
            output=output.content,
            is_error=output.is_error,
            error_message=output.content if output.is_error else None,
        )
        result = ToolResult(
            call_id=call.call_id, name=call.name, content=output.content, is_error=output.is_error
        )
        return result, record, output

    def _merge_attempt_stats(
        self,
        stats: AgentStats | None,
        prior: list[tuple[str, str | None, AgentStats | None]],
    ) -> AgentStats | None:
        """Record each failed in-collector attempt (retried within --max-retries) on the final
        stats row, so the cost of every paid attempt is counted."""
        if stats is None and any(s is not None for _, _, s in prior):
            # The final attempt left no stats (e.g. MCP setup failed before any turn): write
            # a zero-usage row anyway, so the earlier PAID attempts it carries are counted
            stats = self._build_stats(_RunState(request_start=time.perf_counter()))
        if stats is None or stats.harness is None:
            return stats

        def summary(status: str, failure_type: str | None, s: AgentStats | None) -> dict:
            harness = (s.harness or {}) if s else {}
            return {
                "status": status,
                "failure_type": failure_type,
                "input_tokens": s.input_tokens if s else 0,
                "output_tokens": s.output_tokens if s else 0,
                "cached_input_tokens": harness.get("cached_input_tokens", 0),
                "cache_write_input_tokens": harness.get("cache_write_input_tokens", 0),
                "cost_usd": s.cost_usd if s else None,
                "tool_cost_usd": (s.tool_cost_usd or 0.0) if s else 0.0,
                "num_llm_requests": s.num_llm_requests if s else 0,
                "has_stats": s is not None,
            }

        stats.harness["prior_attempts"] = [summary(*attempt) for attempt in prior]
        return stats

    def _fetch_provenance(self, records: list[ToolCall], outputs: list[ToolOutput]) -> dict:
        """fetch_config plus how each web_fetch / find_in_page call was served."""
        fetches = [(r, o) for r, o in zip(records, outputs, strict=True) if o.fetch_path]
        fresh = [o for _, o in fetches if not o.fetch_cached]
        return {
            "fetch_backend": "direct",
            "fetch_config": fetch_config(self._fetch_fallback),
            "fetch_direct": sum(o.fetch_path == "direct" and not o.is_error for o in fresh),
            "fetch_fallback": sum(o.fetch_path != "direct" and not o.is_error for o in fresh),
            "fetch_failed": sum(o.is_error for o in fresh),
            "fetch_cache_hits": sum(o.fetch_cached for _, o in fetches),
            "fetch_paths": {r.id: o.fetch_path for r, o in fetches},
        }

    def _build_stats(self, state: "_RunState") -> AgentStats:
        turns, records, outputs, request_start = (
            state.turns,
            state.records,
            state.outputs,
            state.request_start,
        )
        # TurnUsage buckets are disjoint: input = uncached only, plus cache reads/writes
        input_tokens = sum(t.usage.input_tokens for t in turns)
        output_tokens = sum(t.usage.output_tokens for t in turns)
        cached_input_tokens = sum(t.usage.cached_input_tokens for t in turns)
        cache_write_input_tokens = sum(t.usage.cache_write_input_tokens for t in turns)
        cost_reported_turns = sum(1 for t in turns if t.usage.cost_usd is not None)
        cost_usd = (
            sum(t.usage.cost_usd for t in turns)
            if turns and cost_reported_turns == len(turns)
            else None
        )
        credits = sum(o.credits for o in outputs)
        direct_tool_cost = sum(o.cost_usd for o in outputs)  # e.g. OpenAI search backend
        search_provenance: dict[str, Any] = {
            "search_backend": self.search_backend,
            "search_config": SEARCH_CONFIG,
        }
        if self.search_backend == "openai":
            # records and outputs are appended pairwise, so zip attributes each output to its tool
            by_tool = list(zip(records, outputs, strict=True))
            fetch_tools = ("web_fetch", "find_in_page")
            mismatch_ids = [r.id for r, o in by_tool if r.name in fetch_tools and o.fetch_mismatch]
            search_provenance = {
                "search_backend": "openai",
                "search_model": self.search_model,
                "search_model_id": self.search_model_id,
                "search_depth": self.search_depth,
                "search_effort": SEARCH_PROFILES[self.search_depth].effort,
                "search_instructions_hash": search_instructions_hash(self.search_depth),
                "fetch_instructions_hash": fetch_instructions_hash(),
                "openai_search_calls": sum(
                    o.hosted_search_calls for r, o in by_tool if r.name == "web_search"
                ),
                "openai_fetch_calls": sum(
                    o.hosted_search_calls for r, o in by_tool if r.name in fetch_tools
                ),
                "openai_fetch_mismatches": len(mismatch_ids),
                "fetch_mismatch_call_ids": mismatch_ids,
                "openai_search_no_call": sum("search_no_call" in o.flags for o in outputs),
                "openai_fetch_not_opened": sum("fetch_not_opened" in o.flags for o in outputs),
                "openai_withheld": sum("withheld" in o.flags for o in outputs),
                "openai_search_unparsed": sum("unparsed" in o.flags for o in outputs),
                "openai_hosted_actions": _sum_counts(o.hosted_actions for o in outputs),
                "search_config": search_config(self.search_depth),
            }
        return AgentStats(
            index=0,  # set by workflow
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=(
                input_tokens + cached_input_tokens + cache_write_input_tokens + output_tokens
            ),
            cost_usd=cost_usd,
            num_llm_requests=len(turns),
            total_duration_ms=(time.perf_counter() - request_start) * 1000,
            model=self.model,
            tool_calls=records,
            tool_cost_usd=round(credits * TAVILY_USD_PER_CREDIT + direct_tool_cost, 6),
            harness={
                "version": HARNESS_VERSION,
                "system_prompt_hash": prompt_hash(),
                "model_alias": self.alias,
                "arm": "webonly" if self.disable_mcp else "mcp",
                "reasoning_effort": EFFORT,
                "max_turns": MAX_TURNS,
                "final_turn_nudge": state.final_turn_nudge,
                "final_turn_message_hash": final_turn_message_hash(),
                "mcp_setup_attempts": state.mcp_setup_attempts,
                "mcp_server_name": state.mcp_server_name,
                "mcp_server_version": state.mcp_server_version,
                "mcp_tools_hash": state.mcp_tools_hash,
                "mcp_tool_count": state.mcp_tool_count,
                "prior_attempts": [],  # filled by _merge_attempt_stats after in-collector retries
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "response_timeout_s": self.response_timeout,
                "prompt_date": state.prompt_date.isoformat(),
                **search_provenance,
                "fetch_max_chars": FETCH_MAX_CHARS,
                **self._fetch_provenance(records, outputs),
                "mcp_output_max_chars": MCP_OUTPUT_MAX_CHARS,
                "blocked_domains": list(BLOCKED_DOMAINS),
                "tavily_credits": credits,
                "tool_errors": sum(1 for r in records if r.is_error),
                "cost_reported_turns": cost_reported_turns,
                "cached_input_tokens": cached_input_tokens,
                "cache_write_input_tokens": cache_write_input_tokens,
                "contamination": any(o.contamination for o in outputs),
                "served_by": sorted({t.served_by for t in turns if t.served_by}),
                "stop_reasons": [t.stop_reason for t in state.turns],
            },
        )
