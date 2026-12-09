"""Data types for chatbot response collection."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CollectionRequest(BaseModel):
    """Request to collect a chatbot response."""

    question: str = Field(description="Question to ask the chatbot")
    metadata: dict | None = Field(
        default=None, description="Optional metadata (ticker, category, etc.)"
    )


class CollectionResponse(BaseModel):
    """Response collected from a chatbot."""

    question: str = Field(description="Original question asked")
    response: str | None = Field(description="Chatbot's response text")
    timestamp: str = Field(description="ISO timestamp when response was collected")
    status: Literal["success", "error", "timeout", "model_error"] = Field(
        description="Collection status (model_error = the model failed; scored wrong, not retried)"
    )
    error_message: str | None = Field(default=None, description="Error message if failed")
    failure_type: str | None = Field(
        default=None,
        description="model_error only: max_turns | empty_answer | truncated | refusal | "
        "context_window",
    )
    screenshot_path: str | None = Field(
        default=None, description="Path to error screenshot if captured"
    )
    retry_count: int = Field(default=0, description="Number of retries attempted")
    duration_seconds: float = Field(description="Time taken to collect response")
    metadata: dict | None = Field(default=None, description="Optional metadata from request")

    @classmethod
    def create_success(
        cls,
        question: str,
        response: str,
        duration: float,
        retry_count: int = 0,
        metadata: dict | None = None,
    ) -> "CollectionResponse":
        """Create a successful collection response."""
        return cls(
            question=question,
            response=response,
            timestamp=datetime.now().isoformat(),
            status="success",
            duration_seconds=duration,
            retry_count=retry_count,
            metadata=metadata,
        )

    @classmethod
    def create_error(
        cls,
        question: str,
        error_message: str,
        duration: float,
        retry_count: int = 0,
        screenshot_path: str | None = None,
        metadata: dict | None = None,
    ) -> "CollectionResponse":
        """Create an error collection response."""
        return cls(
            question=question,
            response=None,
            timestamp=datetime.now().isoformat(),
            status="error",
            error_message=error_message,
            screenshot_path=screenshot_path,
            duration_seconds=duration,
            retry_count=retry_count,
            metadata=metadata,
        )

    @classmethod
    def create_model_error(
        cls,
        question: str,
        error_message: str,
        failure_type: str,
        duration: float,
        retry_count: int = 0,
        metadata: dict | None = None,
    ) -> "CollectionResponse":
        """Create a model-failure response (scored as wrong, never retried)."""
        return cls(
            question=question,
            response=None,
            timestamp=datetime.now().isoformat(),
            status="model_error",
            error_message=error_message,
            failure_type=failure_type,
            duration_seconds=duration,
            retry_count=retry_count,
            metadata=metadata,
        )

    @classmethod
    def create_timeout(
        cls,
        question: str,
        duration: float,
        retry_count: int = 0,
        screenshot_path: str | None = None,
        metadata: dict | None = None,
    ) -> "CollectionResponse":
        """Create a timeout collection response."""
        return cls(
            question=question,
            response=None,
            timestamp=datetime.now().isoformat(),
            status="timeout",
            error_message="Response timeout exceeded",
            screenshot_path=screenshot_path,
            duration_seconds=duration,
            retry_count=retry_count,
            metadata=metadata,
        )


# =============================================================================
# Agent Stats Types (for API collectors only)
# =============================================================================


class ToolCall(BaseModel):
    """Single tool invocation with full context."""

    # Identity
    id: str | None = Field(default=None, description="Tool use ID (for linking call→result)")
    name: str = Field(description="Tool name (e.g., 'WebSearch', 'mcp__daloopa__query')")

    # Timing
    timestamp: str = Field(description="ISO absolute timestamp when tool was called")
    start_ms: float = Field(description="Milliseconds since request started (relative)")
    duration_ms: float | None = Field(default=None, description="How long this tool call took")

    # Input/Output (full, no truncation)
    input: dict = Field(description="Arguments passed to tool")
    output: Any = Field(default=None, description="Full tool result (str, dict, list, etc.)")

    # Status
    is_error: bool = Field(default=False, description="Whether tool execution failed")
    error_message: str | None = Field(default=None, description="Error details if is_error=True")


class AgentStats(BaseModel):
    """Agent execution metrics for comparative analysis."""

    # Link to main response
    index: int = Field(description="Matches index in response.jsonl")

    # Token usage
    input_tokens: int = Field(description="Input tokens used")
    output_tokens: int = Field(description="Output tokens used")
    total_tokens: int = Field(description="Total tokens used")
    cost_usd: float | None = Field(
        default=None, description="Claude only (OpenAI doesn't expose per-request cost)"
    )

    # Execution summary
    num_llm_requests: int = Field(description="Number of LLM round-trips")
    total_duration_ms: float = Field(description="Wall-clock time for entire request")
    model: str | None = Field(default=None, description="Actual model used")
    web_search_tool: str | None = Field(
        default=None,
        description="Provider web-search tool id/version, e.g. 'anthropic:web_search_20250305' "
        "(None in stats written before this field existed)",
    )
    agent_cli_version: str | None = Field(
        default=None,
        description="Agent harness version when it fixes the tool version (Claude Code CLI)",
    )

    # Tool usage (full detail, unified list)
    tool_calls: list[ToolCall] = Field(default_factory=list)

    # Controlled harness only (None for native collectors)
    tool_cost_usd: float | None = Field(
        default=None, description="Third-party tool cost, e.g. Tavily credits (harness only)"
    )
    harness: dict | None = Field(
        default=None, description="Harness provenance: version, prompt hash, search config, arm"
    )

    # Derived properties (computed, not stored)
    @property
    def num_tool_calls(self) -> int:
        """Total number of tool calls."""
        return len(self.tool_calls)

    @property
    def num_tool_errors(self) -> int:
        """Number of failed tool calls."""
        return sum(1 for t in self.tool_calls if t.is_error)

    @property
    def tool_names(self) -> list[str]:
        """Unique tools used, in order of first use."""
        seen: list[str] = []
        for t in self.tool_calls:
            if t.name not in seen:
                seen.append(t.name)
        return seen

    @property
    def web_search_queries(self) -> list[str]:
        """Extract search queries from WebSearch calls."""
        return [
            t.input.get("query", "")
            for t in self.tool_calls
            if "search" in t.name.lower() or t.name == "WebSearch"
        ]

    @property
    def mcp_calls(self) -> list[ToolCall]:
        """Filter to Daloopa MCP tool calls."""
        return [t for t in self.tool_calls if t.name.startswith("mcp__")]

    @property
    def time_in_tools_ms(self) -> float:
        """Sum of all tool durations (may exceed wall-clock if parallel)."""
        return sum(t.duration_ms or 0 for t in self.tool_calls)

    @property
    def first_tool_name(self) -> str | None:
        """First tool called (indicates agent strategy)."""
        return self.tool_calls[0].name if self.tool_calls else None


@dataclass
class CollectionResult:
    """Result from a single collection attempt (internal use)."""

    response_text: str | None
    stats: AgentStats | None = None
