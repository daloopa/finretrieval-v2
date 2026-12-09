"""Harness tool definition: one schema and one implementation, shared by every model."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from ..types import ToolSpec


class ToolFatalError(RuntimeError):
    """Tool backend unusable (auth/credits); abort the question instead of informing the model."""


class ToolOutput(BaseModel):
    """What a tool returns to the loop."""

    content: str
    is_error: bool = False
    credits: float = 0.0  # third-party credits consumed (Tavily)
    contamination: bool = False  # a blocked domain showed up and was dropped
    cost_usd: float = 0.0  # direct USD cost of this call (OpenAI search backend)
    hosted_search_calls: int = 0  # hosted web_search calls made inside it (OpenAI backend)
    fetch_mismatch: bool = False  # OpenAI web_fetch read a page other than the requested URL
    source_url: str | None = None  # the page the proxy actually read, when it differs
    # OpenAI backend events counted in provenance: search_no_call, fetch_not_opened,
    # withheld (blocked content not passed on), unparsed (no [n] entries in search text)
    flags: list[str] = Field(default_factory=list)
    # Hosted web_search_call items by action type (OpenAI backend): search/open_page/find_in_page
    hosted_actions: dict[str, int] = Field(default_factory=dict)
    # web_fetch / find_in_page: which path served the document (direct | proxy | tavily),
    # and whether this call was answered from the per-question document cache
    fetch_path: str | None = None
    fetch_cached: bool = False


@dataclass
class Tool:
    """A function tool the model can call."""

    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], Awaitable[ToolOutput]]
    record_name: str | None = None  # name written to stats (defaults to name)

    @property
    def spec(self) -> ToolSpec:
        """Provider-neutral schema sent to the model."""
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    @property
    def stats_name(self) -> str:
        """Name used in ToolCall records (e.g. mcp__daloopa__get_company_fundamentals)."""
        return self.record_name or self.name
