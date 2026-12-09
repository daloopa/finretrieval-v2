"""Collector exception types shared across collectors."""


class ModelFailureError(RuntimeError):
    """The model itself failed to produce an answer (scored as wrong, never retried).

    Subclasses set `failure_type`, a machine-readable tag recorded on the response row
    (e.g. "max_turns", "empty_answer", "truncated", "refusal", "context_window").
    """

    failure_type: str = "model_failure"


# Error-message markers of a tool backend that is unusable for the rest of the run (bad key,
# exhausted plan or quota, malformed request): harness ToolFatalError messages start with one.
FATAL_TOOL_ERROR_MARKERS: tuple[str, ...] = ("tavily_fatal:", "openai_search_fatal:")


def is_fatal_tool_error(message: str | None) -> bool:
    """True if an error row's message comes from a fatal tool-backend failure."""
    return bool(message) and any(marker in message for marker in FATAL_TOOL_ERROR_MARKERS)
