"""Contract between the harness loop and a provider adapter."""

import re
from typing import Any, Protocol

from ....errors import ModelFailureError
from ..types import ToolResult, ToolSpec, Turn

# One reasoning effort for every model under test: medium (user decision 2026-09-26; was each
# provider's highest standard level). Always on, not a variant.
EFFORT = "medium"

# Shared across adapters so every provider is capped/timed out identically (fairness guarantee)
MAX_OUTPUT_TOKENS = 32_000
REQUEST_TIMEOUT_S = 900.0


class RefusalError(ModelFailureError):
    """The model declined to answer (e.g. Anthropic stop_reason=refusal, OpenAI content_filter)."""

    failure_type = "refusal"


class TruncatedError(ModelFailureError):
    """The model hit the shared output-token cap, so its output was cut off."""

    failure_type = "truncated"


class ContextWindowError(TruncatedError):
    """The conversation outgrew the model's context window (Anthropic stop_reason)."""

    failure_type = "context_window"


class ProviderResponseError(RuntimeError):
    """The provider reported a failed response (infrastructure, retryable -- not a model failure)."""


# Provider wording for "the conversation no longer fits the context window" 400s:
# Anthropic "prompt is too long: N tokens > M maximum", OpenAI code context_length_exceeded /
# "exceeds the context window", OpenRouter "maximum context length is N tokens".
_CONTEXT_OVERFLOW_RE = re.compile(
    r"context[ _-]?(length|window)|maximum context|too many tokens|prompt is too long",
    re.IGNORECASE,
)


def is_context_overflow(err: BaseException) -> bool:
    """True for an HTTP 400 saying the request exceeds the model's context window."""
    if getattr(err, "status_code", None) != 400:
        return False
    body: Any = getattr(err, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]  # Anthropic nests the error object one level deeper
    code = getattr(err, "code", None) or (body.get("code") if isinstance(body, dict) else None)
    if code == "context_length_exceeded":
        return True
    text = " ".join(
        str(part) for part in (getattr(err, "message", ""), body.get("message") if isinstance(body, dict) else body)
        if part
    )
    return bool(_CONTEXT_OVERFLOW_RE.search(text))


def context_window_error(err: BaseException) -> "ContextWindowError":
    """ContextWindowError for a context-overflow 400 (no turn: the request never completed)."""
    message = getattr(err, "message", None) or str(err)
    return ContextWindowError(f"context_window: {message}")


def with_turn(err: Exception, turn: Turn) -> Exception:
    """Attach the already-built Turn to a refusal/truncation/provider error.

    A refused or truncated response still spent tokens (and, for OpenRouter, cost) and has
    a stop_reason worth recording -- so the loop reads `err.turn` and folds it into stats
    instead of losing that turn entirely.
    """
    err.turn = turn
    return err


class ModelAdapter(Protocol):
    """Translate between the loop and one provider API.

    The adapter keeps the conversation in the provider's native format so reasoning
    state (thinking blocks, reasoning items, thought signatures) round-trips unchanged.
    One adapter instance serves exactly one question.
    """

    async def start(self, system: str, question: str, tools: list[ToolSpec]) -> Turn: ...

    async def send(
        self, results: list[ToolResult], final_instruction: str | None = None
    ) -> Turn:
        """Send tool results. With final_instruction, also send that text to the model and
        disable tool calls for this request (the loop's final allowed turn)."""
        ...

    async def aclose(self) -> None:
        """Release client resources."""
