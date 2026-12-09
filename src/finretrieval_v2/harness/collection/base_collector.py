"""Base collector with shared retry logic and lifecycle management."""

import asyncio
import random
import time
from abc import ABC, abstractmethod

from .errors import ModelFailureError
from .types import AgentStats, CollectionRequest, CollectionResponse, CollectionResult


class BaseCollector(ABC):
    """Base class with shared retry logic, collect() interface, and async context manager."""

    def __init__(
        self,
        max_retries: int = 0,
        response_timeout: int = 300,
        verbose: bool = True,
    ):
        """Initialize base collector with retry settings."""
        self.max_retries = max_retries
        self.response_timeout = response_timeout
        self.verbose = verbose

    async def __aenter__(self):
        """Async context manager entry."""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.stop()

    async def collect(
        self, request: CollectionRequest | str
    ) -> tuple[CollectionResponse, AgentStats | None]:
        """Collect a response with retry logic.

        Returns:
            Tuple of (CollectionResponse, AgentStats or None).
            Stats are only available for API collectors (agent-claude, agent-openai).

        Every failure (error, timeout and model failure) is retried up to max_retries times.
        The stats of failed earlier attempts are handed to `_merge_attempt_stats`, so a
        collector can record what those (paid) attempts cost.
        """
        # Convert string to CollectionRequest if needed
        if isinstance(request, str):
            request = CollectionRequest(question=request)
        prior: list[tuple[str, str | None, AgentStats | None]] = []  # failed attempts

        def done(response: CollectionResponse, stats: AgentStats | None):
            return response, self._merge_attempt_stats(stats, prior)

        # Try collection with retries
        for attempt in range(self.max_retries + 1):
            start_time = time.time()

            try:
                if self.verbose:
                    print(f"\nAttempt {attempt + 1}/{self.max_retries + 1}")
                    print(f"Question: {request.question}")

                # Collect response (subclass implements, returns CollectionResult)
                result = await self._collect_once(request.question)
                duration = time.time() - start_time

                if result.response_text:
                    return done(
                        CollectionResponse.create_success(
                            question=request.question,
                            response=result.response_text,
                            duration=duration,
                            retry_count=attempt,
                            metadata=request.metadata,
                        ),
                        result.stats,
                    )

                # Response was None (e.g., send button not found or parsing failed)
                if self.verbose:
                    print("Failed to collect response (no exception raised)")
                failure_result = await self._handle_failure_and_retry(
                    request,
                    "error",
                    "Failed to collect response",
                    duration,
                    attempt,
                    "failure",
                )
                if failure_result:
                    return done(failure_result, None)
                prior.append(("error", None, None))

            except TimeoutError as e:
                duration = time.time() - start_time
                if self.verbose:
                    print("Timeout waiting for response")
                failure_result = await self._handle_failure_and_retry(
                    request,
                    "timeout",
                    "Response timeout exceeded",
                    duration,
                    attempt,
                    "timeout",
                )
                if failure_result:
                    return done(failure_result, getattr(e, "stats", None))
                prior.append(("timeout", None, getattr(e, "stats", None)))

            except ModelFailureError as e:
                # The model itself failed (max turns, refusal, output cap...). Policy since
                # 2026-09-26: retried like any failure; after the last attempt it's a
                # model_error row (scored as wrong).
                duration = time.time() - start_time
                if self.verbose:
                    print(f"Model failure ({e.failure_type}): {e}")
                stats = getattr(e, "stats", None)
                if attempt >= self.max_retries:
                    return done(
                        CollectionResponse.create_model_error(
                            question=request.question,
                            error_message=f"Model failure: {e}",
                            failure_type=e.failure_type,
                            duration=duration,
                            retry_count=attempt,
                            metadata=request.metadata,
                        ),
                        stats,
                    )
                prior.append(("model_error", e.failure_type, stats))
                await self._handle_failure_and_retry(
                    request, "model_error", str(e), duration, attempt, "model failure"
                )

            except Exception as e:
                duration = time.time() - start_time
                error_msg = f"Error during collection: {str(e)}"
                if self.verbose:
                    print(error_msg)
                failure_result = await self._handle_failure_and_retry(
                    request,
                    "error",
                    error_msg,
                    duration,
                    attempt,
                    "error",
                )
                if failure_result:
                    return done(failure_result, getattr(e, "stats", None))
                prior.append(("error", None, getattr(e, "stats", None)))

        # Should not reach here, but return error just in case
        return (
            CollectionResponse.create_error(
                question=request.question,
                error_message="Max retries exceeded",
                duration=0,
                retry_count=self.max_retries,
                metadata=request.metadata,
            ),
            None,
        )

    def _merge_attempt_stats(
        self,
        stats: AgentStats | None,
        prior: list[tuple[str, str | None, AgentStats | None]],
    ) -> AgentStats | None:
        """Fold failed earlier attempts (status, failure_type, stats) into the final stats.

        Default: unchanged (native collectors keep their stats schema). The harness records
        each earlier attempt's tokens and cost so every paid attempt is accounted for.
        """
        return stats

    async def _handle_failure_and_retry(
        self,
        request: CollectionRequest,
        failure_type: str,
        error_message: str,
        duration: float,
        attempt: int,
        retry_message: str,
    ) -> CollectionResponse | None:
        """Handle failure: screenshot, return response if last attempt, else retry after delay."""
        # Save screenshot (subclass decides whether to actually save)
        screenshot_path = await self._save_error_screenshot(request.question, attempt)

        # Return error/timeout if this was the last attempt
        if attempt >= self.max_retries:
            if failure_type == "timeout":
                return CollectionResponse.create_timeout(
                    question=request.question,
                    duration=duration,
                    retry_count=attempt,
                    screenshot_path=screenshot_path,
                    metadata=request.metadata,
                )
            else:
                return CollectionResponse.create_error(
                    question=request.question,
                    error_message=error_message,
                    duration=duration,
                    retry_count=attempt,
                    screenshot_path=screenshot_path,
                    metadata=request.metadata,
                )

        # Wait before retry (randomized to simulate human reading error + thinking)
        retry_delay = random.uniform(6.0, 15.0)
        if self.verbose:
            print(f"Retrying after {retry_message} (waiting {retry_delay:.1f}s)...")
        await asyncio.sleep(retry_delay)
        return None

    # Abstract methods for subclasses
    @abstractmethod
    async def start(self) -> None:
        """Start the collector (e.g., launch browser, initialize client)."""
        ...

    @abstractmethod
    async def stop(self) -> None:
        """Stop the collector (e.g., close browser, cleanup)."""
        ...

    @abstractmethod
    async def _collect_once(self, question: str) -> CollectionResult:
        """Execute single collection attempt.

        Returns:
            CollectionResult with response_text (or None on failure) and optional stats.
            Browser collectors set stats=None. API collectors capture full stats.
        """
        ...

    async def _save_error_screenshot(self, question: str, attempt: int) -> str | None:
        """Save error screenshot. Returns path or None if not applicable/failed.

        Default implementation returns None. Browser collectors override this.
        """
        return None

    @abstractmethod
    async def apply_inter_request_delay(self) -> None:
        """Apply delay between requests (anti-detection for browser, no-op for API)."""
        ...

    @property
    @abstractmethod
    def chatbot_name(self) -> str:
        """Return chatbot identifier (e.g., 'claude', 'chatgpt', 'agent-claude')."""
        ...
