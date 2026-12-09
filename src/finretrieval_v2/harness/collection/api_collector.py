"""API-based collector base class (Claude Agent SDK, etc.)."""

from .base_collector import BaseCollector


class APICollector(BaseCollector):
    """Base class for API-based collectors (no screenshots, no inter-request delays)."""

    def __init__(
        self,
        max_retries: int = 0,
        response_timeout: int = 600,
        verbose: bool = True,
    ):
        """Initialize API collector."""
        super().__init__(
            max_retries=max_retries,
            response_timeout=response_timeout,
            verbose=verbose,
        )

    async def apply_inter_request_delay(self) -> None:
        """API collectors don't need anti-detection delays."""
        pass
