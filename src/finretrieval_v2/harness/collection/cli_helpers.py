"""Shared CLI helper functions for collection commands."""

import argparse
import asyncio
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .types import CollectionResponse


@dataclass
class CollectionStats:
    """Track collection operation statistics."""

    successful: int = 0
    failed: int = 0
    timeouts: int = 0
    model_errors: int = 0  # model failed (scored wrong, not retried); not a collection failure
    results: list[CollectionResponse] = field(default_factory=list)

    def increment(self, status: str):
        """Increment counter for given status."""
        if status == "success":
            self.successful += 1
        elif status == "timeout":
            self.timeouts += 1
        elif status == "model_error":
            self.model_errors += 1
        else:
            self.failed += 1

    def success_rate(self, total: int) -> float:
        """Calculate success rate percentage."""
        if total == 0:
            return 0.0
        return (self.successful / total) * 100


def add_common_collection_args(parser: argparse.ArgumentParser):
    """Add common collection arguments to argparse parser.

    Note: --profile-dir is chatbot-specific and handled by each command.
    """
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Maximum retry attempts per question (default: 1)",
    )

    parser.add_argument(
        "--no-screenshots",
        action="store_true",
        help="Disable saving screenshots on errors",
    )

    parser.add_argument(
        "--response-timeout",
        type=int,
        default=1200,
        help="Response timeout in seconds (default: 1200)",
    )

    parser.add_argument(
        "--no-confirm",
        action="store_true",
        help="Skip interactive confirmation prompt after browser launch",
    )

    # --profile-dir removed - each command sets its own default


async def launch_and_confirm(collector, skip_confirm: bool):
    """Launch browser and show confirmation prompt unless skipped."""
    # Start browser session
    await collector.start()

    # Interactive confirmation prompt (unless --no-confirm is set)
    if not skip_confirm:
        print("\n" + "=" * 80)
        print("Browser Ready - Manual Verification Required")
        print("=" * 80)
        print("\nPlease verify:")
        print("  1. You are logged in")
        print("  2. The browser window is visible")
        print("  3. You are ready to begin automated collection")
        print("\nPress ENTER to continue or Ctrl+C to cancel...")
        print("=" * 80)

        try:
            # Use asyncio-compatible input to avoid blocking event loop
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, input)
            print("\n✅ Confirmation received. Starting collection...\n")
        except KeyboardInterrupt:
            print("\n\n❌ Collection cancelled by user")
            await collector.stop()
            sys.exit(0)


def print_collection_header(
    title: str,
    chatbot: str,
    input_path: Path,
    output_path: Path,
    num_items: int,
    config: dict,
):
    """Print collection operation header with configuration."""
    print("=" * 80)
    print(title)
    print(f"Chatbot: {chatbot.title()}")
    print("=" * 80)
    print("\nConfiguration:")
    print(f"  Input: {input_path}")
    print(f"  Output: {output_path}")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"\nItems to process: {num_items}")
    print()


def print_collection_summary(
    stats: CollectionStats,
    chatbot: str,
    output_path: Path,
    total: int,
):
    """Print collection operation summary."""
    print(f"\n{'=' * 80}")
    print(f"{chatbot.title()} Collection Summary")
    print(f"{'=' * 80}")
    print(f"Total questions: {total}")
    print(f"Successful: {stats.successful}")
    print(f"Timeouts: {stats.timeouts}")
    print(f"Failed: {stats.failed}")
    if stats.model_errors:
        print(f"Model errors (scored as wrong, not retried): {stats.model_errors}")
    print(f"Success rate: {stats.success_rate(total):.1f}%")
    print(f"\nOutput written to: {output_path}")
    print()


async def keep_browser_open_until_interrupt(collector):
    """Keep browser open until Ctrl+C is pressed."""
    print("=" * 80)
    print("Browser will remain open for inspection")
    print("Press Ctrl+C to close the browser and exit")
    print("=" * 80)
    print()

    # Wait indefinitely for Ctrl+C
    while True:
        await asyncio.sleep(1)
