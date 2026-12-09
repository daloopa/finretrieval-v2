"""Reusable collection workflows."""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from tqdm.asyncio import tqdm

from .cli_helpers import CollectionStats
from .errors import is_fatal_tool_error
from .types import CollectionRequest


async def collect_responses_workflow(
    collector,
    items: list[dict],
    output_path: Path,
    extract_metadata: Callable[[dict], dict],
    skip_indices: set[int] | None = None,
    include_indices: set[int] | None = None,
    stats_output_path: Path | None = None,
) -> CollectionStats:
    """Execute collection workflow for list of question items.

    Args:
        collector: Initialized collector (must be started)
        items: List of question records from JSONL
        output_path: Path to write responses (append mode)
        extract_metadata: Function to extract metadata from each item
        skip_indices: Optional set of indices to skip (for resume)
        include_indices: Optional set of indices to include (for selective retry)
        stats_output_path: Optional path to write agent stats (API collectors only)

    Returns:
        CollectionStats with success/failure counts
    """
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create stats output directory if needed
    if stats_output_path:
        stats_output_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize stats
    collection_stats = CollectionStats()
    consecutive_failures = 0

    # Collect responses for each question
    for i, question_data in enumerate(items, 1):
        print(f"\n{'=' * 80}")
        print(f"Question {i}/{len(items)}")
        print(f"{'=' * 80}")

        # Extract question text
        question_text = question_data["question"]

        # Build metadata via callback
        metadata = extract_metadata(question_data)

        # Check if we should skip this index
        index = metadata.get("index")

        # Skip if in skip_indices (for resume)
        if skip_indices and index is not None and index in skip_indices:
            print(f"⏭️  Skipping question {i} (index={index}, already completed)")
            continue

        # Skip if include_indices specified and index not in it (for selective retry)
        if include_indices and (index is None or index not in include_indices):
            print(f"⏭️  Skipping question {i} (index={index}, not in include list)")
            continue

        # Create request
        request = CollectionRequest(
            question=question_text,
            metadata=metadata,
        )

        # Collect response (returns tuple of response + optional stats)
        response, agent_stats = await collector.collect(request)

        # Write response to JSONL immediately
        with output_path.open("a") as f:
            f.write(json.dumps(response.model_dump()) + "\n")

        # Write stats to stats file (if API collector and stats available). Native collectors
        # return None stats on failure, so this only changes behavior for the harness, which can
        # attach partial stats to a failed question (e.g. max-turns). load_stats() dedupes by
        # index and keeps the last row, so a later retry success overwrites this one.
        if stats_output_path and agent_stats is not None and index is not None:
            agent_stats.index = index
            with stats_output_path.open("a") as f:
                f.write(json.dumps(agent_stats.model_dump()) + "\n")

        # Track collection stats
        collection_stats.increment(response.status)
        collection_stats.results.append(response)

        # Print status
        if response.status == "success":
            print("\n✅ Success!")
            print(f"Response preview: {response.response[:200]}...")
            if agent_stats:
                cost_str = f", ${agent_stats.cost_usd:.4f}" if agent_stats.cost_usd else ""
                print(
                    f"📊 Stats: {agent_stats.total_tokens} tokens, "
                    f"{agent_stats.num_tool_calls} tool calls{cost_str}"
                )
            consecutive_failures = 0
        elif response.status == "model_error":
            # The model failed on its own (scored as wrong): a completed row, not an infra
            # failure, so it resets the consecutive-failure counter like a success does.
            print(f"\n⚠️  Model error ({response.failure_type}): {response.error_message}")
            consecutive_failures = 0
        elif response.status == "timeout":
            print(f"\n⚠️  Timeout: {response.error_message}")
            if response.screenshot_path:
                print(f"Screenshot: {response.screenshot_path}")
            consecutive_failures += 1
        else:
            print(f"\n❌ Failed: {response.error_message}")
            if response.screenshot_path:
                print(f"Screenshot: {response.screenshot_path}")
            consecutive_failures += 1

        # Stop after two consecutive (infrastructure) failures to avoid getting stuck
        if consecutive_failures >= 2:
            print("\n❌ Detected two consecutive failures — stopping collection early.")
            break

        # Apply random delay between requests (except for last question)
        if i < len(items):
            await collector.apply_inter_request_delay()

    return collection_stats


async def collect_responses_concurrent(
    collector,
    items: list[dict],
    output_path: Path,
    extract_metadata: Callable[[dict], dict],
    concurrency: int = 1,
    skip_indices: set[int] | None = None,
    include_indices: set[int] | None = None,
    stats_output_path: Path | None = None,
) -> CollectionStats:
    """Execute concurrent collection workflow for API collectors.

    Uses asyncio.Semaphore to limit concurrent requests. Results are written
    in completion order (not input order). Use metadata.index to correlate.

    Args:
        collector: Initialized collector (must be started)
        items: List of question records from JSONL
        output_path: Path to write responses (append mode)
        extract_metadata: Function to extract metadata from each item
        concurrency: Maximum concurrent requests (default: 1)
        skip_indices: Optional set of indices to skip (for resume)
        include_indices: Optional set of indices to include (for selective retry)
        stats_output_path: Optional path to write agent stats (API collectors only)

    Returns:
        CollectionStats with success/failure counts
    """
    # Create output directories
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if stats_output_path:
        stats_output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build list of work items (apply skip/include filters)
    work_items: list[tuple[dict, dict]] = []
    for question_data in items:
        metadata = extract_metadata(question_data)
        index = metadata.get("index")

        # Skip if in skip_indices (for resume)
        if skip_indices and index is not None and index in skip_indices:
            continue
        # Skip if include_indices specified and index not in it
        if include_indices and (index is None or index not in include_indices):
            continue

        work_items.append((question_data, metadata))

    if not work_items:
        print("No items to process after filtering.")
        return CollectionStats()

    # Concurrency control
    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    collection_stats = CollectionStats()
    # Circuit breaker: after a fatal tool-backend error (bad key, exhausted quota) every
    # further question would fail the same way, so stop admitting new ones. Questions
    # already in flight finish and write their rows; skipped ones have no row (resume fills).
    stop_reason: list[str] = []
    skipped = 0

    async def process_item(question_data: dict, metadata: dict) -> None:
        nonlocal skipped
        async with semaphore:
            if stop_reason:
                skipped += 1
                return
            request = CollectionRequest(
                question=question_data["question"],
                metadata=metadata,
            )
            response, agent_stats = await collector.collect(request)

            # Serialized writes (async-safe)
            async with write_lock:
                # Write response to JSONL
                with output_path.open("a") as f:
                    f.write(json.dumps(response.model_dump()) + "\n")

                # Write stats if available (native collectors return None stats on failure, so
                # this only changes behavior for the harness's partial-stats-on-failure case)
                index = metadata.get("index")
                if stats_output_path and agent_stats is not None:
                    if index is not None:
                        agent_stats.index = index
                        with stats_output_path.open("a") as f:
                            f.write(json.dumps(agent_stats.model_dump()) + "\n")

                # Update collection stats
                collection_stats.increment(response.status)
                collection_stats.results.append(response)

                if (
                    response.status == "error"
                    and not stop_reason
                    and is_fatal_tool_error(response.error_message)
                ):
                    stop_reason.append(f"index {index}: {response.error_message}")

    # Create tasks and run with progress bar
    tasks = [process_item(q, m) for q, m in work_items]
    desc = f"Collecting ({concurrency}x)" if concurrency > 1 else "Collecting"

    for coro in tqdm.as_completed(tasks, total=len(tasks), desc=desc):
        await coro

    if stop_reason:
        print(
            f"\nStopped scheduling new questions after a fatal tool-backend error "
            f"({stop_reason[0]}). In-flight questions finished; {skipped} not started "
            "(no rows written: fix the backend, then re-run with --resume)."
        )

    return collection_stats
