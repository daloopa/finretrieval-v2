"""Retry CLI (the controlled harness is the only collector in this release).

Re-runs the questions whose latest row is error, timeout or model_error and that are still under
the paid-attempt cap; responses are appended to the input file. The orchestrator runs this per
shard:

    python -m finretrieval_v2.harness.cli.retry harness --input response-harness-opus-5.5-v2main.jsonl
"""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from ..collection.cli_helpers import (
    add_common_collection_args,
    keep_browser_open_until_interrupt,
    launch_and_confirm,
    print_collection_header,
    print_collection_summary,
)
from ..collection.collectors.harness import HarnessCollector
from ..collection.collectors.harness.adapters import find_model_config
from ..collection.collectors.harness.cli_args import (
    add_harness_search_args,
    canonical_search_model,
    check_search_depth,
    hold_job_lock,
)
from ..collection.collectors.harness.provenance import check_harness_file_matches
from ..collection.io import (
    derive_stats_path,
    filter_responses_by_status,
    harness_states,
    load_jsonl_rows,
    load_responses_from_jsonl,
    max_attempts_from_env,
    repair_jsonl_tail,
    safety_cap_from_env,
)
from ..collection.workflows import collect_responses_concurrent, collect_responses_workflow
from ..llm_config import COLLECTOR_PROVIDERS, MODEL_REGISTRY, resolve_model_id

# Load environment variables from .env file
load_dotenv()

# Registry of chatbot collectors (same as collect.py)
# Format: chatbot_name -> (collector_type, collector_class, default_output_dir)
COLLECTORS: dict[str, tuple[Literal["browser", "api"], type, str]] = {
    "harness": ("api", HarnessCollector, "data/collector/harness"),
}

# Default models per API collector (use aliases from MODEL_REGISTRY)
API_DEFAULT_MODELS = {
    "harness": "opus-5.5",
}


def add_browser_args(parser: argparse.ArgumentParser, chatbot: str) -> None:
    """Add browser-specific arguments."""
    _, collector_class, _ = COLLECTORS[chatbot]
    default_profile = collector_class.DEFAULT_PROFILE_DIR

    parser.add_argument(
        "--profile-dir",
        type=str,
        default=default_profile,
        help=f"Browser profile directory (default: {default_profile})",
    )


def add_api_args(parser: argparse.ArgumentParser, chatbot: str) -> None:
    """Add API-specific arguments with provider-filtered model choices."""
    default_model = API_DEFAULT_MODELS.get(chatbot, "gpt-5.1")

    # Filter model aliases by provider for CLI validation
    provider = COLLECTOR_PROVIDERS.get(chatbot)
    choices = [k for k, v in MODEL_REGISTRY.items() if v.provider == provider] if provider else None

    parser.add_argument(
        "--model",
        type=str,
        default=default_model,
        choices=choices,
        help=f"Model alias (default: {default_model})",
    )
    parser.add_argument(
        "--mcp-config",
        type=Path,
        default=Path(".mcp.json"),
        help="Path to MCP config file (default: .mcp.json)",
    )
    parser.add_argument(
        "--reasoning",
        action="store_true",
        help="Enable extended thinking/reasoning (Claude: 8K tokens, OpenAI: high effort)",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable MCP tools (run without Daloopa)",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=1,
        help="Number of concurrent requests (default: 1)",
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Retry failed responses from chatbots (appends to input file)",
        epilog="""
Examples:
  # Retry failures and timeouts in a harness response file
  python -m finretrieval_v2.harness.cli.retry harness --input r.jsonl

  # Retry specific indices
  python -m finretrieval_v2.harness.cli.retry harness --input r.jsonl --indices 5,10,15
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Create subparsers for each chatbot
    subparsers = parser.add_subparsers(dest="chatbot", required=True, help="Chatbot to retry")

    for chatbot_name, (collector_type, _, _) in COLLECTORS.items():
        sub = subparsers.add_parser(
            chatbot_name, help=f"Retry failed responses from {chatbot_name}"
        )

        # Required input
        sub.add_argument(
            "--input",
            "-i",
            type=Path,
            required=True,
            help="Path to responses JSONL file with failures",
        )

        # Retry-specific arguments
        sub.add_argument(
            "--filter",
            type=str,
            choices=["error", "timeout", "model_error", "all"],
            default=None,
            help="Filter by the latest row's status per index: 'error', 'timeout', 'model_error' "
            "or 'all' of them (default: all if --indices not specified). Indices already at "
            "--max-attempts are not retried.",
        )
        sub.add_argument(
            "--max-attempts",
            type=int,
            default=None,
            help="harness only: PAID model attempts per question (rows with a model turn, "
            "incl. in-collector retries; default: $HARNESS_MAX_ATTEMPTS or 5). At the cap the "
            "latest row stands. Native collectors have no cap.",
        )
        sub.add_argument(
            "--safety-cap",
            type=int,
            default=None,
            help="harness only: total attempts per question, paid or not (default: "
            "$HARNESS_MAX_TOTAL_ATTEMPTS or 20), so infra failures can't loop forever.",
        )
        sub.add_argument(
            "--indices",
            type=str,
            default=None,
            help="Comma-separated list of indices to retry (e.g., '5,10,15'); only indices whose "
            "latest row is error/timeout/model_error (and under --max-attempts) are re-run, each "
            "once. Can combine with --filter for OR logic.",
        )

        # Type-specific arguments
        if collector_type == "browser":
            add_browser_args(sub, chatbot_name)
        else:
            add_api_args(sub, chatbot_name)
        if chatbot_name == "harness":
            add_harness_search_args(sub)

        # Common collection arguments
        add_common_collection_args(sub)

    args = parser.parse_args()

    # Validate input file exists
    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}")

    # Parse indices if provided
    if args.indices:
        try:
            args.indices_set = {int(idx.strip()) for idx in args.indices.split(",")}
        except ValueError:
            parser.error(
                f"Invalid indices format: {args.indices}. Expected comma-separated integers."
            )
    else:
        args.indices_set = None

    # Set default filter if neither filter nor indices specified
    if args.filter is None and args.indices_set is None:
        args.filter = "all"

    # Always append to input file
    args.output = args.input

    if args.max_attempts is None:
        args.max_attempts = max_attempts_from_env()
    if args.safety_cap is None:
        args.safety_cap = safety_cap_from_env()
    if args.max_attempts < 1 or args.safety_cap < 1:
        parser.error("--max-attempts and --safety-cap must be at least 1")

    # Harness-only guards: a bad --model alias, or retrying against a file collected with a
    # different arm/model, must fail before any question runs.
    if args.chatbot == "harness":
        hold_job_lock(args.job_lock)  # before touching the files: one writer per shard
    # A crash mid-write can leave a partial last line; every chatbot's files have a single
    # writer, so repair them before anything appends (else the next row is glued onto it)
    for path in (args.input, derive_stats_path(args.input)):
        if repair_jsonl_tail(path):
            print(f"Repaired the last line of {path}")
    if args.chatbot == "harness":
        try:
            # Canonical alias, so e.g. --model claude-opus-5-5 still matches a file
            # recorded under its alias (opus-5.5).
            canonical_alias = find_model_config(args.model)[0]
            args.search_model_alias = canonical_search_model(args.search_backend, args.search_model)
            check_search_depth(args.search_backend, args.search_depth)
        except ValueError as err:
            parser.error(str(err))

        try:
            check_harness_file_matches(
                derive_stats_path(args.input),
                alias=canonical_alias,
                arm="webonly" if args.no_mcp else "mcp",
                search_backend=args.search_backend,
                search_model=args.search_model_alias,
                search_depth=args.search_depth,
            )
        except ValueError as err:
            parser.error(str(err))

    return args


NATIVE_RETRY_STATUSES = ("error", "timeout")


def select_for_retry(
    chatbot: str,
    all_responses: list[dict],
    stats_rows: list[dict],
    status_filter: str | None,
    indices: set[int] | None,
    requested_retries: int,
    max_attempts: int,
    safety_cap: int,
) -> tuple[list[dict], int]:
    """(rows to retry, in-collector --max-retries to use).

    harness: whatever fails (error / timeout / model_error) is retried while its PAID model
    attempts are under max_attempts and its total attempts under the safety cap, and
    --max-retries is clamped so no question can pass either cap.
    Native collectors: exactly as before -- latest error/timeout rows, no cap, no clamp.
    """
    if chatbot != "harness":
        selected = filter_responses_by_status(
            all_responses, status_filter=status_filter, indices=indices,
            statuses=NATIVE_RETRY_STATUSES,
        )
        return selected, requested_retries
    states = harness_states(all_responses, stats_rows, max_attempts, safety_cap)
    paid = {i: s.paid for i, s in states.items()}
    totals = {i: s.total for i, s in states.items()}
    selected = filter_responses_by_status(
        all_responses, status_filter=status_filter, indices=indices,
        max_attempts=max_attempts, attempts=paid, safety_cap=safety_cap, totals=totals,
    )
    remaining = [
        min(max_attempts - paid.get(i, 0), safety_cap - totals.get(i, 0))
        for i in ((r.get("metadata") or {}).get("index") for r in selected)
    ]
    if not remaining:
        return selected, requested_retries
    return selected, max(0, min(requested_retries, min(remaining) - 1))


async def retry_responses(args) -> None:
    """Execute retry workflow for the selected chatbot."""
    chatbot: str = args.chatbot
    collector_type, collector_class, _ = COLLECTORS[chatbot]

    # Load responses from JSONL
    all_responses = load_responses_from_jsonl(args.input)

    if not all_responses:
        print(f"No responses found in {args.input}")
        return

    # Filter by status OR indices (OR logic)
    failed_responses, args.max_retries = select_for_retry(
        chatbot,
        all_responses,
        load_jsonl_rows(derive_stats_path(args.input)),
        args.filter,
        args.indices_set,
        args.max_retries,
        args.max_attempts,
        args.safety_cap,
    )

    if not failed_responses:
        filter_desc = args.filter if args.filter else "specified"
        indices_desc = f" or indices {sorted(args.indices_set)}" if args.indices_set else ""
        print(f"No {filter_desc}{indices_desc} responses to retry in {args.input}")
        return

    # Build config dict based on collector type
    if collector_type == "browser":
        config: dict[str, object] = {
            "Total responses in file": len(all_responses),
            "Max retries": args.max_retries,
            "Save screenshots": not args.no_screenshots,
            "Profile directory": args.profile_dir,
            "Response timeout": f"{args.response_timeout}s",
            "Interactive confirmation": not args.no_confirm,
        }
    else:
        config = {
            "Total responses in file": len(all_responses),
            "Max retries": args.max_retries,
            "Model": args.model,
            "MCP": "disabled" if args.no_mcp else str(args.mcp_config),
            "Response timeout": f"{args.response_timeout}s",
            "Reasoning": "enabled" if args.reasoning else "disabled",
        }
        if chatbot == "harness":
            config["Reasoning"] = "medium (fixed by harness)"
            config["Search backend"] = (
                f"openai ({args.search_model}, {args.search_depth})"
                if args.search_backend == "openai" else "tavily"
            )
        if args.concurrency > 1:
            config["Concurrency"] = args.concurrency

    # Add filter/indices info
    if args.filter and args.indices_set:
        config["Filter (OR)"] = f"{args.filter} OR indices {sorted(args.indices_set)}"
    elif args.filter:
        config["Filter"] = args.filter
    elif args.indices_set:
        config["Indices"] = sorted(args.indices_set)

    # Print header with config
    print_collection_header(
        title=f"{chatbot} Response Retry",
        chatbot=chatbot,
        input_path=args.input,
        output_path=args.output,
        num_items=len(failed_responses),
        config=config,
    )

    # Initialize collector based on type
    if collector_type == "browser":
        collector = collector_class(
            profile_dir=args.profile_dir,
            max_retries=args.max_retries,
            save_screenshot_on_error=not args.no_screenshots,
            response_timeout=args.response_timeout,
        )
        # Launch browser and confirm
        await launch_and_confirm(collector, skip_confirm=args.no_confirm)
    else:
        # Resolve model alias to full model ID (harness keeps the alias itself: its stats
        # recording and the retry provenance guard both key off the alias, not the ID)
        model_arg = args.model if chatbot == "harness" else resolve_model_id(args.model)
        harness_kwargs = (
            {"search_backend": args.search_backend, "search_model": args.search_model,
             "search_depth": args.search_depth}
            if chatbot == "harness"
            else {}
        )
        collector = collector_class(
            model=model_arg,
            mcp_config_path=args.mcp_config,
            disable_mcp=args.no_mcp,
            max_retries=args.max_retries,
            response_timeout=args.response_timeout,
            enable_reasoning=args.reasoning,
            verbose=(args.concurrency == 1),  # Disable verbose output for concurrent runs
            **harness_kwargs,
        )
        # API collectors just need start()
        await collector.start()

    # Define metadata extraction for response.jsonl format
    def extract_metadata(response_data: dict) -> dict:
        return response_data.get("metadata", {})

    # Derive stats path for API collectors (append to existing stats file)
    stats_output_path = None
    if collector_type == "api":
        stats_output_path = derive_stats_path(args.output)
        print(f"Stats output: {stats_output_path}")

    try:
        # Choose workflow based on collector type and concurrency
        if collector_type == "api" and args.concurrency > 1:
            # Concurrent workflow for API collectors
            stats = await collect_responses_concurrent(
                collector=collector,
                items=failed_responses,
                output_path=args.output,
                extract_metadata=extract_metadata,
                concurrency=args.concurrency,
                skip_indices=None,  # No skipping for retry
                stats_output_path=stats_output_path,
            )
        else:
            # Sequential workflow (browser collectors or concurrency=1)
            stats = await collect_responses_workflow(
                collector=collector,
                items=failed_responses,
                output_path=args.output,
                extract_metadata=extract_metadata,
                skip_indices=None,  # No skipping for retry
                stats_output_path=stats_output_path,
            )

        # Print summary
        print_collection_summary(stats, chatbot, args.output, len(failed_responses))
        if stats_output_path and stats_output_path.exists():
            print(f"📊 Stats appended to: {stats_output_path}")

        # Keep browser open until Ctrl+C (browser collectors only)
        if collector_type == "browser":
            await keep_browser_open_until_interrupt(collector)

    except KeyboardInterrupt:
        print("\n\nCtrl+C detected. Stopping...")
    finally:
        await collector.stop()
        if collector_type == "browser":
            print("Browser closed")


def main():
    """Main entry point."""
    args = parse_args()

    try:
        asyncio.run(retry_responses(args))
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
