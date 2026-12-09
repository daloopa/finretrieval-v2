"""Collection CLI (the controlled harness is the only collector in this release).

The orchestrator (finretrieval_v2.harness.orchestration.harness_matrix) runs this per shard:

    python -m finretrieval_v2.harness.cli.collect harness --input questions.jsonl --model opus-5.5
    python -m finretrieval_v2.harness.cli.collect harness --input q.jsonl --model opus-5.5 --no-mcp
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
    generate_output_path,
    load_questions_from_jsonl,
    read_completed_indices,
    repair_jsonl_tail,
)
from ..collection.workflows import collect_responses_concurrent, collect_responses_workflow
from ..llm_config import COLLECTOR_PROVIDERS, MODEL_REGISTRY, resolve_model_id

# Load environment variables from .env file
load_dotenv()

# Registry of chatbot collectors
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
        description="Collect responses from chatbots",
        epilog="""
Examples:
  # One shard of a run (the orchestrator builds these commands)
  python -m finretrieval_v2.harness.cli.collect harness --input q.jsonl --model opus-5.5

  # Web search only (no Daloopa MCP)
  python -m finretrieval_v2.harness.cli.collect harness --input q.jsonl --model opus-5.5 --no-mcp
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Create subparsers for each chatbot
    subparsers = parser.add_subparsers(
        dest="chatbot", required=True, help="Chatbot to collect from"
    )

    for chatbot_name, (collector_type, _, _) in COLLECTORS.items():
        sub = subparsers.add_parser(chatbot_name, help=f"Collect responses from {chatbot_name}")

        # Common arguments
        sub.add_argument(
            "--input",
            "-i",
            type=Path,
            required=True,
            help="Path to questions JSONL file",
        )
        sub.add_argument(
            "--output",
            "-o",
            type=Path,
            default=None,
            help="Output JSONL file path (default: auto-generated with timestamp)",
        )
        sub.add_argument(
            "--resume",
            action="store_true",
            help="Resume from last completed index in output file (requires --output)",
        )

        # Type-specific arguments
        if collector_type == "browser":
            add_browser_args(sub, chatbot_name)
        else:
            add_api_args(sub, chatbot_name)
        if chatbot_name == "harness":
            add_harness_search_args(sub)

        # Common collection arguments (max-retries, no-screenshots, etc.)
        add_common_collection_args(sub)

    args = parser.parse_args()

    # Validate input file exists
    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}")

    # Validate --resume requires --output
    if args.resume and args.output is None:
        parser.error("--resume requires --output to be specified")

    explicit_output = args.output is not None

    # Set default output path if not provided
    if args.output is None:
        _, _, output_dir = COLLECTORS[args.chatbot]
        args.output = generate_output_path(args.input, prefix="response", base_dir=Path(output_dir))

    # Harness-only guards: a bad --model alias, or --resume against a stats file collected
    # with a different arm/model, must fail before any question runs.
    if args.chatbot == "harness":
        hold_job_lock(args.job_lock)  # before touching the files: one writer per shard
    # A crash mid-write can leave a partial last line; every chatbot's files have a single
    # writer, so repair them before anything appends (else the next row is glued onto it)
    for path in (args.output, derive_stats_path(args.output)):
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

        # The file name is the target name (metrics parse -oaisearch from it): an explicit
        # --output must agree with the backend, or its results land under the wrong target name
        if explicit_output:
            has_suffix = "-oaisearch" in args.output.name
            if args.search_backend == "openai" and not has_suffix:
                parser.error(
                    f"--search-backend openai needs an --output name containing -oaisearch "
                    f"(got {args.output.name})"
                )
            if args.search_backend == "tavily" and has_suffix:
                parser.error(
                    f"--output name contains -oaisearch but --search-backend is tavily "
                    f"(got {args.output.name})"
                )
            has_basic = "-oaisearch-basic" in args.output.name
            if args.search_backend == "openai" and has_basic != (args.search_depth == "basic"):
                parser.error(
                    f"--search-depth {args.search_depth} needs an --output name "
                    f"{'containing' if args.search_depth == 'basic' else 'without'} "
                    f"-oaisearch-basic (got {args.output.name})"
                )

        if args.resume:
            try:
                check_harness_file_matches(
                    derive_stats_path(args.output),
                    alias=canonical_alias,
                    arm="webonly" if args.no_mcp else "mcp",
                    search_backend=args.search_backend,
                    search_model=args.search_model_alias,
                    search_depth=args.search_depth,
                )
            except ValueError as err:
                parser.error(str(err))

    return args


async def collect_responses(args) -> None:
    """Execute collection workflow for the selected chatbot."""
    chatbot: str = args.chatbot
    collector_type, collector_class, _ = COLLECTORS[chatbot]

    # Load questions from JSONL
    questions = load_questions_from_jsonl(args.input)

    # Read completed indices if resuming
    skip_indices = None
    if args.resume:
        skip_indices = read_completed_indices(args.output)
        if skip_indices:
            print(f"\nResume mode: Found {len(skip_indices)} completed questions")
            print(f"   Will skip indices: {sorted(skip_indices)}\n")

    # Build config dict based on collector type
    if collector_type == "browser":
        config = {
            "Resume mode": args.resume,
            "Max retries": args.max_retries,
            "Save screenshots": not args.no_screenshots,
            "Profile directory": args.profile_dir,
            "Response timeout": f"{args.response_timeout}s",
            "Interactive confirmation": not args.no_confirm,
        }
    else:
        config = {
            "Resume mode": args.resume,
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

    # Print header with config
    print_collection_header(
        title=f"{chatbot} Response Collection",
        chatbot=chatbot,
        input_path=args.input,
        output_path=args.output,
        num_items=len(questions),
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
        # recording and the --resume provenance guard both key off the alias, not the ID)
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

    # Define metadata extraction for questions.jsonl format
    def extract_metadata(question_data: dict) -> dict:
        metadata = {"chatbot": chatbot}
        if "index" in question_data:
            metadata["index"] = question_data["index"]
        return metadata

    # Derive stats path for API collectors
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
                items=questions,
                output_path=args.output,
                extract_metadata=extract_metadata,
                concurrency=args.concurrency,
                skip_indices=skip_indices,
                stats_output_path=stats_output_path,
            )
        else:
            # Sequential workflow (browser collectors or concurrency=1)
            stats = await collect_responses_workflow(
                collector=collector,
                items=questions,
                output_path=args.output,
                extract_metadata=extract_metadata,
                skip_indices=skip_indices,
                stats_output_path=stats_output_path,
            )

        # Print summary
        print_collection_summary(stats, chatbot, args.output, len(questions))
        if stats_output_path and stats_output_path.exists():
            print(f"📊 Stats written to: {stats_output_path}")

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
        asyncio.run(collect_responses(args))
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
