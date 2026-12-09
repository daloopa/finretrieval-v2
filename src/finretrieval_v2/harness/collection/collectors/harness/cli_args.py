"""Harness-only CLI flags shared by `collect harness` and `retry harness`."""

import argparse
from pathlib import Path
from typing import IO

from ....llm_config import ModelProvider
from ...io import (  # noqa: F401  (check_search_depth / target_suffix re-exported)
    DEFAULT_SEARCH_DEPTH,
    SEARCH_DEPTHS,
    check_search_depth,
    target_suffix,
)
from .adapters import find_model_config
from .tools.openai_search import DEFAULT_SEARCH_MODEL

from finretrieval_v2.harness.platform_compat import try_exclusive_lock

SEARCH_BACKENDS = ("tavily", "openai")


def add_harness_search_args(parser: argparse.ArgumentParser) -> None:
    """Add --search-backend / --search-model (harness subcommand only)."""
    parser.add_argument(
        "--search-backend",
        choices=SEARCH_BACKENDS,
        default="tavily",
        help=(
            "Engine behind web_search and web_fetch: tavily (default) or openai (a fixed "
            "OpenAI search model with hosted web search; no Tavily). Targets get -oaisearch."
        ),
    )
    parser.add_argument(
        "--search-depth",
        choices=SEARCH_DEPTHS,
        default=DEFAULT_SEARCH_DEPTH,
        help=(
            "--search-backend openai only: deep (default; the search model opens pages and "
            "copies passages) or basic (search-only snippets, much cheaper; the model reads "
            "pages with its own web_fetch / find_in_page). Targets get -oaisearch-basic."
        ),
    )
    parser.add_argument(
        "--job-lock",
        type=Path,
        default=None,
        help="Hold an exclusive lock on this file for the whole run (exit 3 if another "
        "process holds it), so two processes never write the same file (orchestrator jobs).",
    )
    parser.add_argument(
        "--search-model",
        default=DEFAULT_SEARCH_MODEL,
        help=f"OpenAI model alias for --search-backend openai (default: {DEFAULT_SEARCH_MODEL})",
    )


class JobLockedError(RuntimeError):
    """Another process already works on this shard (e.g. an orphan of a dead orchestrator)."""


_HELD_LOCKS: list[IO] = []  # kept open for the life of the process


def acquire_job_lock(path: Path) -> IO:
    """Exclusive, non-blocking flock on `path`, held until the handle closes or we exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        try_exclusive_lock(handle)
    except BlockingIOError as err:
        handle.close()
        raise JobLockedError(f"job lock {path} is held by another process") from err
    return handle


def hold_job_lock(path: Path | None) -> None:
    """--job-lock: take the lock for this process's lifetime, or exit 3 if it's held."""
    if path is None:
        return
    try:
        _HELD_LOCKS.append(acquire_job_lock(path))
    except JobLockedError as err:
        print(f"Error: {err}; not starting a second writer for the same shard")
        raise SystemExit(3) from err


def canonical_search_model(search_backend: str, search_model: str) -> str | None:
    """Alias of the search model for the openai backend (None for tavily); raises ValueError."""
    if search_backend != "openai":
        return None
    alias, config = find_model_config(search_model)
    if config.provider != ModelProvider.OPENAI:
        raise ValueError(
            f"--search-model '{search_model}' must be an OpenAI model "
            f"(provider is {config.provider.value})"
        )
    return alias
