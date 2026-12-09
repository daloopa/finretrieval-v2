"""Shared I/O utilities for response collection commands."""

import json
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal


def load_questions_from_jsonl(input_path: Path) -> list[dict]:
    """Load questions from JSONL file (validates 'question' field exists)."""
    questions = []
    with input_path.open("r") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                if "question" not in data:
                    raise ValueError(f"Line {line_num}: Missing required 'question' field")
                questions.append(data)
            except json.JSONDecodeError as e:
                raise ValueError(f"Line {line_num}: Invalid JSON - {e}") from e
    return questions


def _parse_jsonl(path: Path, what: str) -> list[tuple[int, dict]]:
    """(line number, row) pairs. A truncated FINAL line (a crash mid-write) is skipped with a
    warning; a malformed line anywhere else raises ValueError."""
    lines = [(n, line) for n, line in enumerate(path.read_text().splitlines(), 1) if line.strip()]
    rows = []
    for position, (line_num, line) in enumerate(lines):
        try:
            rows.append((line_num, json.loads(line)))
        except json.JSONDecodeError as e:
            if position == len(lines) - 1:
                warnings.warn(f"{path.name}: skipping truncated last line {line_num}", stacklevel=3)
                continue
            raise ValueError(f"Line {line_num}: Malformed JSON in {what} - {e}") from e
    return rows


def repair_jsonl_tail(path: Path) -> str | None:
    """Make a JSONL file safe to append to: add a missing final newline, or drop a truncated
    final line. Returns "newline", "dropped" or None (nothing to do). Only for files owned by
    one writer (harness shard / response files)."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return None
    head, _, last = data.rpartition(b"\n")
    try:
        json.loads(last)
    except (json.JSONDecodeError, UnicodeDecodeError):
        path.write_bytes(head + b"\n" if head else b"")
        return "dropped"
    with path.open("ab") as f:
        f.write(b"\n")
    return "newline"


def load_responses_from_jsonl(input_path: Path) -> list[dict]:
    """Load responses from JSONL (a truncated last line is skipped; others raise ValueError)."""
    return [row for _, row in _parse_jsonl(input_path, "response file")]


def load_jsonl_rows(path: Path) -> list[dict]:
    """Rows of a JSONL file ([] if missing); a truncated last line is skipped with a warning."""
    if not path.exists():
        return []
    return [row for _, row in _parse_jsonl(path, path.name)]


# OpenAI search-proxy depth (harness --search-backend openai only); shared by the CLI, the
# orchestrator and the metrics naming rule, so it lives here with the other harness rules
SEARCH_DEPTHS = ("deep", "basic")
DEFAULT_SEARCH_DEPTH = "deep"


def check_search_depth(search_backend: str, search_depth: str) -> None:
    """Raise ValueError unless the depth fits the backend (basic exists for openai only)."""
    if search_depth not in SEARCH_DEPTHS:
        raise ValueError(f"Unknown search_depth '{search_depth}' (deep or basic)")
    if search_depth != DEFAULT_SEARCH_DEPTH and search_backend != "openai":
        raise ValueError(
            f"--search-depth {search_depth} needs --search-backend openai "
            f"(search_depth applies to the OpenAI search proxy only)"
        )


def target_suffix(search_backend: str, search_depth: str = DEFAULT_SEARCH_DEPTH) -> str:
    """'' (tavily), '-oaisearch' (openai deep) or '-oaisearch-basic' (openai basic)."""
    if search_backend != "openai":
        return ""
    return "-oaisearch" + ("-basic" if search_depth == "basic" else "")


DEFAULT_MAX_ATTEMPTS = 5  # attempts per question, across in-collector retries and retry passes
MAX_ATTEMPTS_ENV = "HARNESS_MAX_ATTEMPTS"
RETRYABLE_STATUSES = ("error", "timeout", "model_error")


def max_attempts_from_env() -> int:
    """Attempt cap per question: HARNESS_MAX_ATTEMPTS, or DEFAULT_MAX_ATTEMPTS."""
    value = os.environ.get(MAX_ATTEMPTS_ENV, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else DEFAULT_MAX_ATTEMPTS


def attempt_counts(responses: list[dict]) -> dict[int, int]:
    """Attempts per index: every row counts 1 plus its in-collector retries (retry_count)."""
    counts: dict[int, int] = {}
    for response in responses:
        idx = (response.get("metadata") or {}).get("index")
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1 + int(response.get("retry_count") or 0)
    return counts


DEFAULT_SAFETY_CAP = 20  # total attempts per question (paid or not): stops infra retry loops
SAFETY_CAP_ENV = "HARNESS_MAX_TOTAL_ATTEMPTS"
PAID_STATUSES = ("success", "model_error")


def safety_cap_from_env() -> int:
    """Total-attempts safety cap: HARNESS_MAX_TOTAL_ATTEMPTS, or DEFAULT_SAFETY_CAP."""
    value = os.environ.get(SAFETY_CAP_ENV, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else DEFAULT_SAFETY_CAP


def paid_attempt_counts(stats_rows: list[dict]) -> dict[int, int]:
    """PAID model attempts per index, from the stats file.

    An attempt is paid if it made at least one model request: each stats row with
    num_llm_requests > 0, plus each in-collector prior attempt (harness.prior_attempts)
    with num_llm_requests > 0. Infra failures before any model turn (e.g. mcp_unavailable
    at setup) write no stats row, or one with no requests, so they don't count.
    """
    counts: dict[int, int] = {}
    for row in stats_rows:
        idx = row.get("index")
        if idx is None:
            continue
        paid = int((row.get("num_llm_requests") or 0) > 0)
        for prior in (row.get("harness") or {}).get("prior_attempts") or []:
            paid += int((prior.get("num_llm_requests") or 0) > 0)
        counts[idx] = counts.get(idx, 0) + paid
    return counts


@dataclass
class QuestionState:
    """Where one question stands under the retry policy."""

    index: int
    status: str | None  # latest row's status (None: no row yet)
    failure_type: str | None
    paid: int  # paid model attempts (the HARNESS_MAX_ATTEMPTS cap)
    total: int  # all attempts, paid or not (the safety cap)
    state: str  # done | retryable | stuck | missing
    reason: str = ""


def harness_states(
    responses: list[dict],
    stats_rows: list[dict],
    max_attempts: int,
    safety_cap: int,
    expected: list[int] | None = None,
) -> dict[int, QuestionState]:
    """Classify every question (the one rule shared by retry, the scripts and the orchestrator).

    - done: latest row is success, or model_error with paid attempts at the cap (scored wrong)
    - retryable: latest row is error/timeout/model_error, under both caps
    - stuck (hard stop): the safety cap was reached without a scorable row, or an
      error/timeout is the latest row at the paid-attempt cap
    - missing: no row yet
    """
    latest: dict[int, dict] = {}
    for response in responses:
        idx = (response.get("metadata") or {}).get("index")
        if idx is not None:
            latest[idx] = response
    totals = attempt_counts(responses)
    paid = paid_attempt_counts(stats_rows)
    scored_rows: dict[int, int] = {}
    for response in responses:
        idx = (response.get("metadata") or {}).get("index")
        if idx is not None and response.get("status") in PAID_STATUSES:
            scored_rows[idx] = scored_rows.get(idx, 0) + 1

    states: dict[int, QuestionState] = {}
    for idx in dict.fromkeys([*(expected or []), *latest]):
        row = latest.get(idx)
        p = max(paid.get(idx, 0), scored_rows.get(idx, 0))
        t = totals.get(idx, 0)
        status = row.get("status") if row else None
        state = QuestionState(idx, status, row.get("failure_type") if row else None, p, t,
                              "missing")
        if row is None:
            state.reason = "no row yet"
        elif status == "success":
            state.state = "done"
        elif status == "model_error" and p >= max_attempts:
            state.state, state.reason = "done", f"model_error at the paid-attempt cap ({p})"
        elif t >= safety_cap:
            state.state = "stuck"
            state.reason = (f"safety cap: {t} attempts ({p} paid) and the latest is still "
                            f"{status}")
        elif status in RETRYABLE_STATUSES and p >= max_attempts:
            state.state = "stuck"
            state.reason = f"{status} is the latest row at the paid-attempt cap ({p})"
        elif status in RETRYABLE_STATUSES:
            state.state = "retryable"
        else:
            state.state, state.reason = "stuck", f"unexpected status {status!r}"
        states[idx] = state
    return states


def filter_responses_by_status(
    responses: list[dict],
    status_filter: Literal["error", "timeout", "model_error", "all"] | None = None,
    indices: set[int] | None = None,
    max_attempts: int | None = None,
    attempts: dict[int, int] | None = None,
    safety_cap: int | None = None,
    totals: dict[int, int] | None = None,
    statuses: tuple[str, ...] = RETRYABLE_STATUSES,
) -> list[dict]:
    """Select the rows to retry: one per index, judged by that index's LATEST row.

    Retry appends rows, and scoring keeps the last row per index, so only the latest row
    decides. An index is selected when its latest row's status is in `statuses` (the harness:
    error, timeout or model_error -- whatever fails is retried; native collectors: error,
    timeout), it matches the status filter ("all" = any of them) OR is in `indices`, and
    it's under `max_attempts` (counted by `attempts`: the harness passes PAID attempts,
    default = attempt_counts) and under `safety_cap` total attempts (`totals`). A success is never re-run, and an index is never
    collected twice in one run. The latest row is returned, in order of first appearance.
    """
    # Default to "all" if neither filter specified
    if status_filter is None and indices is None:
        status_filter = "all"

    latest: dict[int, dict] = {}  # insertion order = first appearance
    for response in responses:
        idx = (response.get("metadata") or {}).get("index")
        if idx is not None:
            latest[idx] = response
    if attempts is None:
        attempts = attempt_counts(responses)
    if totals is None:
        totals = attempt_counts(responses)

    result = []
    for idx, response in latest.items():
        status = response.get("status")
        if status not in statuses:
            continue
        if max_attempts is not None and attempts.get(idx, 0) >= max_attempts:
            continue  # at the cap: the latest row stands
        if safety_cap is not None and totals.get(idx, 0) >= safety_cap:
            continue  # safety cap: never loop forever
        status_match = status_filter == "all" or (status_filter is not None and status == status_filter)
        index_match = bool(indices) and idx in indices
        if status_match or index_match:
            result.append(response)
    return result


def read_completed_indices(output_path: Path) -> set[int]:
    """Read completed question indices from output JSONL (raises ValueError if corrupted).

    Every row counts, whatever its status (success, model_error, error, timeout): resume
    only fills indices that have no row at all; errors are re-attempted by the retry CLI.
    """
    if not output_path.exists():
        return set()

    completed = set()
    try:
        rows = _parse_jsonl(output_path, "checkpoint file")
    except ValueError as e:
        raise ValueError(f"{e}\nCorrupted checkpoint file: {output_path}") from e
    for _, data in rows:
        if "metadata" in data and "index" in data["metadata"]:
            completed.add(data["metadata"]["index"])
    return completed


def generate_output_path(
    input_path: Path,
    prefix: str,
    base_dir: Path | None = None,
) -> Path:
    """Generate timestamped output path (e.g., response-1-20251113_143058.jsonl).

    Args:
        input_path: Input file path to extract suffix from
        prefix: Output filename prefix (e.g., "response")
        base_dir: Output directory (required, no default)

    Returns:
        Path like base_dir/prefix-suffix-timestamp.jsonl
    """
    if base_dir is None:
        raise ValueError("base_dir is required for generate_output_path")

    # Extract number/suffix from input filename (e.g., "questions-1.jsonl" -> "1")
    input_stem = input_path.stem  # "questions-1"

    # Try to extract part after last dash
    parts = input_stem.split("-")
    if len(parts) > 1:
        suffix = parts[-1]  # Get last part after dash
    else:
        suffix = input_stem  # Use full stem if no dash

    # Generate timestamp in YYYYMMDD_HHMMSS format
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Construct output path
    output_filename = f"{prefix}-{suffix}-{timestamp}.jsonl"
    return base_dir / output_filename


# =============================================================================
# Stats File I/O (for API collectors)
# =============================================================================


def derive_stats_path(response_path: Path) -> Path:
    """Derive stats file path from response file path.

    Examples:
        response-50.jsonl -> response-stats-50.jsonl
        response-50-20251128.jsonl -> response-stats-50-20251128.jsonl
    """
    stem = response_path.stem  # "response-50" or "response-50-20251128"

    # Insert "-stats" after "response"
    if stem.startswith("response-"):
        new_stem = "response-stats-" + stem[9:]  # len("response-") = 9
    else:
        new_stem = stem + "-stats"

    return response_path.parent / f"{new_stem}.jsonl"
