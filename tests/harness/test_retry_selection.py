"""Retry selects each index at most once, by its LATEST row (error/timeout/model_error), under the cap."""

import pytest

from finretrieval_v2.harness.collection.io import (
    DEFAULT_MAX_ATTEMPTS,
    attempt_counts,
    filter_responses_by_status,
    max_attempts_from_env,
)


def _row(index: int, status: str, attempt: int = 0) -> dict:
    return {"question": f"q{index}", "status": status, "metadata": {"index": index},
            "attempt": attempt}


def _picked(rows, **kwargs):
    return [(r["metadata"]["index"], r["status"]) for r in filter_responses_by_status(rows, **kwargs)]


ROWS = [_row(3, "error"), _row(7, "error"), _row(9, "success"), _row(3, "timeout", 1),
        _row(7, "success", 1), _row(5, "timeout"), _row(5, "error", 1)]


def test_all_selects_latest_failure_once_per_index():
    assert _picked(ROWS, status_filter="all") == [(3, "timeout"), (5, "error")]


def test_selected_row_is_the_latest_attempt():
    picked = filter_responses_by_status(ROWS, status_filter="all")
    assert [r["attempt"] for r in picked] == [1, 1]


def test_status_filter_matches_latest_status_only():
    assert _picked(ROWS, status_filter="timeout") == [(3, "timeout")]
    assert _picked(ROWS, status_filter="error") == [(5, "error")]


def test_success_after_error_is_never_reselected():
    rows = [_row(7, "error"), _row(7, "success")]
    for f in ("all", "error", "timeout"):
        assert _picked(rows, status_filter=f) == []
    assert _picked(rows, indices={7}) == []


def test_indices_select_only_latest_failures_once():
    assert _picked(ROWS, indices={3, 7, 9}) == [(3, "timeout")]


def test_indices_or_filter_union_without_duplicates():
    assert _picked(ROWS, status_filter="error", indices={3}) == [(3, "timeout"), (5, "error")]


def test_never_selects_index_whose_latest_is_success():
    rows = [_row(1, "error"), _row(1, "model_error"), _row(1, "success")]
    for f in ("all", "error", "timeout", "model_error"):
        assert _picked(rows, status_filter=f) == []
    assert _picked(rows, indices={1}) == []


def test_latest_model_error_is_selected_by_all_and_model_error():
    rows = [_row(1, "error"), _row(1, "model_error")]
    assert _picked(rows, status_filter="all") == [(1, "model_error")]
    assert _picked(rows, status_filter="model_error") == [(1, "model_error")]
    assert _picked(rows, status_filter="error") == []


def test_attempt_cap_stops_selection():
    rows = [_row(1, "error"), _row(1, "timeout"), _row(1, "model_error"),
            _row(2, "model_error"), _row(3, "error")]
    assert _picked(rows, status_filter="all", max_attempts=3) == [(2, "model_error"), (3, "error")]
    assert _picked(rows, status_filter="all", max_attempts=4) == [
        (1, "model_error"), (2, "model_error"), (3, "error")]
    assert _picked(rows, indices={1}, max_attempts=3) == []


def test_in_collector_retries_count_toward_the_cap():
    rows = [{**_row(1, "model_error"), "retry_count": 2}, _row(2, "model_error")]
    assert attempt_counts(rows) == {1: 3, 2: 1}
    assert _picked(rows, status_filter="all", max_attempts=3) == [(2, "model_error")]


def test_default_cap_comes_from_env(monkeypatch):
    monkeypatch.delenv("HARNESS_MAX_ATTEMPTS", raising=False)
    assert max_attempts_from_env() == DEFAULT_MAX_ATTEMPTS == 5
    monkeypatch.setenv("HARNESS_MAX_ATTEMPTS", "3")
    assert max_attempts_from_env() == 3


def test_rows_without_index_are_ignored():
    rows = [{"question": "q", "status": "error", "metadata": {}}, _row(2, "error")]
    assert _picked(rows, status_filter="all") == [(2, "error")]
