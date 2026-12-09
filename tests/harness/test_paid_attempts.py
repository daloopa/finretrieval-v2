"""Paid model attempts count toward the cap; infra failures don't (but a safety cap stops loops)."""

import json
import sys

import pytest

from finretrieval_v2.harness.collection.io import (
    DEFAULT_SAFETY_CAP,
    filter_responses_by_status,
    harness_states,
    paid_attempt_counts,
    safety_cap_from_env,
)


def _row(i, status, retry_count=0):
    return {"question": f"q{i}", "status": status, "metadata": {"index": i},
            "retry_count": retry_count}


def _stats(i, llm, prior=()):
    return {"index": i, "num_llm_requests": llm,
            "harness": {"prior_attempts": [{"num_llm_requests": n} for n in prior]}}


def test_paid_attempts_come_from_model_turns():
    stats = [_stats(1, 3), _stats(1, 0), _stats(1, 5, prior=[2, 0]), _stats(2, 0)]
    assert paid_attempt_counts(stats) == {1: 3, 2: 0}


def test_infra_errors_do_not_burn_the_cap():
    # 6 mcp_unavailable rows (no stats at all), then still retryable under a cap of 5
    rows = [_row(1, "error") for _ in range(6)]
    states = harness_states(rows, [], max_attempts=5, safety_cap=20)
    assert states[1].state == "retryable" and states[1].paid == 0 and states[1].total == 6


def test_model_error_at_the_paid_cap_is_done():
    rows = [_row(1, "model_error") for _ in range(3)]
    stats = [_stats(1, 4) for _ in range(3)]
    states = harness_states(rows, stats, max_attempts=3, safety_cap=20)
    assert states[1].state == "done" and states[1].paid == 3


def test_paid_count_is_at_least_the_scored_rows_without_stats():
    rows = [_row(1, "model_error"), _row(1, "model_error")]
    states = harness_states(rows, [], max_attempts=2, safety_cap=20)
    assert states[1].paid == 2 and states[1].state == "done"


def test_safety_cap_stops_infra_loops_with_a_clear_reason():
    rows = [_row(1, "error") for _ in range(20)]
    states = harness_states(rows, [], max_attempts=5, safety_cap=20)
    assert states[1].state == "stuck"
    assert "safety cap" in states[1].reason and "20" in states[1].reason


def test_error_at_the_paid_cap_is_stuck():
    rows = [_row(1, "model_error"), _row(1, "model_error"), _row(1, "error")]
    stats = [_stats(1, 2), _stats(1, 2), _stats(1, 1)]  # the error had a paid model turn
    states = harness_states(rows, stats, max_attempts=3, safety_cap=20)
    assert states[1].state == "stuck" and "paid-attempt cap" in states[1].reason


def test_in_collector_retries_count_toward_total_and_paid_priors():
    rows = [_row(1, "model_error", retry_count=2)]
    stats = [_stats(1, 3, prior=[3, 0])]  # final + one paid prior + one infra prior
    states = harness_states(rows, stats, max_attempts=5, safety_cap=20)
    assert (states[1].paid, states[1].total) == (2, 3)


def test_expected_indices_without_rows_are_missing():
    states = harness_states([_row(1, "success")], [], 5, 20, expected=[1, 2])
    assert states[2].state == "missing" and states[1].state == "done"


def test_selection_uses_paid_counts_and_safety_cap():
    rows = [_row(1, "error"), _row(1, "error"), _row(1, "error"), _row(2, "model_error")]
    paid = {1: 0, 2: 3}
    totals = {1: 3, 2: 1}
    picked = filter_responses_by_status(rows, "all", max_attempts=3, attempts=paid,
                                        safety_cap=20, totals=totals)
    assert [r["metadata"]["index"] for r in picked] == [1]
    picked = filter_responses_by_status(rows, "all", max_attempts=3, attempts=paid,
                                        safety_cap=3, totals=totals)
    assert picked == []


def test_safety_cap_default_and_env(monkeypatch):
    monkeypatch.delenv("HARNESS_MAX_TOTAL_ATTEMPTS", raising=False)
    assert safety_cap_from_env() == DEFAULT_SAFETY_CAP == 20
    monkeypatch.setenv("HARNESS_MAX_TOTAL_ATTEMPTS", "7")
    assert safety_cap_from_env() == 7


# --- the shared CLI helper (used by harness_retry.sh) ---
