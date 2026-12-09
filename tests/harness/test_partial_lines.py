"""A crash mid-write can leave a partial last line: readers tolerate it, writers repair it."""

import json

import pytest

from finretrieval_v2.harness.collection.io import (
    load_jsonl_rows,
    load_responses_from_jsonl,
    read_completed_indices,
    repair_jsonl_tail,
)


def _row(i, status="success"):
    return json.dumps({"status": status, "metadata": {"index": i}})


def test_truncated_last_response_line_is_skipped_with_a_warning(tmp_path):
    path = tmp_path / "response-x.jsonl"
    path.write_text(_row(1) + "\n" + _row(2) + "\n" + '{"status": "succ')

    with pytest.warns(UserWarning, match="truncated"):
        assert read_completed_indices(path) == {1, 2}
    with pytest.warns(UserWarning, match="truncated"):
        assert len(load_responses_from_jsonl(path)) == 2
    with pytest.warns(UserWarning):
        assert len(load_jsonl_rows(path)) == 2


def test_malformed_line_in_the_middle_still_raises(tmp_path):
    path = tmp_path / "response-x.jsonl"
    path.write_text(_row(1) + "\n{broken\n" + _row(2) + "\n")

    with pytest.raises(ValueError):
        read_completed_indices(path)
    with pytest.raises(ValueError):
        load_responses_from_jsonl(path)


def test_repair_drops_a_truncated_last_line(tmp_path):
    path = tmp_path / "response-x.jsonl"
    path.write_text(_row(1) + "\n" + '{"status": "succ')

    assert repair_jsonl_tail(path) == "dropped"
    assert path.read_text() == _row(1) + "\n"


def test_repair_adds_a_missing_trailing_newline(tmp_path):
    stats = tmp_path / "response-stats-x.jsonl"
    stats.write_text(json.dumps({"index": 1}) + "\n" + json.dumps({"index": 2}))

    assert repair_jsonl_tail(stats) == "newline"
    with stats.open("a") as f:
        f.write(json.dumps({"index": 3}) + "\n")
    assert [r["index"] for r in load_jsonl_rows(stats)] == [1, 2, 3]


def test_repair_leaves_good_and_missing_files_alone(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text(_row(1) + "\n")
    assert repair_jsonl_tail(good) is None and good.read_text() == _row(1) + "\n"
    assert repair_jsonl_tail(tmp_path / "missing.jsonl") is None


def test_collect_cli_repairs_harness_files_before_appending(tmp_path, monkeypatch):
    import sys

    from finretrieval_v2.harness.cli import collect as collect_cli

    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"index": 0, "question": "q", "fundamental_id": 1}) + "\n")
    output = tmp_path / "response-1.jsonl"
    output.write_text(_row(0) + "\n" + '{"status"')
    stats = tmp_path / "response-stats-1.jsonl"
    stats.write_text(json.dumps({"index": 0, "harness": {"model_alias": "opus-5.5",
                                                         "arm": "mcp"}}))
    monkeypatch.setattr(sys, "argv", ["collect.py", "harness", "--input", str(questions),
                                      "--output", str(output), "--resume"])

    collect_cli.parse_args()

    assert output.read_text() == _row(0) + "\n"
    assert stats.read_text().endswith("\n")
