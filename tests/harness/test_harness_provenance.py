"""Guard against retry/resume silently mixing arms or models into one stats file."""

import json
from pathlib import Path

import pytest

from finretrieval_v2.harness.collection.collectors.harness.provenance import check_harness_file_matches


def _write_stats(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _row(alias: str, arm: str) -> dict:
    return {"index": 0, "harness": {"model_alias": alias, "arm": arm}}


def test_noop_when_file_missing(tmp_path):
    check_harness_file_matches(tmp_path / "does-not-exist.jsonl", alias="opus-5.5", arm="mcp")


def test_noop_when_no_harness_rows(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [{"index": 0}, {"index": 1}])

    check_harness_file_matches(path, alias="opus-5.5", arm="mcp")


def test_passes_on_match(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_row("opus-5.5", "mcp")])

    check_harness_file_matches(path, alias="opus-5.5", arm="mcp")


def test_raises_on_arm_mismatch(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_row("gpt-6-sol", "webonly")])

    with pytest.raises(ValueError, match="arm=webonly model=gpt-6-sol"):
        check_harness_file_matches(path, alias="gpt-6-sol", arm="mcp")


def test_raises_on_model_mismatch(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_row("gpt-6-sol", "mcp")])

    with pytest.raises(ValueError, match="model=gpt-6-sol"):
        check_harness_file_matches(path, alias="opus-5.5", arm="mcp")


def test_uses_last_harness_row(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(
        path,
        [
            _row("gpt-6-sol", "webonly"),
            _row("opus-5.5", "mcp"),
        ],
    )

    # Matches the LAST row, not the first
    check_harness_file_matches(path, alias="opus-5.5", arm="mcp")

    with pytest.raises(ValueError, match="arm=mcp model=opus-5.5"):
        check_harness_file_matches(path, alias="gpt-6-sol", arm="webonly")


def test_skips_truncated_final_line(tmp_path):
    """A crash mid-write can leave a partial JSON line as the last line of the stats file;
    that must not block --resume/retry, and the last VALID harness row should still be used."""
    path = tmp_path / "response-stats-1.jsonl"
    with path.open("w") as f:
        f.write(json.dumps(_row("opus-5.5", "mcp")) + "\n")
        f.write('{"index": 1, "harness": {"model_alias": "opus-5.5", "arm"')  # truncated, no newline

    # Should not raise on the malformed trailing line, and should still match on the
    # last complete row.
    check_harness_file_matches(path, alias="opus-5.5", arm="mcp")

    with pytest.raises(ValueError, match="arm=mcp model=opus-5.5"):
        check_harness_file_matches(path, alias="gpt-6-sol", arm="webonly")


def _search_row(alias: str, arm: str, backend: str, search_model: str | None = None) -> dict:
    harness = {"model_alias": alias, "arm": arm, "search_backend": backend}
    if search_model:
        harness["search_model"] = search_model
    return {"index": 0, "harness": harness}


def test_rows_without_search_backend_count_as_tavily(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_row("opus-5.5", "mcp")])

    check_harness_file_matches(path, alias="opus-5.5", arm="mcp", search_backend="tavily")
    with pytest.raises(ValueError, match="search_backend=tavily"):
        check_harness_file_matches(
            path, alias="opus-5.5", arm="mcp", search_backend="openai", search_model="gpt-6-luna"
        )


def test_raises_on_search_backend_mismatch(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_search_row("opus-5.5", "mcp", "openai", "gpt-6-luna")])

    with pytest.raises(ValueError, match="search_backend=openai search_model=gpt-6-luna"):
        check_harness_file_matches(path, alias="opus-5.5", arm="mcp")  # default tavily


def test_raises_on_search_model_mismatch(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_search_row("opus-5.5", "mcp", "openai", "gpt-6-luna")])

    check_harness_file_matches(
        path, alias="opus-5.5", arm="mcp", search_backend="openai", search_model="gpt-6-luna"
    )
    with pytest.raises(ValueError, match="search_model=gpt-6-sol"):
        check_harness_file_matches(
            path, alias="opus-5.5", arm="mcp", search_backend="openai", search_model="gpt-6-sol"
        )


def test_search_model_ignored_for_tavily(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_search_row("opus-5.5", "mcp", "tavily")])

    check_harness_file_matches(
        path, alias="opus-5.5", arm="mcp", search_backend="tavily", search_model="gpt-6-luna"
    )


# --- search depth ---


def _depth_row(depth: str | None) -> dict:
    row = _search_row("opus-5.5", "webonly", "openai", "gpt-6-luna")
    if depth is not None:
        row["harness"]["search_depth"] = depth
    return row


def test_raises_on_search_depth_mismatch(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_depth_row("basic")])
    kw = {"alias": "opus-5.5", "arm": "webonly", "search_backend": "openai",
          "search_model": "gpt-6-luna"}

    check_harness_file_matches(path, **kw, search_depth="basic")
    with pytest.raises(ValueError, match="search_depth=basic"):
        check_harness_file_matches(path, **kw)  # default deep
    with pytest.raises(ValueError, match="search_depth=basic"):
        check_harness_file_matches(path, **kw, search_depth="deep")


def test_openai_rows_without_search_depth_count_as_deep(tmp_path):
    path = tmp_path / "response-stats-1.jsonl"
    _write_stats(path, [_depth_row(None)])
    kw = {"alias": "opus-5.5", "arm": "webonly", "search_backend": "openai",
          "search_model": "gpt-6-luna"}

    check_harness_file_matches(path, **kw, search_depth="deep")
    with pytest.raises(ValueError, match="search_depth=deep"):
        check_harness_file_matches(path, **kw, search_depth="basic")
