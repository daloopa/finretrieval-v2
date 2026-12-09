"""collect/retry CLI harness guards: bad --model, and --resume/retry against a
mismatched arm/model stats file. Exercises parse_args() directly (argparse's
parser.error() calls sys.exit(2) on failure, so a passing case is "did not raise")."""

import json
import sys
from pathlib import Path

from finretrieval_v2.harness.cli import collect as collect_cli
from finretrieval_v2.harness.cli import retry as retry_cli


def _write_questions(path: Path) -> None:
    path.write_text(json.dumps({"index": 0, "question": "q", "fundamental_id": 1}) + "\n")


def _write_stats(path: Path, alias: str, arm: str) -> None:
    row = {"index": 0, "harness": {"model_alias": alias, "arm": arm}}
    path.write_text(json.dumps(row) + "\n")


def test_collect_resume_accepts_model_id_matching_aliased_stats_file(tmp_path, monkeypatch):
    """--model claude-opus-5-5 (a model ID) must match a file recorded under its alias
    (opus-5.5): the guard canonicalizes via find_model_config before comparing."""
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    output = tmp_path / "response-1.jsonl"
    output.write_text("")
    stats = tmp_path / "response-stats-1.jsonl"
    _write_stats(stats, alias="opus-5.5", arm="mcp")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect.py",
            "harness",
            "--input",
            str(questions),
            "--output",
            str(output),
            "--resume",
            "--model",
            "claude-opus-5-5",  # model ID that resolves to the "opus-5.5" alias
        ],
    )

    args = collect_cli.parse_args()  # must not raise SystemExit

    assert args.model == "claude-opus-5-5"


def test_retry_accepts_model_id_matching_aliased_stats_file(tmp_path, monkeypatch):
    """Same canonicalization, exercised through retry's guard."""
    responses = tmp_path / "response-1.jsonl"
    responses.write_text(
        json.dumps({"index": 0, "status": "error", "metadata": {"index": 0}}) + "\n"
    )
    stats = tmp_path / "response-stats-1.jsonl"
    _write_stats(stats, alias="opus-5.5", arm="mcp")

    monkeypatch.setattr(
        sys,
        "argv",
        ["retry.py", "harness", "--input", str(responses), "--model", "claude-opus-5-5"],
    )

    args = retry_cli.parse_args()  # must not raise SystemExit

    assert args.model == "claude-opus-5-5"


# --- --search-backend / --search-model (harness subcommand only) ---

import pytest  # noqa: E402


def _harness_row(backend: str, search_model: str | None = None) -> str:
    harness = {"model_alias": "opus-5.5", "arm": "mcp", "search_backend": backend}
    if search_model:
        harness["search_model"] = search_model
    return json.dumps({"index": 0, "harness": harness}) + "\n"


def _collect_argv(questions, output, *extra):
    return ["collect.py", "harness", "--input", str(questions), "--output", str(output), *extra]


def test_collect_search_flags_default_to_tavily(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(questions, tmp_path / "r.jsonl"))

    args = collect_cli.parse_args()

    assert (args.search_backend, args.search_model) == ("tavily", "gpt-6-luna")
    assert args.search_model_alias is None


def test_collect_parses_openai_search_backend(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / "r-oaisearch.jsonl", "--search-backend", "openai",
        "--search-model", "gpt-6-luna",
    ))

    args = collect_cli.parse_args()

    assert args.search_backend == "openai"
    assert args.search_model_alias == "gpt-6-luna"


def test_collect_rejects_non_openai_search_model(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / "r-oaisearch.jsonl", "--search-backend", "openai",
        "--search-model", "opus-5.5",
    ))

    with pytest.raises(SystemExit):
        collect_cli.parse_args()


def test_search_flags_only_on_harness_subcommand(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", [
        "collect.py", "agent-openai", "--input", str(questions), "--search-backend", "openai",
    ])

    with pytest.raises(SystemExit):
        collect_cli.parse_args()


def test_collect_resume_refuses_backend_mismatch(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    output = tmp_path / "response-oaisearch-1.jsonl"
    output.write_text("")
    (tmp_path / "response-stats-oaisearch-1.jsonl").write_text(_harness_row("tavily"))
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, output, "--resume", "--model", "opus-5.5", "--search-backend", "openai"
    ))

    with pytest.raises(SystemExit):
        collect_cli.parse_args()


@pytest.mark.parametrize(("backend", "name"), [
    ("openai", "response-harness-opus-5.5-60.jsonl"),
    ("tavily", "response-harness-opus-5.5-oaisearch-60.jsonl"),
])
def test_collect_refuses_output_name_that_contradicts_backend(backend, name, tmp_path,
                                                             monkeypatch, capsys):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / name, "--search-backend", backend
    ))

    with pytest.raises(SystemExit):
        collect_cli.parse_args()
    assert "-oaisearch" in capsys.readouterr().err


def test_collect_accepts_matching_output_names(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    for backend, name in [("openai", "response-harness-opus-5.5-webonly-oaisearch-60.jsonl"),
                          ("tavily", "response-harness-opus-5.5-webonly-60.jsonl")]:
        monkeypatch.setattr(sys, "argv", _collect_argv(
            questions, tmp_path / name, "--search-backend", backend
        ))
        assert collect_cli.parse_args().search_backend == backend


def test_collect_default_output_not_name_checked(tmp_path, monkeypatch):
    """Only an explicit --output is checked (the auto-generated name has no target)."""
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", [
        "collect.py", "harness", "--input", str(questions), "--search-backend", "openai",
    ])
    monkeypatch.chdir(tmp_path)

    assert collect_cli.parse_args().search_backend == "openai"


def test_retry_refuses_backend_mismatch_and_accepts_match(tmp_path, monkeypatch):
    responses = tmp_path / "response-1.jsonl"
    responses.write_text(
        json.dumps({"index": 0, "status": "error", "metadata": {"index": 0}}) + "\n"
    )
    (tmp_path / "response-stats-1.jsonl").write_text(_harness_row("openai", "gpt-6-luna"))
    base = ["retry.py", "harness", "--input", str(responses), "--model", "opus-5.5"]

    monkeypatch.setattr(sys, "argv", base)  # default tavily vs file's openai
    with pytest.raises(SystemExit):
        retry_cli.parse_args()

    monkeypatch.setattr(sys, "argv", [*base, "--search-backend", "openai"])
    args = retry_cli.parse_args()
    assert (args.search_backend, args.search_model_alias) == ("openai", "gpt-6-luna")


def test_retry_accepts_model_error_filter_and_max_attempts(tmp_path, monkeypatch):
    responses = tmp_path / "response-1.jsonl"
    responses.write_text(
        json.dumps({"index": 0, "status": "model_error", "metadata": {"index": 0}}) + "\n"
    )
    monkeypatch.delenv("HARNESS_MAX_ATTEMPTS", raising=False)
    monkeypatch.setattr(sys, "argv", ["retry.py", "harness", "--input", str(responses),
                                      "--filter", "model_error"])
    args = retry_cli.parse_args()
    assert (args.filter, args.max_attempts) == ("model_error", 5)

    monkeypatch.setenv("HARNESS_MAX_ATTEMPTS", "3")
    monkeypatch.setattr(sys, "argv", ["retry.py", "harness", "--input", str(responses)])
    assert retry_cli.parse_args().max_attempts == 3

    monkeypatch.setattr(sys, "argv", ["retry.py", "harness", "--input", str(responses),
                                      "--max-attempts", "2"])
    assert retry_cli.parse_args().max_attempts == 2


def _stats(i, llm, priors=()):
    return {"index": i, "num_llm_requests": llm,
            "harness": {"prior_attempts": [{"num_llm_requests": n} for n in priors]}}


def test_harness_retry_clamps_in_collector_retries_to_the_remaining_paid_attempts():
    rows = [{"status": "model_error", "metadata": {"index": 0}, "retry_count": 2},
            {"status": "error", "metadata": {"index": 1}}]
    stats = [_stats(0, 3, priors=[2, 2])]  # index 0: 3 paid attempts; index 1: infra, none
    selected, retries = retry_cli.select_for_retry(
        "harness", rows, stats, "all", None, 3, max_attempts=5, safety_cap=20)
    assert [r["metadata"]["index"] for r in selected] == [0, 1]
    assert retries == 1  # index 0 has 2 paid attempts left: this pass + 1 retry


def test_harness_retry_skips_questions_at_the_paid_cap():
    rows = [{"status": "model_error", "metadata": {"index": 0}}] * 3
    stats = [_stats(0, 2)] * 3
    selected, _ = retry_cli.select_for_retry("harness", rows, stats, "all", None, 1, 3, 20)
    assert selected == []


def test_job_lock_is_exclusive(tmp_path):
    from finretrieval_v2.harness.collection.collectors.harness.cli_args import JobLockedError, acquire_job_lock

    lock = tmp_path / "job.lock"
    held = acquire_job_lock(lock)
    try:
        with pytest.raises(JobLockedError):
            acquire_job_lock(lock)
    finally:
        held.close()
    acquire_job_lock(lock).close()  # free again once released


def test_collect_harness_refuses_a_held_job_lock(tmp_path, monkeypatch):
    from finretrieval_v2.harness.collection.collectors.harness.cli_args import acquire_job_lock

    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    lock = tmp_path / "job.lock"
    held = acquire_job_lock(lock)
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / "r.jsonl", "--job-lock", str(lock)))
    try:
        with pytest.raises(SystemExit) as info:
            collect_cli.parse_args()
        assert info.value.code == 3
    finally:
        held.close()


# --- search depth ---


def test_collect_search_depth_defaults_to_deep_and_parses_basic(tmp_path, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(questions, tmp_path / "r.jsonl"))
    assert collect_cli.parse_args().search_depth == "deep"

    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / "response-harness-opus-5.5-webonly-oaisearch-basic-60.jsonl",
        "--search-backend", "openai", "--search-depth", "basic",
    ))
    assert collect_cli.parse_args().search_depth == "basic"


def test_basic_depth_needs_the_openai_backend(tmp_path, monkeypatch, capsys):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / "r.jsonl", "--search-depth", "basic"))

    with pytest.raises(SystemExit):
        collect_cli.parse_args()
    assert "--search-depth basic" in capsys.readouterr().err


@pytest.mark.parametrize(("depth", "name"), [
    ("basic", "response-harness-opus-5.5-webonly-oaisearch-60.jsonl"),
    ("deep", "response-harness-opus-5.5-webonly-oaisearch-basic-60.jsonl"),
])
def test_collect_refuses_output_name_that_contradicts_depth(depth, name, tmp_path, monkeypatch,
                                                           capsys):
    questions = tmp_path / "questions.jsonl"
    _write_questions(questions)
    monkeypatch.setattr(sys, "argv", _collect_argv(
        questions, tmp_path / name, "--search-backend", "openai", "--search-depth", depth))

    with pytest.raises(SystemExit):
        collect_cli.parse_args()
    assert "-oaisearch-basic" in capsys.readouterr().err


def test_retry_refuses_depth_mismatch_and_accepts_match(tmp_path, monkeypatch):
    responses = tmp_path / "response-1.jsonl"
    responses.write_text(
        json.dumps({"index": 0, "status": "error", "metadata": {"index": 0}}) + "\n"
    )
    row = {"index": 0, "harness": {"model_alias": "opus-5.5", "arm": "mcp",
                                   "search_backend": "openai", "search_model": "gpt-6-luna",
                                   "search_depth": "basic"}}
    (tmp_path / "response-stats-1.jsonl").write_text(json.dumps(row) + "\n")
    base = ["retry.py", "harness", "--input", str(responses), "--model", "opus-5.5",
            "--search-backend", "openai"]

    monkeypatch.setattr(sys, "argv", base)  # default deep vs the file's basic
    with pytest.raises(SystemExit):
        retry_cli.parse_args()

    monkeypatch.setattr(sys, "argv", [*base, "--search-depth", "basic"])
    assert retry_cli.parse_args().search_depth == "basic"
