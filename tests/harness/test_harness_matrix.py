"""Harness matrix orchestrator: sharding, manifest, admission caps, resume, merge (no API)."""

import asyncio
import json
import shlex
import sys
from pathlib import Path

import pytest

from finretrieval_v2.harness.orchestration.harness_matrix import (
    Config,
    Job,
    Limits,
    ManifestMismatchError,
    Orchestrator,
    RunDir,
    can_admit,
    canonical_paths,
    collect_command,
    job_budgets,
    merge,
    parse_qsets,
    prepare_run_dir,
    progress,
    retry_command,
    shard_lines,
    validate_limits,
)

FAKE_CLI = Path(__file__).with_name("fake_cli.py")


def _questions(tmp_path, n=6) -> Path:
    path = tmp_path / "questions-sample10.jsonl"
    path.write_text("".join(json.dumps({"index": i * 10, "question": f"q{i}"}) + "\n"
                            for i in range(n)))
    return path


def _config(tmp_path, **kw) -> Config:
    defaults = {
        "run_dir": tmp_path / "run", "models": ["opus-5.5", "gpt-6-sol"],
        "arms": ["mcp", "webonly"], "qsets": ["sample"], "qset_name": "sample",
        "input": str(_questions(tmp_path)), "search_backend": "openai", "shards": 2,
        "max_attempts": 3, "safety_cap": 5,
        "limits": Limits(relaunch_backoff_s=0, max_relaunches=1, retry_backoff_s=0),
        "command_prefix": [sys.executable, str(FAKE_CLI)], "refresh_command": None,
        "repo_root": tmp_path,  # never the real repo: merges and scores land in tmp
    }
    defaults.update(kw)
    return Config(**defaults)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    log = tmp_path / "invocations.log"
    monkeypatch.setenv("FAKE_LOG", str(log))
    for var in ("FAKE_CRASH", "FAKE_MODEL_ERROR", "FAKE_ALWAYS_FAIL", "FAKE_ERROR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # canonical data/ paths land in tmp
    return log


# --- sharding / parsing ---


def test_shards_are_deterministic_by_position():
    lines = [f"l{i}" for i in range(7)]
    assert shard_lines(lines, 3) == [["l0", "l3", "l6"], ["l1", "l4"], ["l2", "l5"]]
    assert shard_lines(lines, 3) == shard_lines(lines, 3)


def test_parse_qsets():
    assert parse_qsets("52-55") == ["52", "53", "54", "55"]
    assert parse_qsets("52,60") == ["52", "60"]
    assert parse_qsets("sample") == ["sample"]


def test_manifest_records_shard_assignment_and_inputs(tmp_path):
    config = _config(tmp_path)
    manifest = prepare_run_dir(config)

    assert manifest["shards"]["sample"] == {"0": [0, 20, 40], "1": [10, 30, 50]}
    assert manifest["harness_version"] == "1.6.0"
    assert manifest["identity"]["search_backend"] == "openai"
    shard0 = RunDir(config.run_dir).shard_input("sample", 0).read_text().splitlines()
    assert [json.loads(line)["index"] for line in shard0] == [0, 20, 40]


# --- manifest mismatch ---


def test_resume_with_different_config_is_refused(tmp_path):
    prepare_run_dir(_config(tmp_path))

    with pytest.raises(ManifestMismatchError, match="shards"):
        prepare_run_dir(_config(tmp_path, shards=3))
    with pytest.raises(ManifestMismatchError, match="search_backend"):
        prepare_run_dir(_config(tmp_path, search_backend="tavily"))


def test_force_resume_is_recorded(tmp_path):
    prepare_run_dir(_config(tmp_path))
    manifest = prepare_run_dir(_config(tmp_path, max_attempts=4), force=True)
    assert "max_attempts" in manifest["forced_resumes"][0]["differences"][0]


def test_limits_may_change_on_resume(tmp_path):
    prepare_run_dir(_config(tmp_path))
    manifest = prepare_run_dir(_config(tmp_path, limits=Limits(max_jobs=3)))
    assert manifest["limits"]["max_jobs"] == 3


def test_harness_version_change_is_refused(tmp_path, monkeypatch):
    import finretrieval_v2.harness.orchestration.harness_matrix as hm

    prepare_run_dir(_config(tmp_path))
    monkeypatch.setattr(hm, "harness_version", lambda: "9.9.9")
    with pytest.raises(ManifestMismatchError, match="HARNESS_VERSION"):
        prepare_run_dir(_config(tmp_path))


def test_changed_question_file_is_refused(tmp_path):
    prepare_run_dir(_config(tmp_path))
    again = _config(tmp_path)  # (re)writes the questions file, then we change it
    Path(again.input).write_text(Path(again.input).read_text() + '{"index": 99}\n')
    with pytest.raises(ManifestMismatchError, match="question files"):
        prepare_run_dir(again)


# --- admission arithmetic ---


def test_job_budgets_by_provider_arm_and_backend(tmp_path):
    config = _config(tmp_path, limits=Limits(concurrency=3))
    assert job_budgets(Job("opus-5.5", "mcp", "s", 0), config) == {
        "jobs": 1, "anthropic": 3, "search_proxy": 3, "mcp": 3}
    assert job_budgets(Job("deepseek-v4-flash-0731", "webonly", "s", 0), config) == {
        "jobs": 1, "openrouter": 3, "search_proxy": 3}
    tavily = _config(tmp_path, search_backend="tavily", limits=Limits(concurrency=3))
    assert "search_proxy" not in job_budgets(Job("gpt-6-sol", "webonly", "s", 0), tavily)


def test_caps_bound_questions_in_flight(tmp_path):
    config = _config(tmp_path, limits=Limits(concurrency=2, anthropic=4, mcp=4,
                                             search_proxy=6, max_jobs=10))
    opus_mcp = Job("opus-5.5", "mcp", "s", 0)
    gpt_web = Job("gpt-6-sol", "webonly", "s", 0)

    assert can_admit(opus_mcp, {}, config)
    assert not can_admit(opus_mcp, {"anthropic": 4}, config)  # provider full
    assert not can_admit(opus_mcp, {"mcp": 3}, config)  # 3 + 2 > 4 MCP sessions
    assert not can_admit(gpt_web, {"search_proxy": 5}, config)  # shared proxy full
    assert can_admit(gpt_web, {"anthropic": 4, "mcp": 4, "search_proxy": 4}, config)
    assert not can_admit(gpt_web, {"jobs": 10}, config)


def test_limits_that_can_never_fit_a_job_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="limits too small"):
        validate_limits(_config(tmp_path, limits=Limits(concurrency=4, mcp=2)))


def test_scheduler_never_exceeds_the_caps(tmp_path, fake_env):
    config = _config(tmp_path, models=["opus-5.5", "opus-5", "gpt-6-sol"],
                     limits=Limits(concurrency=2, anthropic=2, mcp=2, max_relaunches=0,
                                   relaunch_backoff_s=0, retry_backoff_s=0))
    manifest = prepare_run_dir(config)
    orchestrator = Orchestrator(config, manifest)
    peak: dict[str, int] = {}
    original = orchestrator._acquire

    def tracking_acquire(job):
        original(job)
        for name, value in orchestrator.in_use.items():
            peak[name] = max(peak.get(name, 0), value)

    orchestrator._acquire = tracking_acquire
    result = asyncio.run(orchestrator.run_all())

    assert not result["failed"] and not result["pending"]
    assert peak["anthropic"] <= 2 and peak["mcp"] <= 2


# --- commands ---


def test_commands_carry_arm_search_and_resume_flags(tmp_path):
    config = _config(tmp_path)
    run = RunDir(config.run_dir)
    job = Job("opus-5.5", "webonly", "sample", 1)

    collect = collect_command(job, config, run)
    retry = retry_command(job, config, run)

    assert collect[2:4] == ["finretrieval_v2.harness.cli.collect", "harness"]
    assert "--no-mcp" in collect and "--resume" in collect
    assert collect[collect.index("--search-model") + 1] == "gpt-6-luna"
    assert collect[collect.index("--output") + 1].endswith(
        "response-harness-opus-5.5-webonly-oaisearch-sample-s1.jsonl")
    assert retry[retry.index("--max-attempts") + 1] == "3"
    assert "--no-mcp" in retry


# --- run / resume ---


def _invocations(log: Path) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


def test_full_run_completes_every_job(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_MODEL_ERROR", "20")  # first attempt fails, retry succeeds
    config = _config(tmp_path)
    manifest = prepare_run_dir(config)

    result = asyncio.run(Orchestrator(config, manifest).run_all())

    assert len(result["done"]) == 2 * 2 * 2 and not result["failed"]
    calls = _invocations(fake_env)
    assert sum(c.startswith("finretrieval_v2.harness.cli.collect") for c in calls) == 8
    assert sum(c.startswith("finretrieval_v2.harness.cli.retry") for c in calls) == 4  # shard 0 jobs only


def test_resume_only_reruns_incomplete_work(tmp_path, fake_env, monkeypatch):
    config = _config(tmp_path, limits=Limits(max_relaunches=0, relaunch_backoff_s=0, retry_backoff_s=0))
    manifest = prepare_run_dir(config)
    monkeypatch.setenv("FAKE_CRASH", "1")  # every collect writes 1 row then dies
    first = asyncio.run(Orchestrator(config, manifest).run_all())
    assert len(first["failed"]) == 8

    monkeypatch.delenv("FAKE_CRASH")
    fake_env.write_text("")
    second = asyncio.run(Orchestrator(config, prepare_run_dir(config)).run_all())

    assert len(second["done"]) == 8 and not second["failed"]
    calls = _invocations(fake_env)
    assert sum(c.startswith("finretrieval_v2.harness.cli.collect") for c in calls) == 8
    # no question was collected twice: every shard file has exactly one row per question
    run = RunDir(config.run_dir)
    for job_dir in (run.root / "jobs").iterdir():
        out = next(job_dir.glob("response-harness-*.jsonl"))
        indices = [json.loads(line)["metadata"]["index"] for line in out.read_text().splitlines()]
        assert len(indices) == len(set(indices)) == 3

    third_log_start = len(_invocations(fake_env))
    asyncio.run(Orchestrator(config, prepare_run_dir(config)).run_all())
    assert len(_invocations(fake_env)) == third_log_start  # nothing left to do


def test_crashed_job_is_relaunched(tmp_path, fake_env, monkeypatch):
    # 6 questions; each launch adds one row, then crashes: 1 launch + 5 relaunches finish it
    config = _config(tmp_path, models=["opus-5.5"], arms=["webonly"], shards=1,
                     limits=Limits(max_relaunches=5, relaunch_backoff_s=0, retry_backoff_s=0))
    manifest = prepare_run_dir(config)
    monkeypatch.setenv("FAKE_CRASH", "1")

    result = asyncio.run(Orchestrator(config, manifest).run_all())

    assert result["done"] == ["opus-5.5__webonly__sample__s0"]
    state = json.loads(RunDir(config.run_dir).job_state(Job("opus-5.5", "webonly", "sample", 0))
                       .read_text())
    assert (state["status"], state["launches"], state["relaunches"]) == ("done", 6, 5)


def test_job_that_keeps_crashing_gives_up_after_max_relaunches(tmp_path, fake_env, monkeypatch):
    config = _config(tmp_path, models=["opus-5.5"], arms=["webonly"], shards=1,
                     limits=Limits(max_relaunches=2, relaunch_backoff_s=0, retry_backoff_s=0))
    manifest = prepare_run_dir(config)
    monkeypatch.setenv("FAKE_CRASH", "1")

    result = asyncio.run(Orchestrator(config, manifest).run_all())

    assert result["failed"] == ["opus-5.5__webonly__sample__s0"]
    state = json.loads(RunDir(config.run_dir).job_state(Job("opus-5.5", "webonly", "sample", 0))
                       .read_text())
    assert (state["status"], state["launches"]) == ("failed", 3)


def test_model_error_at_cap_counts_as_done(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_ALWAYS_FAIL", "10")
    config = _config(tmp_path, models=["gpt-6-sol"], arms=["webonly"], shards=1)
    manifest = prepare_run_dir(config)

    result = asyncio.run(Orchestrator(config, manifest).run_all())

    assert result["done"] and not result["failed"]
    rows = [json.loads(line) for line in RunDir(config.run_dir).job_output(
        Job("gpt-6-sol", "webonly", "sample", 0), "openai").read_text().splitlines()]
    assert sum(r["metadata"]["index"] == 10 for r in rows) == 3  # capped at max_attempts


# --- merge ---


def test_merge_writes_canonical_files_when_complete(tmp_path, fake_env):
    config = _config(tmp_path)
    manifest = prepare_run_dir(config)
    asyncio.run(Orchestrator(config, manifest).run_all())

    problems = merge(config, manifest)

    assert problems == []
    response, stats = canonical_paths(config, "opus-5.5", "webonly", "sample")
    assert response == tmp_path / (
        "data/collector/samples/harness/response-harness-opus-5.5-webonly-oaisearch-sample.jsonl")
    indices = sorted(json.loads(line)["metadata"]["index"]
                     for line in response.read_text().splitlines())
    assert indices == [0, 10, 20, 30, 40, 50]
    assert len(stats.read_text().splitlines()) == 6


def test_merge_refuses_incomplete_or_stuck_results(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_ERROR", "30")  # infra error on every attempt: stuck at the safety cap
    config = _config(tmp_path, models=["opus-5.5"], arms=["mcp"],
                     limits=Limits(max_relaunches=0, relaunch_backoff_s=0, retry_backoff_s=0))
    manifest = prepare_run_dir(config)
    asyncio.run(Orchestrator(config, manifest).run_all())

    problems = merge(config, manifest)

    assert len(problems) == 1 and "safety cap" in problems[0]
    assert not canonical_paths(config, "opus-5.5", "mcp", "sample")[0].exists()


def test_merge_keeps_a_different_existing_file_as_backup(tmp_path, fake_env):
    config = _config(tmp_path, models=["opus-5.5"], arms=["webonly"])
    manifest = prepare_run_dir(config)
    asyncio.run(Orchestrator(config, manifest).run_all())
    response, _ = canonical_paths(config, "opus-5.5", "webonly", "sample")
    response.parent.mkdir(parents=True, exist_ok=True)
    response.write_text("old content\n")

    assert merge(config, manifest) == []
    backups = list(response.parent.glob(response.name + ".bak-*"))
    assert len(backups) == 1 and backups[0].read_text() == "old content\n"


def test_progress_classifies_latest_rows():
    rows = [
        {"metadata": {"index": 1}, "status": "success"},
        {"metadata": {"index": 2}, "status": "model_error"},
        {"metadata": {"index": 2}, "status": "model_error"},
        {"metadata": {"index": 3}, "status": "error"},
        {"metadata": {"index": 3}, "status": "error"},
    ]
    # index 3: two infra errors = unpaid; stuck only once the safety cap (2 here) is reached
    p = progress([1, 2, 3, 4], rows, max_attempts=2, safety_cap=2)
    assert (p.done, p.model_error_at_cap, p.stuck, p.missing, p.retryable) == (2, 1, 1, 1, 0)
    assert "safety cap" in p.reasons[0]
    p = progress([1, 2, 3, 4], rows, max_attempts=2, safety_cap=20)
    assert (p.stuck, p.retryable) == (0, 1)


# --- CLI ---


def _cli(tmp_path, command, *extra):
    from finretrieval_v2.harness.orchestration.harness_matrix import main

    questions = _questions(tmp_path)
    return main([
        command, "--run-dir", str(tmp_path / "run"), "--models", "opus-5.5,gpt-6-sol",
        "--input", str(questions), "--qset-name", "sample", "--search-backend", "openai",
        "--shards", "2", "--max-attempts", "3", "--no-caffeinate", "--no-token-refresh",
        "--relaunch-backoff-s", "0", "--retry-backoff-s", "0", "--repo-root", str(tmp_path),
        # forward slashes and quoting, so the POSIX-style split keeps Windows paths intact
        "--command-prefix", shlex.join([Path(sys.executable).as_posix(), FAKE_CLI.as_posix()]), *extra,
    ])


def test_cli_run_merge_and_status(tmp_path, fake_env, capsys):
    assert _cli(tmp_path, "run") == 0
    assert _cli(tmp_path, "merge") == 0
    assert _cli(tmp_path, "status") == 0

    out = capsys.readouterr().out
    assert "8 done, 0 failed, 0 pending" in out
    assert "opus-5.5__mcp__sample__s0" in out and "24/24 questions done" in out
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["limits"]["concurrency"] == 2


def test_cli_rejects_limits_that_cannot_fit(tmp_path, fake_env):
    with pytest.raises(ValueError, match="limits too small"):
        _cli(tmp_path, "status", "--concurrency", "9")


def test_cli_second_orchestrator_on_same_run_dir_is_refused(tmp_path, fake_env):
    from finretrieval_v2.harness.orchestration.harness_matrix import run_dir_lock

    with run_dir_lock(tmp_path / "run"):
        with pytest.raises(RuntimeError, match="another orchestrator"):
            _cli(tmp_path, "merge")


# --- robustness (review round 2026-09-26) ---


def test_status_is_read_only_and_works_while_a_run_holds_the_lock(tmp_path, fake_env, capsys):
    from finretrieval_v2.harness.orchestration.harness_matrix import run_dir_lock

    assert _cli(tmp_path, "run") == 0
    manifest = tmp_path / "run" / "manifest.json"
    before = (manifest.read_text(), manifest.stat().st_mtime_ns)
    with run_dir_lock(tmp_path / "run"):
        assert _cli(tmp_path, "status", "--max-jobs", "3") == 0  # other limits: no rewrite
    assert (manifest.read_text(), manifest.stat().st_mtime_ns) == before
    assert "24/24 questions done" in capsys.readouterr().out


def test_status_without_a_run_says_so(tmp_path, fake_env):
    with pytest.raises(SystemExit, match="manifest.json missing"):
        _cli(tmp_path, "status")


def test_job_commands_hold_a_per_job_lock(tmp_path):
    config = _config(tmp_path)
    run = RunDir(config.run_dir)
    job = Job("opus-5.5", "mcp", "sample", 0)
    for cmd in (collect_command(job, config, run), retry_command(job, config, run)):
        assert cmd[cmd.index("--job-lock") + 1] == str(run.job_lock(job))
    assert "--safety-cap" in retry_command(job, config, run)


def test_stopping_leaves_the_relaunch_counter_alone(tmp_path, fake_env, monkeypatch):
    config = _config(tmp_path, models=["opus-5.5"], arms=["webonly"], shards=1,
                     limits=Limits(max_relaunches=5, relaunch_backoff_s=3600, retry_backoff_s=0))
    manifest = prepare_run_dir(config)
    monkeypatch.setenv("FAKE_CRASH", "1")
    orchestrator = Orchestrator(config, manifest, log=lambda *_: None)
    job = Job("opus-5.5", "webonly", "sample", 0)

    async def scenario():
        task = asyncio.create_task(orchestrator.run_job(job))
        await asyncio.sleep(1.0)  # first launch done, now in the (1h) relaunch backoff
        orchestrator.request_stop()
        return await asyncio.wait_for(task, timeout=5)  # the backoff is interruptible

    assert asyncio.run(scenario()) is False
    state = json.loads(RunDir(config.run_dir).job_state(job).read_text())
    assert state["relaunches"] == 1 and state.get("status") != "failed"

    # a new session starts with a fresh relaunch budget
    monkeypatch.delenv("FAKE_CRASH")
    assert asyncio.run(Orchestrator(config, manifest, log=lambda *_: None).run_job(job)) is True
    state = json.loads(RunDir(config.run_dir).job_state(job).read_text())
    assert (state["relaunches"], state["status"]) == (0, "done")


def test_failed_token_refresh_stops_new_mcp_jobs(tmp_path, fake_env):
    config = _config(tmp_path, models=["opus-5.5"],
                     refresh_command=[sys.executable, "-c", "import sys; sys.exit(1)"])
    manifest = prepare_run_dir(config)
    logs = []

    result = asyncio.run(Orchestrator(config, manifest, log=logs.append).run_all())

    assert sorted(result["done"]) == ["opus-5.5__webonly__sample__s0",
                                      "opus-5.5__webonly__sample__s1"]
    assert sorted(result["pending"]) == ["opus-5.5__mcp__sample__s0", "opus-5.5__mcp__sample__s1"]
    assert any("token refresh FAILED" in line for line in logs)


def test_orchestrator_failure_kills_its_children(tmp_path, fake_env):
    config = _config(tmp_path)
    orchestrator = Orchestrator(config, prepare_run_dir(config), log=lambda *_: None)

    async def scenario():
        child = asyncio.create_task(orchestrator._exec(
            [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "child.log"))
        while not orchestrator.children:
            await asyncio.sleep(0.05)
        (proc,) = orchestrator.children

        async def boom():
            raise RuntimeError("orchestrator bug")

        orchestrator.run_all = boom
        with pytest.raises(RuntimeError):
            await orchestrator.run_guarded()
        assert await asyncio.wait_for(child, timeout=5) != 0  # terminated, not finished
        return proc.returncode

    rc = asyncio.run(scenario())
    if sys.platform == "win32":
        assert rc != 0  # terminated (Windows reports an exit code, not a signal)
    else:
        assert rc < 0  # killed by a signal


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows child processes don't inherit the run-lock handle")
def test_children_keep_the_run_lock_while_alive(tmp_path, fake_env):
    from finretrieval_v2.harness.orchestration.harness_matrix import run_dir_lock

    config = _config(tmp_path)
    manifest = prepare_run_dir(config)

    async def scenario():
        with run_dir_lock(config.run_dir) as fd:
            orchestrator = Orchestrator(config, manifest, lock_fd=fd, log=lambda *_: None)
            child = asyncio.create_task(orchestrator._exec(
                [sys.executable, "-c", "import time; time.sleep(1.5)"], tmp_path / "c.log"))
            await asyncio.sleep(0.3)
        # the orchestrator closed its handle, but the child still holds the inherited fd
        with pytest.raises(RuntimeError, match="still using"):
            with run_dir_lock(config.run_dir):
                pass
        await child
        with run_dir_lock(config.run_dir):  # free once the child exits
            pass

    asyncio.run(scenario())


def test_custom_qset_name_is_honoured(tmp_path):
    config = _config(tmp_path, qset_name="pilot", qsets=["pilot"])
    response, _ = canonical_paths(config, "opus-5.5", "mcp", "pilot")
    assert response.name == "response-harness-opus-5.5-oaisearch-pilot.jsonl"


def test_relative_paths_resolve_against_the_repo_root(tmp_path):
    config = _config(tmp_path, run_dir="data/runs/x", input="data/q.jsonl")
    assert config.run_dir == tmp_path / "data/runs/x"
    assert config.question_files() == {"sample": tmp_path / "data/q.jsonl"}


def test_judge_model_is_an_identity_key(tmp_path, fake_env):
    config = _config(tmp_path)
    assert config.judge_model == "gpt-6-sol"
    prepare_run_dir(config)
    with pytest.raises(ManifestMismatchError, match="judge_model"):
        prepare_run_dir(_config(tmp_path, judge_model="opus-5.5"))


# --- search depth ---


def test_search_depth_defaults_to_deep_and_is_an_identity_key(tmp_path, fake_env):
    config = _config(tmp_path)
    assert config.search_depth == "deep"
    manifest = prepare_run_dir(config)
    assert manifest["identity"]["search_depth"] == "deep"
    with pytest.raises(ManifestMismatchError, match="search_depth"):
        prepare_run_dir(_config(tmp_path, search_depth="basic"))


def test_manifest_without_search_depth_counts_as_deep(tmp_path):
    from finretrieval_v2.harness.orchestration.harness_matrix import build_manifest, check_manifest

    new = build_manifest(_config(tmp_path))
    old = json.loads(json.dumps(new))
    del old["identity"]["search_depth"]  # a run dir created before depths existed
    assert check_manifest(old, new) == []
    assert check_manifest(old, build_manifest(_config(tmp_path, search_depth="basic")))


def test_basic_depth_reaches_the_child_commands_and_file_names(tmp_path):
    config = _config(tmp_path, search_depth="basic")
    run = RunDir(config.run_dir)
    job = Job("gpt-6-sol", "webonly", "sample", 0)

    collect = collect_command(job, config, run)
    retry = retry_command(job, config, run)

    for command in (collect, retry):
        assert command[command.index("--search-depth") + 1] == "basic"
        assert command[command.index("--search-backend") + 1] == "openai"
    assert collect[collect.index("--output") + 1].endswith(
        "response-harness-gpt-6-sol-webonly-oaisearch-basic-sample-s0.jsonl")
    response, stats = canonical_paths(config, "gpt-6-sol", "webonly", "sample")
    assert response.name == "response-harness-gpt-6-sol-webonly-oaisearch-basic-sample.jsonl"
    assert stats.name == (
        "response-stats-harness-gpt-6-sol-webonly-oaisearch-basic-sample.jsonl")


def test_deep_commands_pass_the_default_depth_explicitly(tmp_path):
    config = _config(tmp_path)
    collect = collect_command(Job("opus-5.5", "mcp", "sample", 0), config, RunDir(config.run_dir))
    assert collect[collect.index("--search-depth") + 1] == "deep"
    tavily = _config(tmp_path, search_backend="tavily")
    assert "--search-depth" not in collect_command(
        Job("opus-5.5", "mcp", "sample", 0), tavily, RunDir(tavily.run_dir))


def test_cli_basic_depth_needs_the_openai_backend(tmp_path, fake_env):
    from finretrieval_v2.harness.orchestration.harness_matrix import main

    with pytest.raises(SystemExit, match="search-depth"):
        main(["status", "--run-dir", str(tmp_path / "run"), "--models", "opus-5.5",
              "--search-depth", "basic", "--no-caffeinate", "--repo-root", str(tmp_path)])


def test_cli_run_with_basic_depth_end_to_end(tmp_path, fake_env, capsys):
    assert _cli(tmp_path, "run", "--search-depth", "basic", "--arms", "webonly") == 0
    assert _cli(tmp_path, "merge", "--search-depth", "basic", "--arms", "webonly") == 0
    assert (tmp_path / "data/collector/samples/harness"
            / "response-harness-opus-5.5-webonly-oaisearch-basic-sample.jsonl").exists()
    collects = [c for c in _invocations(fake_env) if c.startswith("finretrieval_v2.harness.cli.collect")]
    assert collects and all("-oaisearch-basic-" in c for c in collects)
