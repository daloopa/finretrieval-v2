"""Harness matrix orchestrator: (model x arm x qset x shard) jobs, resumable, rate-capped.

One orchestrator process launches every job as a child process (`collect harness` for a
shard, then `retry harness` passes up to the attempt cap), so the cross-process caps are
plain admission control here: a job only starts if the questions it will have in flight
(its concurrency C) fit every budget it draws on. No file locks are needed because nothing
else launches jobs into a run dir (a run-dir lock file stops a second orchestrator).

Budgets are counted in QUESTIONS IN FLIGHT (sum of C over running jobs):
- max_jobs: running jobs overall;
- per provider (anthropic / openai / openrouter): questions whose model calls hit it;
- search proxy (openai search backend): every question's web_search / fallback fetch go
  through the one shared OpenAI search model;
- MCP sessions: each MCP-arm question holds exactly one Daloopa MCP session.
A question can issue a few parallel tool calls, so the search-proxy budget bounds questions,
not individual requests.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time

from finretrieval_v2.harness.platform_compat import is_windows, new_group_kwargs, terminate_tree, try_exclusive_lock
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..collection.io import (
    DEFAULT_SAFETY_CAP,
    check_search_depth,
    derive_stats_path,
    harness_states,
    load_jsonl_rows,
    max_attempts_from_env,
    safety_cap_from_env,
    target_suffix,
)
from ..llm_config import MODEL_REGISTRY, ModelProvider

REPO_ROOT = Path(__file__).resolve().parents[4]  # relative paths resolve here, not the cwd
TOKEN_RETRY_S = 30 * 60  # after a failed token refresh, try again this soon
DEFAULT_MODELS = ("opus-5.5", "opus-5", "gpt-6-sol", "gemini-3.8-flash-or", "deepseek-v4-flash-0731")
DEFAULT_QSETS = tuple(range(52, 61))
TOKEN_REFRESH_S = 20 * 3600
DEFAULT_COMMAND_PREFIX = ("uv", "run", "python", "-m")
REFRESH_COMMAND = ("uv", "run", "python", "scripts/refresh_daloopa_token.py")

# Identity of a run: resuming with any of these changed is refused (unless --force).
# A manifest written before a key existed is compared at that key's default.
IDENTITY_DEFAULTS = {"search_depth": "deep"}
IDENTITY_KEYS = (
    "models", "arms", "qsets", "qset_name", "input", "search_backend", "search_model",
    "search_depth", "shards", "max_attempts", "safety_cap", "response_timeout", "judge_model",
)
DEFAULT_JUDGE_MODEL = "gpt-6-sol"  # identity key only: scoring is `finretrieval-v2 judge`


# --- configuration -------------------------------------------------------------------


@dataclass
class Limits:
    """Parallelism budgets (questions in flight unless noted). Free to change on resume."""

    max_jobs: int = 20  # running jobs (child processes) overall
    concurrency: int = 2  # questions in flight per job (collect/retry --concurrency)
    anthropic: int = 12
    openai: int = 12
    openrouter: int = 8
    search_proxy: int = 24  # shared OpenAI search model (openai backend only)
    mcp: int = 8  # Daloopa MCP sessions (flaky under load)
    max_relaunches: int = 3  # relaunches of a crashed job (per orchestrator session)
    relaunch_backoff_s: float = 60.0  # x 2^n before relaunch n+1
    retry_backoff_s: float = 30.0  # after a retry pass that only hit infra errors, x 2^n
    retry_backoff_max_s: float = 600.0


@dataclass
class Config:
    """What a run collects (the identity keys) plus how fast (limits)."""

    run_dir: Path
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    arms: list[str] = field(default_factory=lambda: ["mcp", "webonly"])
    qsets: list[str] = field(default_factory=lambda: [str(q) for q in DEFAULT_QSETS])
    qset_name: str | None = None  # e.g. "sample" when --input is given
    input: str | None = None  # a single questions file instead of qsets
    search_backend: str = "tavily"
    search_model: str = "gpt-6-luna"
    search_depth: str = "deep"  # openai backend only: deep (default) or basic (search-only proxy)
    shards: int = 4
    max_attempts: int = field(default_factory=max_attempts_from_env)  # PAID model attempts
    safety_cap: int = field(default_factory=safety_cap_from_env)  # all attempts, paid or not
    response_timeout: int = 1200
    judge_model: str = DEFAULT_JUDGE_MODEL  # recorded in the manifest (run identity)
    limits: Limits = field(default_factory=Limits)
    command_prefix: list[str] = field(default_factory=lambda: list(DEFAULT_COMMAND_PREFIX))
    refresh_command: list[str] | None = field(default_factory=lambda: list(REFRESH_COMMAND))
    repo_root: Path = REPO_ROOT  # commands run here; relative paths resolve against it

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root)
        self.run_dir = self.resolve(self.run_dir)

    def resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.repo_root / path

    def identity(self) -> dict[str, Any]:
        data = asdict(self)
        return {k: data[k] for k in IDENTITY_KEYS}

    @property
    def is_sample(self) -> bool:
        return self.input is not None

    def question_files(self) -> dict[str, Path]:
        """qset name -> questions file."""
        if self.input:
            return {self.qset_name or Path(self.input).stem: self.resolve(self.input)}
        return {q: self.resolve(f"data/questions-{q}.jsonl") for q in self.qsets}


def parse_qsets(spec: str) -> list[str]:
    """'52-60' -> ['52', ..., '60']; '52,55' -> ['52', '55']; 'sample' -> ['sample']."""
    out: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part and all(p.isdigit() for p in part.split("-", 1)):
            lo, hi = (int(p) for p in part.split("-", 1))
            out.extend(str(q) for q in range(lo, hi + 1))
        elif part:
            out.append(part)
    return out


def provider_of(model: str) -> str:
    """Budget name for a model's API route."""
    provider = MODEL_REGISTRY[model].provider
    return {
        ModelProvider.ANTHROPIC: "anthropic",
        ModelProvider.OPENAI: "openai",
        ModelProvider.OPENROUTER: "openrouter",
    }.get(provider, provider.value)


def target_name(model: str, arm: str, search_backend: str, search_depth: str = "deep") -> str:
    """harness-<alias>[-webonly][-oaisearch[-basic]], the canonical target name."""
    name = f"harness-{model}"
    if arm == "webonly":
        name += "-webonly"
    return name + target_suffix(search_backend, search_depth)


# --- jobs and sharding ---------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    model: str
    arm: str
    qset: str
    shard: int

    @property
    def id(self) -> str:
        return f"{self.model}__{self.arm}__{self.qset}__s{self.shard}"


def shard_lines(lines: Sequence[str], shards: int) -> list[list[str]]:
    """Deterministic split by position: question i goes to shard i % shards."""
    out: list[list[str]] = [[] for _ in range(shards)]
    for i, line in enumerate(lines):
        out[i % shards].append(line)
    return out


def read_question_lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line.strip()]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def all_jobs(config: Config) -> list[Job]:
    """Every job, interleaved across models so providers share the load from the start."""
    jobs = [
        Job(model, arm, qset, shard)
        for qset in config.question_files()
        for shard in range(config.shards)
        for arm in config.arms
        for model in config.models
    ]
    return jobs


class RunDir:
    """Layout of a run directory (nothing in it is ever deleted)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    manifest = property(lambda self: self.root / "manifest.json")
    lock = property(lambda self: self.root / ".lock")

    def shard_input(self, qset: str, shard: int) -> Path:
        return self.root / "inputs" / qset / f"shard-{shard}.jsonl"

    def job_dir(self, job: Job) -> Path:
        return self.root / "jobs" / job.id

    def job_output(self, job: Job, search_backend: str, search_depth: str = "deep") -> Path:
        target = target_name(job.model, job.arm, search_backend, search_depth)
        return self.job_dir(job) / f"response-{target}-{job.qset}-s{job.shard}.jsonl"

    def job_state(self, job: Job) -> Path:
        return self.job_dir(job) / "state.json"

    def job_log(self, job: Job) -> Path:
        return self.job_dir(job) / "job.log"

    def job_lock(self, job: Job) -> Path:
        """Held by the collect/retry child itself: one writer per shard, whoever launched it."""
        return self.job_dir(job) / "job.lock"


# --- manifest ------------------------------------------------------------------------


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def harness_version() -> str:
    from ..collection.collectors.harness.prompt import HARNESS_VERSION

    return HARNESS_VERSION


def build_manifest(config: Config) -> dict[str, Any]:
    files = config.question_files()
    shards = {
        qset: {
            str(k): [json.loads(line).get("index") for line in part]
            for k, part in enumerate(shard_lines(read_question_lines(path), config.shards))
        }
        for qset, path in files.items()
    }
    return {
        "identity": config.identity(),
        "harness_version": harness_version(),
        "git_sha": git_sha(),
        "question_file_sha256": {qset: file_sha256(path) for qset, path in files.items()},
        "shards": shards,
        "limits": asdict(config.limits),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file + rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def read_manifest(config: Config) -> dict[str, Any]:
    """The run dir's manifest, read-only (for status / merge / score)."""
    path = RunDir(config.run_dir).manifest
    if not path.exists():
        raise SystemExit(f"no run at {config.run_dir} (manifest.json missing); start it with `run`")
    return json.loads(path.read_text())


def check_resume_identity(config: Config, manifest: dict[str, Any], force: bool) -> None:
    """Refuse to merge/score a run dir created with a different configuration."""
    problems = check_manifest(manifest, build_manifest(config))
    if problems and not force:
        raise ManifestMismatchError(
            "the run dir was created with a different configuration (use --force):\n  "
            + "\n  ".join(problems)
        )


class ManifestMismatchError(RuntimeError):
    """The run dir was created with a different configuration or harness version."""


def check_manifest(existing: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Differences that make resuming unsafe (empty list: safe)."""
    problems = []
    for key in IDENTITY_KEYS:
        old_value = existing["identity"].get(key, IDENTITY_DEFAULTS.get(key))
        if old_value != new["identity"].get(key):
            problems.append(
                f"{key}: run dir has {old_value!r}, now {new['identity'].get(key)!r}"
            )
    if existing.get("harness_version") != new.get("harness_version"):
        problems.append(
            f"HARNESS_VERSION: run dir has {existing.get('harness_version')}, "
            f"code is {new.get('harness_version')}"
        )
    if existing.get("question_file_sha256") != new.get("question_file_sha256"):
        problems.append("question files changed since the run dir was created")
    return problems


def prepare_run_dir(config: Config, force: bool = False) -> dict[str, Any]:
    """Create or validate the run dir; write shard inputs once. Returns the manifest."""
    run = RunDir(config.run_dir)
    run.root.mkdir(parents=True, exist_ok=True)
    new = build_manifest(config)
    if run.manifest.exists():
        existing = json.loads(run.manifest.read_text())
        problems = check_manifest(existing, new)
        if problems and not force:
            raise ManifestMismatchError(
                "refusing to resume with a different configuration (use --force):\n  "
                + "\n  ".join(problems)
            )
        manifest = {**existing, "limits": new["limits"]}
        if problems:
            manifest["forced_resumes"] = [*existing.get("forced_resumes", []), {
                "at": new["created_at"], "differences": problems,
                "harness_version": new["harness_version"], "git_sha": new["git_sha"]}]
    else:
        manifest = new
    atomic_write_text(run.manifest, json.dumps(manifest, indent=2))
    for qset, path in config.question_files().items():
        for k, part in enumerate(shard_lines(read_question_lines(path), config.shards)):
            shard_file = run.shard_input(qset, k)
            if not shard_file.exists():  # written once; never rewritten or deleted
                shard_file.parent.mkdir(parents=True, exist_ok=True)
                shard_file.write_text("".join(line + "\n" for line in part))
    return manifest


# --- admission control ---------------------------------------------------------------


def job_budgets(job: Job, config: Config) -> dict[str, int]:
    """Questions in flight this job draws from each budget while it runs."""
    c = config.limits.concurrency
    budgets = {"jobs": 1, provider_of(job.model): c}
    if config.search_backend == "openai":
        budgets["search_proxy"] = c
    if job.arm == "mcp":
        budgets["mcp"] = c
    return budgets


def capacity(config: Config) -> dict[str, int]:
    limits = config.limits
    return {
        "jobs": limits.max_jobs,
        "anthropic": limits.anthropic,
        "openai": limits.openai,
        "openrouter": limits.openrouter,
        "search_proxy": limits.search_proxy,
        "mcp": limits.mcp,
    }


def can_admit(job: Job, in_use: dict[str, int], config: Config) -> bool:
    """True if starting `job` keeps every budget within its cap."""
    caps = capacity(config)
    return all(
        in_use.get(name, 0) + amount <= caps.get(name, amount)
        for name, amount in job_budgets(job, config).items()
    )


def validate_limits(config: Config) -> None:
    """Every job must fit its budgets on its own, or it could never start."""
    for job in {Job(m, a, "x", 0) for m in config.models for a in config.arms}:
        if not can_admit(job, {}, config):
            raise ValueError(
                f"limits too small for {job.model}/{job.arm}: needs {job_budgets(job, config)}, "
                f"caps are {capacity(config)} (raise the caps or lower --concurrency)"
            )


# --- job completion ------------------------------------------------------------------


def load_rows(path: Path) -> list[dict]:
    """Rows of a shard file (a truncated last line from a crash is skipped)."""
    return load_jsonl_rows(path)


def stats_path(path: Path) -> Path:
    return derive_stats_path(path)


@dataclass
class Progress:
    total: int
    done: int  # latest success, or model_error at the cap
    retryable: int  # latest error/timeout/model_error under the cap
    stuck: int  # latest error/timeout at the cap (hard stop at merge)
    missing: int  # no row yet
    attempts: int
    model_error_at_cap: int
    reasons: list[str] = field(default_factory=list)  # why stuck questions are stuck


def progress(
    expected: Sequence[int],
    rows: list[dict],
    max_attempts: int,
    stats_rows: Sequence[dict] = (),
    safety_cap: int = DEFAULT_SAFETY_CAP,
) -> Progress:
    """Job progress from the shared per-question rule (collection.io.harness_states)."""
    states = harness_states(rows, list(stats_rows), max_attempts, safety_cap, expected=expected)
    mine = [states[i] for i in expected]
    return Progress(
        total=len(expected),
        done=sum(s.state == "done" for s in mine),
        retryable=sum(s.state == "retryable" for s in mine),
        stuck=sum(s.state == "stuck" for s in mine),
        missing=sum(s.state == "missing" for s in mine),
        attempts=sum(s.total for s in mine),
        model_error_at_cap=sum(s.state == "done" and s.status == "model_error" for s in mine),
        reasons=[f"index {s.index}: {s.reason}" for s in mine if s.state == "stuck"],
    )


# --- commands ------------------------------------------------------------------------


def search_flags(config: Config) -> list[str]:
    flags = ["--search-backend", config.search_backend]
    if config.search_backend == "openai":
        flags += ["--search-model", config.search_model, "--search-depth", config.search_depth]
    return flags


def collect_command(job: Job, config: Config, run: RunDir) -> list[str]:
    return [
        *config.command_prefix, "finretrieval_v2.harness.cli.collect", "harness",
        "--input", str(run.shard_input(job.qset, job.shard)),
        "--output", str(run.job_output(job, config.search_backend, config.search_depth)),
        "--model", job.model,
        *(["--no-mcp"] if job.arm == "webonly" else []),
        *search_flags(config),
        "--resume",
        "--concurrency", str(config.limits.concurrency),
        "--max-retries", "0",
        "--response-timeout", str(config.response_timeout),
        "--job-lock", str(run.job_lock(job)),
    ]


def retry_command(job: Job, config: Config, run: RunDir) -> list[str]:
    return [
        *config.command_prefix, "finretrieval_v2.harness.cli.retry", "harness",
        "--input", str(run.job_output(job, config.search_backend, config.search_depth)),
        "--model", job.model,
        *(["--no-mcp"] if job.arm == "webonly" else []),
        *search_flags(config),
        "--max-retries", "0",
        "--max-attempts", str(config.max_attempts),
        "--safety-cap", str(config.safety_cap),
        "--concurrency", str(config.limits.concurrency),
        "--response-timeout", str(config.response_timeout),
        "--job-lock", str(run.job_lock(job)),
    ]


# --- the scheduler -------------------------------------------------------------------


class Orchestrator:
    """Run every job to completion (or until stopped), resumably."""

    def __init__(self, config: Config, manifest: dict[str, Any], log=print,
                 lock_fd: int | None = None):
        self.config = config
        self.manifest = manifest
        self.run = RunDir(config.run_dir)
        self.log = log
        self.lock_fd = lock_fd  # the run-dir lock: children inherit it (held while they live)
        self._stop_event = asyncio.Event()
        self.stopping = False
        self.children: set[asyncio.subprocess.Process] = set()
        self.in_use: dict[str, int] = {}
        self.next_refresh = 0.0  # wall clock (time.time), not monotonic: survives sleep
        self.mcp_blocked = False  # token refresh failed: no new MCP-arm jobs

    def expected(self, job: Job) -> list[int]:
        return self.manifest["shards"][job.qset][str(job.shard)]

    def job_progress(self, job: Job) -> Progress:
        output = self.run.job_output(job, self.config.search_backend, self.config.search_depth)
        return progress(self.expected(job), load_rows(output), self.config.max_attempts,
                        load_rows(stats_path(output)), self.config.safety_cap)

    def is_complete(self, job: Job) -> bool:
        p = self.job_progress(job)
        return p.missing == 0 and p.retryable == 0

    def _state(self, job: Job) -> dict[str, Any]:
        path = self.run.job_state(job)
        return json.loads(path.read_text()) if path.exists() else {"launches": 0}

    def _save_state(self, job: Job, state: dict[str, Any]) -> None:
        atomic_write_text(self.run.job_state(job), json.dumps(state, indent=2))

    async def _exec(self, cmd: list[str], log_path: Path) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as log:
            log.write(f"\n$ {' '.join(cmd)}  # {datetime.now().isoformat(timespec='seconds')}\n")
            log.flush()
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=log, stderr=subprocess.STDOUT, **new_group_kwargs(),
                cwd=self.config.repo_root,
                # Windows can't pass the lock fd to children: the orchestrator holds it alone
                pass_fds=(self.lock_fd,) if self.lock_fd is not None and not is_windows() else (),
            )
            self.children.add(proc)
            try:
                return await proc.wait()
            finally:
                self.children.discard(proc)

    async def run_job(self, job: Job) -> bool:
        """collect (resume) + retry passes; relaunch on crash. True if the job completed."""
        state = self._state(job)
        state["relaunches"] = 0  # the relaunch budget is per orchestrator session
        self._save_state(job, state)
        log_path = self.run.job_log(job)
        output = self.run.job_output(job, self.config.search_backend, self.config.search_depth)
        while not self.stopping:
            if self.job_progress(job).missing:
                state["launches"] = state.get("launches", 0) + 1
                self._save_state(job, state)
                rc = await self._exec(collect_command(job, self.config, self.run), log_path)
                state["last_exit"] = rc
                self._save_state(job, state)
            # Retry passes until nothing is retryable (or no progress); back off after a pass
            # that only hit infra errors (30s, 60s, ... capped), since those don't use the cap
            delay = self.config.limits.retry_backoff_s
            while not self.stopping and self.job_progress(job).retryable:
                rows_before = len(load_rows(output))
                await self._exec(retry_command(job, self.config, self.run), log_path)
                new_rows = load_rows(output)[rows_before:]
                if not new_rows:
                    break  # no progress: treat like a crash below
                if all(r.get("status") in ("error", "timeout") for r in new_rows):
                    self.log(f"job {job.id}: retry pass hit only infra errors; "
                             f"backing off {delay:.0f}s")
                    await self.pause(delay)
                    delay = min(delay * 2, self.config.limits.retry_backoff_max_s)
                else:
                    delay = self.config.limits.retry_backoff_s
            if self.is_complete(job):
                state["status"] = "done"
                self._save_state(job, state)
                return True
            if self.stopping:
                return False  # stopping: leave the relaunch budget alone
            relaunches = state.get("relaunches", 0)
            if relaunches >= self.config.limits.max_relaunches:
                state["status"] = "failed"
                self._save_state(job, state)
                self.log(f"job {job.id}: giving up after {relaunches} relaunches")
                return False
            state["relaunches"] = relaunches + 1
            self._save_state(job, state)
            delay = self.config.limits.relaunch_backoff_s * (2 ** relaunches)
            self.log(f"job {job.id}: incomplete, relaunch {relaunches + 1} in {delay:.0f}s")
            await self.pause(delay + random.uniform(0, 1) * (delay > 0))
        return False

    async def pause(self, seconds: float) -> None:
        """Sleep that a stop request cuts short."""
        if seconds <= 0:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)

    async def maybe_refresh_token(self, force: bool = False) -> None:
        """Refresh the Daloopa token at start and every 20h (wall clock). On failure, stop
        admitting MCP-arm jobs (running ones continue) and try again in 30 minutes."""
        if self.config.refresh_command is None or "mcp" not in self.config.arms:
            return
        now = time.time()
        if not force and now < self.next_refresh:
            return
        rc = await self._exec(list(self.config.refresh_command), self.run.root / "token.log")
        if rc == 0:
            self.mcp_blocked = False
            self.next_refresh = now + TOKEN_REFRESH_S
            self.log("Daloopa token refreshed")
            return
        self.mcp_blocked = True
        self.next_refresh = now + TOKEN_RETRY_S
        self.log(
            "!" * 78 + f"\n!!! Daloopa token refresh FAILED (exit {rc}; see "
            f"{self.run.root / 'token.log'}).\n!!! No new MCP-arm jobs until a refresh "
            f"succeeds (next try in {TOKEN_RETRY_S // 60} min); web-only jobs continue.\n"
            + "!" * 78
        )

    def _acquire(self, job: Job) -> None:
        for name, amount in job_budgets(job, self.config).items():
            self.in_use[name] = self.in_use.get(name, 0) + amount

    def _release(self, job: Job) -> None:
        for name, amount in job_budgets(job, self.config).items():
            self.in_use[name] -= amount

    def _admissible(self, job: Job) -> bool:
        if job.arm == "mcp" and self.mcp_blocked:
            return False
        return can_admit(job, self.in_use, self.config)

    async def run_all(self) -> dict[str, list[str]]:
        """Schedule every incomplete job under the budgets. Returns done / failed / pending."""
        pending = [j for j in all_jobs(self.config) if not self.is_complete(j)]
        done = [j.id for j in all_jobs(self.config) if j not in pending]
        failed: list[str] = []
        self.log(f"{len(done)} jobs already complete, {len(pending)} to run")
        await self.maybe_refresh_token(force=True)
        running: dict[asyncio.Task, Job] = {}
        while (pending or running) and not (self.stopping and not running):
            await self.maybe_refresh_token()
            if not self.stopping:
                for job in list(pending):
                    if self._admissible(job):
                        self._acquire(job)
                        pending.remove(job)
                        running[asyncio.create_task(self.run_job(job))] = job
            if not running:
                if pending and all(j.arm == "mcp" for j in pending) and self.mcp_blocked:
                    self.log("only MCP-arm jobs are left and the token refresh keeps failing: "
                             "stopping (fix DALOOPA_API_KEY / the refresh, then re-run)")
                    break
                if pending and not self.stopping:
                    await self.pause(60)
                continue
            finished, _ = await asyncio.wait(
                running, timeout=60, return_when=asyncio.FIRST_COMPLETED
            )
            for task in finished:
                job = running.pop(task)
                self._release(job)
                try:
                    ok = task.result()
                except Exception as e:  # one broken job must not take the run down
                    self.log(f"job {job.id}: orchestration error: {type(e).__name__}: {e}")
                    ok = False
                if ok:
                    done.append(job.id)
                elif self.stopping:
                    pending.append(job)  # interrupted, not failed: resumable
                else:
                    failed.append(job.id)
        return {"done": done, "failed": failed, "pending": [j.id for j in pending]}

    def kill_children(self) -> None:
        """Terminate every running child's process group (collect / retry / refresh)."""
        for proc in list(self.children):
            with contextlib.suppress(ProcessLookupError, OSError):
                terminate_tree(proc.pid)

    def request_stop(self, kill: bool = False) -> None:
        """First signal: finish running jobs, start nothing new. Second: terminate children."""
        if self.stopping or kill:
            self.kill_children()
        self.stopping = True
        self._stop_event.set()

    async def run_guarded(self) -> dict[str, list[str]]:
        """run_all, and never leave children running if the orchestrator itself fails."""
        try:
            return await self.run_all()
        except BaseException:
            if not self.stopping:  # not a graceful stop: don't leave orphans behind
                self.kill_children()
            raise


@contextlib.contextmanager
def run_dir_lock(root: Path):
    """One orchestrator per run dir (advisory flock). Yields the lock's fd: children inherit
    it (pass_fds), so the lock stays held while any child is alive, even if we die. It is
    released when the last holder closes it -- never explicitly unlocked (LOCK_UN would drop
    it for the children too)."""
    root.mkdir(parents=True, exist_ok=True)
    handle = (root / ".lock").open("a")
    try:
        try_exclusive_lock(handle)
    except BlockingIOError as err:
        handle.close()
        raise RuntimeError(
            f"another orchestrator (or a job it started) is still using {root}") from err
    try:
        yield handle.fileno()
    finally:
        handle.close()


# --- merge ---------------------------------------------------------------------------


def canonical_paths(config: Config, model: str, arm: str, qset: str) -> tuple[Path, Path]:
    """(response, stats) paths the metrics pipeline reads."""
    target = target_name(model, arm, config.search_backend, config.search_depth)
    # --input runs: qset is the --qset-name (default "sample"), under the samples dir
    sub = "data/collector/samples/harness" if config.is_sample else "data/collector/harness"
    base = config.resolve(sub)
    name = f"response-{target}-{qset}.jsonl"
    return base / name, base / name.replace("response-", "response-stats-", 1)


def _write_preserving(path: Path, content: str) -> None:
    """Write content; an existing different file is kept as <name>.bak-<timestamp>."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path.rename(path.with_name(f"{path.name}.bak-{stamp}"))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def merge(config: Config, manifest: dict[str, Any]) -> list[str]:
    """Concatenate shard files into the canonical names. Returns problems (empty = merged).

    Every question must have a latest row that is success, or model_error at the attempt
    cap; otherwise nothing is written for that (model, arm, qset) and it's reported.
    """
    run = RunDir(config.run_dir)
    problems: list[str] = []
    for qset in config.question_files():
        for arm in config.arms:
            for model in config.models:
                rows: list[dict] = []
                stats_rows: list[dict] = []
                for k in range(config.shards):
                    out = run.job_output(Job(model, arm, qset, k), config.search_backend,
                                         config.search_depth)
                    rows += load_rows(out)
                    stats_rows += load_rows(stats_path(out))
                expected = [i for part in manifest["shards"][qset].values() for i in part]
                p = progress(expected, rows, config.max_attempts, stats_rows, config.safety_cap)
                label = f"{target_name(model, arm, config.search_backend, config.search_depth)} / {qset}"
                if p.missing or p.retryable or p.stuck:
                    problems.append(
                        f"{label}: {p.missing} missing, {p.retryable} still retryable, "
                        f"{p.stuck} stuck" + ("".join(f"\n    {r}" for r in p.reasons))
                    )
                    continue
                response_path, stats_out = canonical_paths(config, model, arm, qset)
                # Re-serialize parsed rows: a partial line in a shard file can't leak through
                _write_preserving(response_path, "".join(json.dumps(r) + "\n" for r in rows))
                _write_preserving(stats_out, "".join(json.dumps(r) + "\n" for r in stats_rows))
    return problems


# --- status --------------------------------------------------------------------------


def status_rows(config: Config, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    run = RunDir(config.run_dir)
    orchestrator = Orchestrator(config, manifest)
    out = []
    for job in all_jobs(config):
        p = orchestrator.job_progress(job)
        rows = load_rows(run.job_output(job, config.search_backend, config.search_depth))
        stats_file = run.job_output(job, config.search_backend, config.search_depth)
        stats_rows = load_rows(stats_file.with_name(
            stats_file.name.replace("response-", "response-stats-", 1)))
        out.append({
            "job": job.id, "done": p.done, "total": p.total, "retries": p.attempts - len(
                {(r.get("metadata") or {}).get("index") for r in rows}),
            "errors": p.retryable + p.stuck, "model_error_at_cap": p.model_error_at_cap,
            "tool_cost_usd": round(sum(r.get("tool_cost_usd") or 0 for r in stats_rows), 4),
            "reported_cost_usd": round(sum(r.get("cost_usd") or 0 for r in stats_rows), 4),
            "tokens": sum(r.get("total_tokens") or 0 for r in stats_rows),
            "state": orchestrator._state(job).get("status", "pending"),
        })
    return out


def eta(config: Config, manifest: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    done = sum(r["done"] for r in rows)
    total = sum(r["total"] for r in rows)
    started = datetime.fromisoformat(manifest["created_at"])
    elapsed_h = max((datetime.now() - started).total_seconds() / 3600, 1e-9)
    rate = done / elapsed_h
    remaining = total - done
    if rate <= 0:
        return f"{done}/{total} questions done; no throughput yet"
    return (f"{done}/{total} questions done, {rate:.0f}/h since {manifest['created_at']}, "
            f"ETA {remaining / rate:.1f}h")


# --- CLI -----------------------------------------------------------------------------


def _limits_from_args(args) -> Limits:
    defaults = Limits()
    return Limits(**{
        name: getattr(args, name) if getattr(args, name) is not None else getattr(defaults, name)
        for name in asdict(defaults)
    })


def config_from_args(args) -> Config:
    if args.input:
        qsets = [args.qset_name or Path(args.input).stem]
    else:
        qsets = parse_qsets(args.qsets)
    config = Config(
        run_dir=Path(args.run_dir),
        models=[m.strip() for m in args.models.split(",") if m.strip()],
        arms=[a.strip() for a in args.arms.split(",") if a.strip()],
        qsets=qsets,
        qset_name=args.qset_name if args.input else None,
        input=args.input,
        search_backend=args.search_backend,
        search_model=args.search_model,
        search_depth=args.search_depth,
        shards=args.shards,
        max_attempts=args.max_attempts or max_attempts_from_env(),
        safety_cap=args.safety_cap or safety_cap_from_env(),
        response_timeout=args.response_timeout,
        judge_model=args.judge_model,
        limits=_limits_from_args(args),
        repo_root=Path(args.repo_root) if args.repo_root else REPO_ROOT,
    )
    if args.command_prefix:  # testing hook: run a fake CLI instead of `uv run python -m`
        import shlex

        config.command_prefix = shlex.split(args.command_prefix)
    if args.no_token_refresh:
        config.refresh_command = None
    unknown = [m for m in config.models if m not in MODEL_REGISTRY]
    if unknown:
        raise SystemExit(f"unknown model alias(es): {', '.join(unknown)}")
    if set(config.arms) - {"mcp", "webonly"}:
        raise SystemExit("--arms takes mcp and/or webonly")
    try:
        check_search_depth(config.search_backend, config.search_depth)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    validate_limits(config)
    return config


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Harness matrix orchestrator: sharded, resumable, rate-capped runs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--models", default=",".join(DEFAULT_MODELS))
        p.add_argument("--qsets", default="52-60", help="e.g. 52-60 or 52,55")
        p.add_argument("--input", default=None, help="one questions file instead of --qsets")
        p.add_argument("--qset-name", default="sample", help="name for --input (default sample)")
        p.add_argument("--arms", default="mcp,webonly")
        p.add_argument("--search-backend", choices=["tavily", "openai"], default="tavily")
        p.add_argument("--search-model", default="gpt-6-luna")
        p.add_argument("--search-depth", choices=["deep", "basic"], default="deep",
                       help="--search-backend openai only: deep (default) or basic "
                            "(search-only proxy; targets get -oaisearch-basic)")
        p.add_argument("--shards", type=int, default=4)
        p.add_argument("--max-attempts", type=int, default=None,
                       help="PAID model attempts per question (default $HARNESS_MAX_ATTEMPTS or 5)")
        p.add_argument("--safety-cap", type=int, default=None,
                       help="all attempts per question, paid or not "
                            "(default $HARNESS_MAX_TOTAL_ATTEMPTS or 20)")
        p.add_argument("--response-timeout", type=int, default=1200)
        p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                       help=f"recorded in the run manifest as part of the run's identity (default "
                            f"{DEFAULT_JUDGE_MODEL}); answers are scored by `finretrieval-v2 judge`")
        for limit, value in asdict(Limits()).items():
            p.add_argument(f"--{limit.replace('_', '-')}", dest=limit,
                           type=type(value), default=None, help=f"default {value}")
        p.add_argument("--force", action="store_true",
                       help="resume even if the manifest config / HARNESS_VERSION differs")
        p.add_argument("--no-caffeinate", action="store_true")
        p.add_argument("--no-token-refresh", action="store_true",
                       help="don't run scripts/refresh_daloopa_token.py (at start and every 20h)")
        p.add_argument("--repo-root", default=None,
                       help=f"where relative paths resolve and commands run (default {REPO_ROOT})")
        p.add_argument("--command-prefix", default=None,
                       help="command that runs a finretrieval_v2.harness.cli module (default "
                            "'uv run python -m'; tests pass a fake CLI)")
    return parser


def _maybe_caffeinate(args) -> None:
    """Keep macOS awake for long runs: re-exec under caffeinate -dimsu once."""
    if args.command != "run" or args.no_caffeinate:
        return
    if sys.platform != "darwin" or os.environ.get("HARNESS_MATRIX_CAFFEINATED"):
        return
    from shutil import which

    if which("caffeinate"):
        os.environ["HARNESS_MATRIX_CAFFEINATED"] = "1"
        os.execvp("caffeinate", ["caffeinate", "-dimsu", sys.executable, *sys.argv])


async def _run(config: Config, manifest: dict[str, Any],
               lock_fd: int | None = None) -> dict[str, list[str]]:
    orchestrator = Orchestrator(config, manifest, lock_fd=lock_fd)
    loop = asyncio.get_running_loop()
    signals = {"count": 0}

    def on_signal() -> None:
        signals["count"] += 1
        kill = signals["count"] > 1
        print("\nstopping: no new jobs" + ("; terminating running jobs" if kill else
              "; running jobs finish (signal again to terminate them)"))
        orchestrator.request_stop(kill=kill)

    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is None:                       # no SIGHUP on Windows
            continue
        try:
            loop.add_signal_handler(sig, on_signal)
        except (NotImplementedError, RuntimeError):   # Windows event loops: plain handler
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(on_signal))
    return await orchestrator.run_guarded()


def _print_status(config: Config, manifest: dict[str, Any]) -> None:
    rows = status_rows(config, manifest)
    print(f"{'job':<52} {'done':>9} {'retries':>7} {'errors':>6} {'me@cap':>6} "
          f"{'tool$':>8} {'api$':>8} {'state':>8}")
    for r in rows:
        print(f"{r['job']:<52} {r['done']:>4}/{r['total']:<4} {r['retries']:>7} "
              f"{r['errors']:>6} {r['model_error_at_cap']:>6} {r['tool_cost_usd']:>8.2f} "
              f"{r['reported_cost_usd']:>8.2f} {r['state']:>8}")
    print(eta(config, manifest, rows))
    print("tool$ = search/fetch tool cost; api$ = provider-reported model cost (OpenRouter). "
          "Token-priced model cost: `finretrieval-v2 harness collect` prices every question after merge.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    if args.command == "status":
        # Read-only: no lock, no manifest rewrite -- safe while a run is in progress
        _print_status(config, read_manifest(config))
        return 0
    if args.command == "run":
        _maybe_caffeinate(args)
    with run_dir_lock(config.run_dir) as lock_fd:
        if args.command == "run":
            manifest = prepare_run_dir(config, force=args.force)
            result = asyncio.run(_run(config, manifest, lock_fd))
            print(f"jobs: {len(result['done'])} done, {len(result['failed'])} failed, "
                  f"{len(result['pending'])} pending")
            if result["failed"] or result["pending"]:
                print("not complete: re-run the same command to resume"
                      + (f"; failed: {', '.join(result['failed'])}" if result["failed"] else ""))
                return 1
            return 0
        # merge: read the manifest, refuse a different configuration
        manifest = read_manifest(config)
        check_resume_identity(config, manifest, args.force)
        problems = merge(config, manifest)
        if problems:
            print("STILL FAILING (not merged):\n  " + "\n  ".join(problems))
            return 1
        print("merged into the canonical response/stats files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
