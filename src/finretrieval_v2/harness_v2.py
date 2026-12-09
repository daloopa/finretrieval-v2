"""FinRetrieval v2 on the controlled harness (finretrieval_v2.harness, HARNESS_VERSION 1.6.0).

The harness runs every model in one agent loop with the same prompt, tools and limits; the
orchestrator (finretrieval_v2.harness.orchestration.harness_matrix) shards, retries and merges.
FinRetrieval v2 uses its `run`, `status` and `merge` steps; scoring is judge_v2, here.

    finretrieval-v2 harness mcp-snapshot --draw main_draw        # before the runs
    finretrieval-v2 harness export  --draw main_draw --name v2main  # frozen keys + approved questions
    finretrieval-v2 harness command --draw main_draw --name v2main  # the orchestrator commands to run
    (run them from the repository root, with provider keys in .env and the MCP token in .mcp.json)
    finretrieval-v2 harness collect --draw main_draw --name v2main
    finretrieval-v2 harness score   --draw main_draw --name v2main

Files in the draw folder: harness_questions-<name>.jsonl (the harness input; index -> slot_id is
also in harness_map-<name>.csv), runs-<name>/ (responses and stats per model and mode, with
slot_id, each question's cost over every paid attempt, priced by the harness's own cost
functions, its final attempt's time, its number of attempts, and its tokens over every
paid attempt) and scores-<name>/ (judge_v2 rows), which review_v2.py and report_stats.py read.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import settings
ARM = {"mcp_plus_web": "mcp", "web_only": "webonly"}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def stem(model_id: str, mode: str) -> str:
    return f"{model_id.replace('/', '_')}__{mode}"


def target_name(model_id: str, mode: str, s: dict) -> str:
    """The orchestrator's canonical target name: harness-<alias>[-webonly][-oaisearch[-basic]]."""
    r = s["runs"]
    name = f"harness-{model_id}" + ("-webonly" if ARM[mode] == "webonly" else "")
    if r["search_backend"] == "openai":
        name += "-oaisearch" + ("-basic" if r["search_depth"] == "basic" else "")
    return name


# ----------------------------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------------------------
def approved_questions(draw: Path) -> tuple[dict[str, str], list[str]]:
    """slot_id -> final question text, applying reviewer edits; and the problems that block export."""
    drafted = {r["slot_id"]: r for r in _jsonl(draw / "drafted_questions.jsonl")}
    review = {}
    if (draw / "question_review.csv").exists():
        with open(draw / "question_review.csv", newline="", encoding="utf-8-sig") as f:
            review = {r["slot_id"]: r for r in csv.DictReader(f)}
    final, problems = {}, []
    for sid, d in drafted.items():
        rv = review.get(sid, {})
        edit = (rv.get("reviewer_edit") or "").strip()
        ok = (rv.get("reviewer_ok") or "").strip().lower() in ("yes", "y", "ok")
        if d["status"] == "ok" or ok:
            final[sid] = edit or d.get("question", "")
        else:
            problems.append(f"{sid}: status {d['status']} and not approved on the review sheet")
        if not final.get(sid, "x").strip():
            problems.append(f"{sid}: empty question")
    return final, problems


def cmd_export(a, s) -> int:
    draw = Path(a.draw)
    from . import build_keys as K
    if not (draw / "keys.frozen.json").exists():
        print("keys are not frozen: run build_keys.py freeze first (the questions go out with frozen keys only)")
        return 1
    if K.main(["verify", "--draw", str(draw), "--settings", a.settings]) != 0:
        return 1
    keys = [json.loads(x) for x in (draw / "keys.jsonl").read_text().splitlines()]
    if getattr(a, "per_type", None):                     # Nov 15: smoke-run subset
        seen: dict[str, int] = {}
        keep = []
        for k in keys:
            if seen.get(k["task_type"], 0) < a.per_type:
                keep.append(k)
                seen[k["task_type"]] = seen.get(k["task_type"], 0) + 1
        keys = keep
    final, problems = approved_questions(draw)
    missing = [k["slot_id"] for k in keys if k["slot_id"] not in final]
    if getattr(a, "per_type", None):
        wanted = {k["slot_id"] for k in keys}
        problems = [p for p in problems if any(p.startswith(sid + ": ") for sid in wanted)]
    problems += [f"{sid}: no approved question" for sid in missing if not any(sid in p for p in problems)]
    if problems:
        print("export blocked:\n  " + "\n  ".join(problems[:30]) + (f"\n  ... {len(problems) - 30} more" if len(problems) > 30 else ""))
        return 1
    out = draw / f"harness_questions-{a.name}.jsonl"
    with open(out, "w") as f, open(draw / f"harness_map-{a.name}.csv", "w", newline="") as m:
        w = csv.writer(m)
        w.writerow(["index", "slot_id"])
        for i, k in enumerate(keys):
            f.write(json.dumps({"index": i, "question": final[k["slot_id"]], "slot_id": k["slot_id"],
                                "company": k["company"], "ticker": k["ticker"], "category": k["category"],
                                "task_type": k["task_type"], "subtype": k.get("subtype", "")}, ensure_ascii=False) + "\n")
            w.writerow([i, k["slot_id"]])
    print(f"wrote {out} ({len(keys)} questions) and harness_map-{a.name}.csv")
    return 0


# ----------------------------------------------------------------------------------------------
# command
# ----------------------------------------------------------------------------------------------
def orchestrator_args(s: dict, input_path: str, name: str) -> list[str]:
    r = s["runs"]
    return ["--run-dir", f"data/runs/{name}", "--input", input_path, "--qset-name", name,
            "--models", ",".join(m["id"] for m in r["models"]), "--arms", "mcp,webonly",
            "--search-backend", r["search_backend"], "--search-depth", r["search_depth"],
            "--search-model", r["search_model"], "--shards", str(r["shards"]),
            "--max-attempts", str(r["max_paid_attempts"]), "--safety-cap", str(r["max_total_attempts"]),
            "--response-timeout", str(r["response_timeout_seconds"]), "--judge-model", s["judge"]["model"]]


def cmd_command(a, s) -> int:
    inp = (Path(a.draw) / f"harness_questions-{a.name}.jsonl").resolve()
    if not inp.exists():
        print("run `export` first")
        return 1
    base = ["uv", "run", "finretrieval-v2", "matrix"]
    args = orchestrator_args(s, str(inp), a.name)
    print(f"# From the repository root (harness {s['runs']['harness_version']}; .env with provider keys, "
          ".mcp.json with the Daloopa MCP token):")
    print("# smoke check first: one question per OpenRouter alias")
    for step in ("run", "status", "merge"):
        print(shlex.join(base + [step] + args))
    print("# then: finretrieval-v2 harness collect, and finretrieval-v2 harness score (judge_v2)")
    return 0


# ----------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------
def latest_by_index(rows: list[dict], key: str = "index") -> dict[int, dict]:
    """The latest row per question index (file order), as the harness's own rule takes it."""
    out = {}
    for r in rows:
        idx = r.get(key, (r.get("metadata") or {}).get("index"))
        if idx is None:
            idx = (r.get("metadata") or {}).get("index")
        if idx is not None:
            out[int(idx)] = r
    return out


TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens")


def question_tokens(stats_rows: list[dict]) -> dict:
    """The answering model's tokens over EVERY paid attempt of one question (Nov 11), as cost is
    counted: each stats row (a retry pass) plus the in-collector retries in harness.prior_attempts.
    Uncached input, cache reads, cache writes and output (reasoning tokens are billed as output).
    The shared web-search tool's own model tokens are not included (its cost is)."""
    tot = dict.fromkeys(TOKEN_FIELDS, 0)
    for r in stats_rows:
        h = r.get("harness") or {}
        tot["input_tokens"] += int(r.get("input_tokens") or 0)
        tot["output_tokens"] += int(r.get("output_tokens") or 0)
        tot["cached_input_tokens"] += int(h.get("cached_input_tokens") or 0)
        tot["cache_write_input_tokens"] += int(h.get("cache_write_input_tokens") or 0)
        for p in h.get("prior_attempts") or []:
            for k in TOKEN_FIELDS:
                tot[k] += int(p.get(k) or 0)
    tot["total_tokens"] = sum(tot[k] for k in TOKEN_FIELDS)
    return tot


def harness_cost_fn():
    """Per-question cost with the harness's own functions (estimate_cost.attempt_costs: model +
    tool cost over EVERY paid attempt; provider-reported cost, else token prices from the
    harness's model_registry.yaml), so v2's figures mean what the harness's $/question means."""
    from .harness import estimate_cost as E
    from .harness.pricing.registry import load_registry
    registry = load_registry()

    def cost(stats_rows: list[dict], model_id: str) -> dict[int, tuple[float | None, str]]:
        return {i: (total, basis) for i, (total, _tool, basis) in E.attempt_costs(stats_rows, model_id, registry).items()}
    return cost


def cmd_collect(a, s, cost_fn=None) -> int:
    draw, root = Path(a.draw), Path(a.repo_root)
    if cost_fn is None and not a.no_cost:
        try:
            cost_fn = harness_cost_fn()
        except Exception as e:                                 # registry missing or unreadable
            print(f"cannot price questions with the harness's cost functions ({e}); fix that or pass --no-cost")
            return 1
    with open(draw / f"harness_map-{a.name}.csv", newline="", encoding="utf-8-sig") as f:
        imap = {int(r["index"]): r["slot_id"] for r in csv.DictReader(f)}
    out = draw / f"runs-{a.name}"
    out.mkdir(exist_ok=True)
    problems = []
    fingerprints: dict[tuple, list] = {}
    for m in s["runs"]["models"]:
        for mode in s["runs"]["modes"]:
            name = f"response-{target_name(m['id'], mode, s)}-{a.name}.jsonl"
            cands = [root / "data/collector/samples/harness" / name, root / "data/collector/harness" / name]
            resp = next((c for c in cands if c.exists()), None)
            if resp is None:
                problems.append(f"{m['name']} / {mode}: {name} not found (run `merge` first)")
                continue
            all_rows = _jsonl(resp)
            rows = latest_by_index(all_rows)
            attempts: dict[int, int] = {}
            for r in all_rows:                                 # as the harness's retry_stats: 1 + retry_count per row
                i = (r.get("metadata") or {}).get("index", r.get("index"))
                attempts[int(i)] = attempts.get(int(i), 0) + 1 + int(r.get("retry_count") or 0)
            all_stats = _jsonl(resp.with_name(name.replace("response-", "response-stats-", 1)))
            stats = latest_by_index(all_stats)
            if mode == "mcp_plus_web":
                for i, st_row in stats.items():
                    h = st_row.get("harness") or {}
                    fp = (h.get("mcp_tools_hash"), h.get("mcp_server_version"))
                    fingerprints.setdefault(fp, []).append((m["name"], imap.get(i)))
            costs = cost_fn(all_stats, m["id"]) if cost_fn else {}
            stats_by_index: dict[int, list[dict]] = {}
            for st_row in all_stats:
                i = st_row.get("index", (st_row.get("metadata") or {}).get("index"))
                if i is not None:
                    stats_by_index.setdefault(int(i), []).append(st_row)
            bad = [i for i in imap if i not in rows or rows[i].get("status") not in ("success", "model_error")]
            if bad:
                problems.append(f"{m['name']} / {mode}: {len(bad)} questions without a final success or model_error row")
                continue
            st = stem(m["id"], mode)
            with open(out / f"{st}.responses.jsonl", "w") as fr, open(out / f"{st}.stats.jsonl", "w") as fs:
                for i, sid in imap.items():
                    c = costs.get(i, (None, None))
                    # time: the final attempt's wall clock, as the harness records it (an in-collector
                    # retry restarts the timer, so earlier attempts' time isn't recorded anywhere)
                    ms = (stats.get(i) or {}).get("total_duration_ms")
                    secs = ms / 1000 if ms is not None else rows[i].get("duration_seconds")
                    h = (stats.get(i) or {}).get("harness") or {}
                    fr.write(json.dumps({**rows[i], "slot_id": sid, "question_cost_usd": c[0], "cost_basis": c[1],
                                         "question_seconds": secs, "attempts": attempts.get(i, 1),
                                         "question_tokens": question_tokens(stats_by_index.get(i, [])),
                                         "mcp_tools_hash": h.get("mcp_tools_hash"),
                                         "mcp_server_version": h.get("mcp_server_version")},
                                        ensure_ascii=False) + "\n")
                    if i in stats:
                        fs.write(json.dumps({**stats[i], "slot_id": sid}, ensure_ascii=False) + "\n")
    if problems:
        print("collect incomplete:\n  " + "\n  ".join(problems))
        return 1
    print(f"collected {len(s['runs']['models']) * len(s['runs']['modes'])} runs into {out}")
    return report_fingerprints(fingerprints, draw / f"mcp_fingerprints-{a.name}.json", draw)


def report_fingerprints(fps: dict[tuple, list], path: Path, draw: Path) -> int:
    """Nov 11: every MCP-arm question records the server's version and a fingerprint of its tool
    list. One fingerprint across all models = every model saw identical tools. Several = the
    server changed mid-run: the file says which model and questions saw which, for rerunning."""
    snap = draw / "mcp_snapshot.json"
    pre = json.loads(snap.read_text()).get("tools_hash") if snap.exists() else None
    summary = [{"tools_hash": h, "server_version": v, "questions": len(rows),
                "models": sorted({m for m, _ in rows}), "matches_preregistered_snapshot": (h == pre) if pre else None,
                "slots_by_model": {m: sorted(sid for mm, sid in rows if mm == m) for m in sorted({m for m, _ in rows})}}
               for (h, v), rows in sorted(fps.items(), key=lambda kv: -len(kv[1]))]
    path.write_text(json.dumps(summary, indent=1))
    if not summary:
        print("no MCP-arm stats rows found")
        return 1
    if any(x["tools_hash"] is None for x in summary):
        print("some MCP-arm rows have no fingerprint: was the run made with an older harness?")
    if len(summary) == 1 and summary[0]["tools_hash"]:
        tail = "" if pre is None else (" (matches the pre-registered snapshot)" if summary[0]["matches_preregistered_snapshot"]
                                       else " (DIFFERS from the pre-registered snapshot)")
        print(f"MCP tool list identical for every MCP-arm question: {summary[0]['tools_hash']} "
              f"(server version {summary[0]['server_version']}){tail}")
    else:
        print(f"MCP tool list CHANGED during the runs: {len(summary)} fingerprints; see {path.name} for which "
              "model and questions saw which, and rerun the minority")
    return 0


def cmd_mcp_snapshot(a, s) -> int:
    """Before the runs: open one MCP session exactly as the harness does and save the server's
    identity and full tool list with its fingerprint (mcp_snapshot.json), for the pre-registration."""
    import asyncio
    root = Path(a.repo_root)
    from .harness.collection.mcp_config import check_mcp_env_vars, load_mcp_config
    from .harness.collection.collectors.harness.tools.mcp import daloopa_mcp_tools
    server = load_mcp_config(root / ".mcp.json").get("mcpServers", {}).get("daloopa")
    if server is None:
        print("no 'daloopa' server in .mcp.json")
        return 1
    check_mcp_env_vars(server)

    async def grab():
        async with daloopa_mcp_tools(server) as tools:
            return {"taken_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "url": server.get("url"), "server_name": tools.server_name, "server_version": tools.server_version,
                    "tools_hash": tools.tools_hash, "tool_count": tools.tool_count, "tools": tools.tools_snapshot}
    snap = asyncio.run(grab())
    out = Path(a.draw) / "mcp_snapshot.json"
    out.write_text(json.dumps(snap, indent=1, ensure_ascii=False))
    print(f"MCP snapshot: {snap['tool_count']} tools, fingerprint {snap['tools_hash']}, server version "
          f"{snap['server_version']} → {out}; record the fingerprint in the pre-registration")
    return 0


# ----------------------------------------------------------------------------------------------
# score
# ----------------------------------------------------------------------------------------------
def cmd_score(a, s, judge=None) -> int:
    from . import judge_v2 as J
    draw = Path(a.draw)
    keys = {k["slot_id"]: k for k in (json.loads(x) for x in (draw / "keys.jsonl").read_text().splitlines())}
    questions = {r["slot_id"]: r["question"] for r in _jsonl(draw / f"harness_questions-{a.name}.jsonl")}
    runs, out = draw / f"runs-{a.name}", draw / f"scores-{a.name}"
    out.mkdir(exist_ok=True)
    judge = judge or J.make_llm(s)
    jm = s["judge"]["model"]
    total = 0
    for m in s["runs"]["models"]:
        for mode in s["runs"]["modes"]:
            st = stem(m["id"], mode)
            responses = _jsonl(runs / f"{st}.responses.jsonl")
            path = out / f"{st}.jsonl"
            done = {r["slot_id"] for r in _jsonl(path)}           # resumable
            todo = [r for r in responses if r["slot_id"] not in done]
            with open(path, "a") as f, ThreadPoolExecutor(max_workers=a.concurrency) as ex:
                futs = {ex.submit(J.score_question, keys[r["slot_id"]], questions[r["slot_id"]], r, judge, jm): r
                        for r in todo}
                for fut in as_completed(futs):
                    f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                    f.flush()
            total += len(todo)
    print(f"scored {total} responses into {out} (judge {jm}); next: finretrieval-v2 review, then finretrieval-v2 stats")
    return 0


def main(argv=None, judge=None, cost_fn=None) -> int:
    ap = argparse.ArgumentParser(prog="finretrieval-v2 harness", description="FinRetrieval v2 on the controlled harness")
    ap.add_argument("command", choices=["export", "command", "collect", "score", "mcp-snapshot"])
    ap.add_argument("--draw", required=True)
    ap.add_argument("--name", help="run name, e.g. v2pilot or v2main (not needed for mcp-snapshot)")
    ap.add_argument("--per-type", type=int, help="export: only the first N questions of each task type "
                                                 "(bank order), for a smoke run (Nov 15)")
    ap.add_argument("--settings", default=str(settings.DEFAULT_PATH))
    ap.add_argument("--repo-root", default=".", help="where the orchestrator wrote data/collector (default: here)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--no-cost", action="store_true", help="collect without pricing questions")
    a = ap.parse_args(argv)
    if a.command != "mcp-snapshot" and not a.name:
        ap.error(f"{a.command} needs --name")
    s = settings.load(a.settings)
    if a.command == "score":
        return cmd_score(a, s, judge)
    if a.command == "collect":
        return cmd_collect(a, s, cost_fn)
    return {"export": cmd_export, "command": cmd_command, "mcp-snapshot": cmd_mcp_snapshot}[a.command](a, s)


if __name__ == "__main__":
    sys.exit(main())
