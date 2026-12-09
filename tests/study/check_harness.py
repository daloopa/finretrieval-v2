"""End-to-end check of harness_v2.py on synthetic data: export → (simulated harness) → collect →
score (stand-in judge) → report_stats → review_v2 extract."""
import csv
import json
import random
import shutil
import tempfile
from pathlib import Path

from finretrieval_v2 import build_keys as K
from finretrieval_v2 import harness_v2 as H
from finretrieval_v2 import judge_v2 as J
from finretrieval_v2 import review_v2 as R
from finretrieval_v2 import settings
from finretrieval_v2 import report_stats as RS

HERE = Path(__file__).parent
tmp = Path(tempfile.mkdtemp())
draw = tmp / "d"
shutil.copytree(HERE / "synthetic_draw_example", draw)
rows = list(csv.DictReader(open(draw / "questions.csv", newline="")))
with open(draw / "questions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows([r for r in rows if r["subtype"] != "beat_or_miss"])
cfg = tmp / "s.toml"
cfg.write_text(Path(settings.DEFAULT_PATH).read_text().replace('input_values = "normalized"', 'input_values = "as_labelled"'))
s = settings.load(cfg)
def stub_cost(stats_rows, model_id):                              # $0.10 per paid attempt
    out = {}
    for r in stats_rows:
        out[r["index"]] = (round(out.get(r["index"], (0.0, ""))[0] + 0.10, 10), "tokens")
    return out
run = lambda *args, judge=None: H.main([*args, "--draw", str(draw), "--name", "v2test", "--settings", str(cfg),
                                        "--repo-root", str(tmp / "repo")], judge=judge, cost_fn=stub_cost)
K.main(["build", "--draw", str(draw), "--settings", str(cfg)])
keys = [json.loads(x) for x in (draw / "keys.jsonl").read_text().splitlines()]

# drafted questions: all ok but one needing review
with open(draw / "drafted_questions.jsonl", "w") as f:
    for i, k in enumerate(keys):
        f.write(json.dumps({"slot_id": k["slot_id"], "status": "needs_review" if i == 3 else "ok",
                            "question": f"[{k['slot_id']}] For {k['ticker']}, as first reported, what was it?"}) + "\n")

# 1. export needs frozen keys, then every question approved
assert run("export") == 1
assert K.main(["freeze", "--draw", str(draw), "--settings", str(cfg)]) == 0
assert run("export") == 1                                          # one question not approved
with open(draw / "question_review.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["slot_id", "reviewer_ok", "reviewer_edit"])
    w.writeheader()
    w.writerow({"slot_id": keys[3]["slot_id"], "reviewer_ok": "yes", "reviewer_edit": f"[{keys[3]['slot_id']}] Edited question?"})
assert run("export") == 0
hq = [json.loads(x) for x in (draw / "harness_questions-v2test.jsonl").read_text().splitlines()]
assert len(hq) == len(keys) and hq[3]["question"].endswith("Edited question?") and hq[0]["index"] == 0
assert run("command") == 0
# Nov 15: a smoke subset, the first question of each task type
assert H.main(["export", "--draw", str(draw), "--name", "smoke", "--per-type", "1", "--settings", str(cfg)]) == 0
sm = [json.loads(x) for x in (draw / "harness_questions-smoke.jsonl").read_text().splitlines()]
assert [r["index"] for r in sm] == list(range(len(sm))) and len(sm) == len({k["task_type"] for k in keys})
assert len({r["task_type"] for r in sm}) == len(sm)
try:
    H.main(["export", "--draw", str(draw), "--settings", str(cfg)])
    raise AssertionError("export ran without --name")
except SystemExit:
    pass

# 2. a simulated harness: merged files with a retried question (error row, then success)
rng = random.Random(5)
CHANGED_MODEL = None                                               # first pass: one tool list throughout
samples = tmp / "repo/data/collector/samples/harness"
samples.mkdir(parents=True)


def simulate():
  for m in s["runs"]["models"]:
      for mode in s["runs"]["modes"]:
          name = f"response-{H.target_name(m['id'], mode, s)}-v2test.jsonl"
          with open(samples / name, "w") as fr, open(samples / name.replace("response-", "response-stats-", 1), "w") as fs:
              for q in hq:
                  if q["index"] == 0:
                      fr.write(json.dumps({"response": None, "status": "error", "metadata": {"index": 0}}) + "\n")
                      fs.write(json.dumps({"index": 0, "tool_calls": [], "input_tokens": 1000, "output_tokens": 100,
                                           "harness": {"cached_input_tokens": 4000}}) + "\n")   # the failed pass's stats
                  status = "model_error" if rng.random() < 0.02 else "success"
                  fr.write(json.dumps({"response": "answer" if status == "success" else None, "status": status,
                                       "failure_type": None if status == "success" else "max_turns",
                                       "metadata": {"index": q["index"]}}) + "\n")
                  fp = "fp_changed_after_q100" if (m["id"] == CHANGED_MODEL and q["index"] >= 100) else "fp_0123456789abcd"
                  fs.write(json.dumps({"index": q["index"], "total_duration_ms": 45000,
                                       "input_tokens": 2000, "output_tokens": 300,
                                       "harness": {"mcp_tools_hash": fp if mode == "mcp_plus_web" else None,
                                                   "mcp_server_version": "3.2.1" if mode == "mcp_plus_web" else None,
                                                   "cached_input_tokens": 8000, "cache_write_input_tokens": 500,
                                                   "prior_attempts": [{"input_tokens": 700, "output_tokens": 50}]
                                                   if q["index"] == 1 else []},
                                       "tool_calls": [{"name": "web_search", "input": {"q": "x"}}]}) + "\n")
  return name


name = simulate()
assert "oaisearch-basic" in name                                   # the Sept 26 search settings
assert run("collect") == 0
fps = json.loads((draw / "mcp_fingerprints-v2test.json").read_text())
assert len(fps) == 1 and fps[0]["tools_hash"] == "fp_0123456789abcd" and len(fps[0]["models"]) == 8
got = R._jsonl(draw / "runs-v2test" / f"{H.stem('opus-5.5', 'mcp_plus_web')}.responses.jsonl")
assert len(got) == len(keys) and got[0]["status"] in ("success", "model_error") and got[0]["slot_id"] == keys[0]["slot_id"]
assert got[0]["question_cost_usd"] == 0.2 and got[1]["question_cost_usd"] == 0.1      # both attempts of the retried question
assert got[0]["question_seconds"] == 45 and got[0]["attempts"] == 2 and got[1]["attempts"] == 1   # time: final attempt
# tokens: every paid attempt -- the failed pass, the final row, and an in-collector retry
assert got[0]["question_tokens"]["total_tokens"] == (1000 + 100 + 4000) + (2000 + 300 + 8000 + 500)
assert got[1]["question_tokens"]["total_tokens"] == (2000 + 300 + 8000 + 500) + (700 + 50)
assert got[2]["question_tokens"] == {"input_tokens": 2000, "cached_input_tokens": 8000, "cache_write_input_tokens": 500,
                                     "output_tokens": 300, "total_tokens": 10800}

assert got[0]["mcp_tools_hash"] == "fp_0123456789abcd" and got[0]["mcp_server_version"] == "3.2.1"

# a server change mid-run is caught and located
CHANGED_MODEL = "gemini-4-argon-or"
simulate()
assert run("collect") == 0
fps = json.loads((draw / "mcp_fingerprints-v2test.json").read_text())
assert len(fps) == 2
minority = next(x for x in fps if x["tools_hash"] == "fp_changed_after_q100")
assert minority["models"] == ["Gemini 4 Argon"] and len(minority["slots_by_model"]["Gemini 4 Argon"]) == len(keys) - 100
CHANGED_MODEL = None
simulate()
assert run("collect") == 0

# a missing question blocks collect
victim = samples / f"response-{H.target_name('opus-5.5', 'web_only', s)}-v2test.jsonl"
good = victim.read_text()
victim.write_text("\n".join(good.splitlines()[:-1]) + "\n")
assert run("collect") == 1
victim.write_text(good)
assert run("collect") == 0


# 3. score with a stand-in judge (MCP right more often), resumable
def stub(prompt):
    k = next(k for k in keys if f"[{k['slot_id']}]" in prompt)
    ok = rng.random() < 0.9
    return J.JudgeOutput(values=[J.ValueScore(
        value_index=g["index"], expected=J.ExpectedAnswer(answer=str(g["display"]), value=str(g["key"]), unit=g["unit"] or ""),
        prediction=J.ChatbotPrediction(extracted_value=str(g["key"]) if ok else "0", extracted_unit="", could_extract=True),
        error=J.ErrorClassification(has_error=not ok, error_reason=None if ok else "differs"), is_correct=ok)
        for g in k["graded_values"]])
assert run("score", judge=stub) == 0
sc = R._jsonl(draw / "scores-v2test" / f"{H.stem('opus-5.5', 'mcp_plus_web')}.jsonl")
assert len(sc) == len(keys) and {r["judge_model"] for r in sc} == {"gpt-6.1-sol"}
n_err = sum(r["status"] == "model_error" for f in (draw / "runs-v2test").glob("*.responses.jsonl") for r in R._jsonl(f))
n_fail = sum(r["values"][0]["error"]["error_reason"] == "model_failure:max_turns" and not r["all_correct"]
             for f in (draw / "scores-v2test").glob("*.jsonl") for r in R._jsonl(f))
assert n_err > 0 and n_fail == n_err, (n_err, n_fail)               # model failures scored wrong, no judge call
assert run("score", judge=stub) == 0                               # second pass scores nothing new
assert len(R._jsonl(draw / "scores-v2test" / f"{H.stem('opus-5.5', 'mcp_plus_web')}.jsonl")) == len(keys)

# 4. the downstream tools read these files as they are
assert RS.main(["--scores", str(draw / "scores-v2test"), "--runs", str(draw / "runs-v2test"),
                "--out", str(tmp / "report_stats.json")]) == 0
assert json.loads((tmp / "report_stats.json").read_text()), "report_stats wrote nothing"
assert R.main(["extract", "--settings", str(cfg), "--scores", str(draw / "scores-v2test"), "--runs", str(draw / "runs-v2test"),
               "--keys", str(draw / "keys.jsonl"), "--questions", str(draw / "harness_questions-v2test.jsonl"),
               "--out", str(tmp / "review")]) == 0
assert list((tmp / "review").glob("*.md"))
# 5. pre-run snapshot through the harness's own session code, stand-in server
if True:
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    root = tmp / "fqe"
    root.mkdir()
    (root / ".mcp.json").write_text(json.dumps({"mcpServers": {"daloopa": {"type": "http", "url": "http://example.invalid/mcp"}}}))
    from finretrieval_v2.harness.collection.collectors.harness.tools import mcp as M
    tool = SimpleNamespace(name="get_company_fundamentals", title=None, description="Fundamentals.",
                           inputSchema={"type": "object"}, outputSchema=None, annotations=None)

    class Sess:
        async def __aenter__(self): return self
        async def __aexit__(self, *e): return False
        async def initialize(self): return SimpleNamespace(serverInfo=SimpleNamespace(name="daloopa", version="3.2.1"))
        async def list_tools(self): return SimpleNamespace(tools=[tool])

    @asynccontextmanager
    async def transport(url, *, http_client=None, terminate_on_close=True):
        yield ("r", "w", lambda: None)
    M.streamable_http_client, M.ClientSession = transport, (lambda r, w: Sess())
    assert H.main(["mcp-snapshot", "--draw", str(draw), "--name", "v2test", "--settings", str(cfg),
                   "--repo-root", str(root)]) == 0
    snap = json.loads((draw / "mcp_snapshot.json").read_text())
    assert snap["server_version"] == "3.2.1" and snap["tool_count"] == 1
    assert snap["tools_hash"] == M.tool_list_fingerprint([tool])[0] and snap["tools"][0]["name"] == "get_company_fundamentals"
    fps_rows = {("fp_0123456789abcd", "3.2.1"): [("Opus 5.5", "s1")]}
    H.report_fingerprints(fps_rows, tmp / "fp.json", draw)
    assert json.loads((tmp / "fp.json").read_text())[0]["matches_preregistered_snapshot"] is False

shutil.rmtree(tmp)
print("harness checks: OK (export → collect → score → report_stats → review, end to end)")
