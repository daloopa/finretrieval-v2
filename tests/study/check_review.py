"""Checks for review_v2.py: a full review cycle on synthetic data."""
import csv
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

from finretrieval_v2 import build_keys as K
from finretrieval_v2 import review_v2 as R
from finretrieval_v2 import settings
HERE = Path(__file__).parent
tmp = Path(tempfile.mkdtemp())
draw = tmp / "d"
shutil.copytree(HERE / "synthetic_draw_example", draw)
rows = list(csv.DictReader(open(draw / "questions.csv", newline="")))
with open(draw / "questions.csv", "w", newline="") as f:          # drop beat-or-miss so keys can be frozen
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows([r for r in rows if r["subtype"] != "beat_or_miss"])
cfg = tmp / "s.toml"
cfg.write_text(Path(settings.DEFAULT_PATH).read_text().replace('input_values = "normalized"', 'input_values = "as_labelled"'))
s = settings.load(cfg)
assert K.main(["build", "--draw", str(draw), "--settings", str(cfg)]) == 0
assert K.main(["freeze", "--draw", str(draw), "--settings", str(cfg)]) == 0
keys = [json.loads(x) for x in (draw / "keys.jsonl").read_text().splitlines()]

# stand-in scores, responses and tool calls for the MCP mode; a few failures per model
rng = random.Random(3)
scores, runs = tmp / "scores", tmp / "runs"
scores.mkdir(); runs.mkdir()
fail_slots = set()
for m in s["runs"]["models"]:
    stem = R.file_stem(m["id"], "mcp_plus_web")
    with open(scores / f"{stem}.jsonl", "w") as fs, open(runs / f"{stem}.responses.jsonl", "w") as fr, \
         open(runs / f"{stem}.stats.jsonl", "w") as ft:
        for k in keys[:60]:
            ok = rng.random() > 0.1
            if not ok:
                fail_slots.add(k["slot_id"])
            vals = [{"value_index": g["index"], "is_correct": ok or i > 0,
                     "prediction": {"extracted_value": "1", "extracted_unit": "Million", "could_extract": True},
                     "error": {"has_error": not (ok or i > 0), "error_reason": None if ok or i > 0 else "Response 1M vs expected"},
                     "code_check": "mismatch", "judge_code_disagree": False} for i, g in enumerate(k["graded_values"])]
            fs.write(json.dumps({"slot_id": k["slot_id"], "all_correct": all(v["is_correct"] for v in vals),
                                 "n_values": len(vals), "n_correct": sum(v["is_correct"] for v in vals), "values": vals,
                                 "judge_model": "gpt-6.1-sol", "task_type": k["task_type"]}) + "\n")
            fr.write(json.dumps({"response": "The figure was 1 million.", "status": "success",
                                 "metadata": {"slot_id": k["slot_id"]}}) + "\n")
            ft.write(json.dumps({"index": 0, "metadata": {"slot_id": k["slot_id"]}, "slot_id": k["slot_id"],
                                 "tool_calls": [{"name": "mcp__daloopa__get_company_fundamentals",
                                                 "input": {"series_ids": [1]}, "output": {"rows": 1}, "is_error": False}]}) + "\n")

# 1. extract: one dossier per failed question, in the prior layout
rev = tmp / "review"
assert R.main(["extract", "--settings", str(cfg), "--scores", str(scores), "--runs", str(runs),
               "--keys", str(draw / "keys.jsonl"), "--out", str(rev)]) == 0
files = sorted(rev.glob("*.md"))
assert len(files) == len(fail_slots) > 5
txt = files[0].read_text()
for part in ("### Configuration results", "#### Opus 5.5", "**Tool Calls** (1):", "**Root Cause**: `TODO`",
             "**Key Check 1**: `TODO`", "**Override**: none", "mcp__daloopa__get_company_fundamentals"):
    assert part in txt, part

# 2. collect refuses an unfinished review
assert R.main(["collect", "--settings", str(cfg), "--review", str(rev), "--keys", str(draw / "keys.jsonl"), "--reviewer", "R1"]) == 1

# 3. fill in every dossier: one key found wrong, one judge override, the rest agent errors
first_sid = R.parse_dossier(files[0].read_text())["slot_id"]
first_key = next(k for k in keys if k["slot_id"] == first_sid)
for i, f in enumerate(files):
    t = f.read_text()
    t = t.replace("**Root Cause**: `TODO` — evidence: ", "**Root Cause**: `agent/period_confusion` — evidence: asked FY2023, answered FY2022")
    if i == 0:
        t = t.replace("**Key Check 1**: `TODO` | filing value: | evidence: ",
                      "**Key Check 1**: `wrong` | filing value: 1234.5 | evidence: https://example.com/10-K#p12")
        t = re.sub(r"\*\*Override\*\*: none", "**Override**: Opus 5.5 | value 1 | correct | unit stated in thousands, equivalent | evidence: response line 2", t)
    t = re.sub(r"\*\*Key Check (\d+)\*\*: `TODO` \| filing value: \| evidence: ", r"**Key Check \1**: `matches` | filing value: | evidence: ", t)
    f.write_text(t)
bad = files[1].read_text()
files[1].write_text(bad.replace("`agent/period_confusion`", "`agent/made_up`", 1))
assert R.main(["collect", "--settings", str(cfg), "--review", str(rev), "--keys", str(draw / "keys.jsonl"), "--reviewer", "R1"]) == 1
files[1].write_text(bad)
assert R.main(["collect", "--settings", str(cfg), "--review", str(rev), "--keys", str(draw / "keys.jsonl"), "--reviewer", "R1"]) == 0
summary = (rev / "summary.md").read_text()
assert "agent/period_confusion" in summary and "| **Total** |" in summary
fixes = list(csv.DictReader(open(rev / "key_fixes.csv")))
assert len(fixes) == 1 and fixes[0]["slot_id"] == first_sid and fixes[0]["new_key"] == "1234.5"

# 4. the key fix goes through build_keys fix; the frozen keys stay intact
assert K.main(["fix", "--draw", str(draw), "--settings", str(cfg), "--fixes", str(rev / "key_fixes.csv")]) == 0
corrected = {json.loads(x)["slot_id"]: json.loads(x) for x in (draw / "keys_corrected.jsonl").read_text().splitlines()}
assert corrected[first_sid]["graded_values"][0]["key"] == 1234.5
assert K.main(["verify", "--draw", str(draw), "--settings", str(cfg)]) == 0

# 5. judge overrides go to a copy of the scores
ovs = list(csv.DictReader(open(rev / "score_overrides.csv")))
opus_failed_first = first_sid in R._by_slot(R._jsonl(scores / f"{R.file_stem('opus-5.5', 'mcp_plus_web')}.jsonl")) and \
    not R._by_slot(R._jsonl(scores / f"{R.file_stem('opus-5.5', 'mcp_plus_web')}.jsonl"))[first_sid]["all_correct"]
assert len(ovs) == 1
out = tmp / "scores_corrected"
assert R.main(["apply", "--settings", str(cfg), "--scores", str(scores), "--overrides", str(rev / "score_overrides.csv"), "--out", str(out)]) == 0
stem = R.file_stem("opus-5.5", "mcp_plus_web")
new = R._by_slot(R._jsonl(out / f"{stem}.jsonl"))[first_sid]
old = R._by_slot(R._jsonl(scores / f"{stem}.jsonl"))[first_sid]
assert new["overridden"] and new["values"][0]["is_correct"] and new["values"][0]["overrides"][0]["checked_by"] == "R1"
assert "overridden" not in old                                   # originals untouched

# 6. re-running extract never overwrites a filled-in dossier
before = files[0].read_text()
R.main(["extract", "--settings", str(cfg), "--scores", str(scores), "--runs", str(runs), "--keys", str(draw / "keys.jsonl"), "--out", str(rev)])
assert files[0].read_text() == before
shutil.rmtree(tmp)
print(f"review checks: OK ({len(fail_slots)} failed questions reviewed in the test)")
