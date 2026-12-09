"""Checks for judge_v2.py with stand-in judges (no model is called)."""
import json
import shutil
import tempfile
from pathlib import Path

from finretrieval_v2 import build_keys as K
from finretrieval_v2 import judge_v2 as J
from finretrieval_v2 import settings
from prior_judge_prompt import VERIFICATION_PROMPT as PRIOR

HERE = Path(__file__).parent

# 1. the prior prompt's rules are kept word for word (except lines rewritten for several values)
rewritten = {"Extract the numeric prediction using this MANDATORY checklist:",
             "Determine if the chatbot's answer is correct by comparing to ground truth.",
             "- extracted_value: signed number without commas (e.g., \"-158528\", \"1.568\", or null if not found)",
             "- could_extract: set to false if no numeric value could be found",
             "If the chatbot provided no numeric answer or refused to answer, set could_extract = false.",
             "- expected.value: numeric part (e.g., \"1568\")", "- expected.unit: scale (e.g., \"Thousand\", \"Million\")",
             "- is_correct: true if chatbot answer matches ground truth, false otherwise",
             "Output fields:", "Output:", "  - Multiple values present? → Extract value matching question's PERIOD and UNIT"}
prior_lines = [l.strip() for l in PRIOR.splitlines() if l.strip() and "{" not in l and l.strip() not in {x.strip() for x in rewritten}]
missing = [l for l in prior_lines if l not in J.PROMPT_V2]
assert not missing, missing
print(f"prior prompt: {len(prior_lines)} lines kept verbatim")

# 2. keys from the synthetic draw → prompts
tmp = Path(tempfile.mkdtemp())
shutil.copytree(HERE / "synthetic_draw_example", tmp / "d")
cfg = tmp / "s.toml"
cfg.write_text(Path(settings.DEFAULT_PATH).read_text().replace('input_values = "normalized"', 'input_values = "as_labelled"'))
s = settings.load(cfg)
assert K.main(["build", "--draw", str(tmp / "d"), "--settings", str(cfg)]) == 0
recs = {r["slot_id"]: r for r in (json.loads(x) for x in (tmp / "d" / "keys.jsonl").read_text().splitlines())}
snap = next(r for r in recs.values() if r["task_type"] == "period_snapshot")
p = J.render_prompt(snap, "What were ...?", "Here are the figures ...")
assert p.count("\nValue ") == 5 and "within 0.1% of the key or equal at the filing's precision" in p
assert "in base units" in p
comp = next(r for r in recs.values() if r["subtype"] == "ratio")
pc = J.render_prompt(comp, "q", "a")
assert "within 0.1 percentage point" in pc and "How it is computed" in pc

# 3. the code cross-check
g = snap["graded_values"][0]                       # key in base units, unit Million
mill = g["key"] / 1e6
P = lambda v, u=None, ok=True: J.ChatbotPrediction(extracted_value=v, extracted_unit=u, could_extract=ok)
assert J.code_check(g, P(f"{mill}", "Million")) == "match"
assert J.code_check(g, P(f"{mill * 1000}", "Thousand")) == "match"
assert J.code_check(g, P(f"{mill * 1.0009}", "Million")) == "match"          # inside 0.1%
assert J.code_check(g, P(f"{mill * 1.002}", "Million")) == "mismatch"        # outside 0.1%
assert J.code_check(g, P(f"{-mill}", "Million")) == "sign_only"
assert J.code_check(g, P(None, None, False)) == "mismatch"
assert J.code_check(g, P("12", "furlongs")) == "not_checkable"
pg = {"kind": "percent", "key": 23.4, "unit": "percent", "tolerance": {"type": "absolute", "amount": 0.1, "in": "percentage points"}}
assert J.code_check(pg, P("23.45", "Percent")) == "match" and J.code_check(pg, P("0.234")) == "match"
assert J.code_check(pg, P("23.6", "Percent")) == "mismatch"
vg = {"kind": "verdict", "key": "beat", "tolerance": {"type": "exact"}}
assert J.code_check(vg, P("beat")) == "match" and J.code_check(vg, P("miss")) == "mismatch"


# 4. scoring with stand-in judges
def answer(rec, correct):
    return J.JudgeOutput(values=[J.ValueScore(
        value_index=g["index"], expected=J.ExpectedAnswer(answer=g["display"], value=str(g["key"]), unit=g["unit"] or ""),
        prediction=J.ChatbotPrediction(extracted_value=str(g["key"]), extracted_unit="", could_extract=True),
        error=J.ErrorClassification(has_error=not c, error_reason=None if c else "Response differs"),
        is_correct=c) for g, c in zip(rec["graded_values"], correct)])

row = J.score_question(snap, "q", {"status": "success", "response": "r"}, lambda _: answer(snap, [True] * 5), "stub")
assert row["all_correct"] and row["n_correct"] == 5 and not any(v["judge_code_disagree"] for v in row["values"])
row = J.score_question(snap, "q", {"status": "success", "response": "r"}, lambda _: answer(snap, [True] * 4 + [False]), "stub")
assert not row["all_correct"] and row["n_correct"] == 4          # four of five scores as wrong
assert row["values"][4]["judge_code_disagree"]                   # judge said wrong, the number matches: flagged
row = J.score_question(snap, "q", {"status": "model_error", "failure_type": "max_turns"}, None, "stub")
assert not row["all_correct"] and row["values"][0]["error"]["error_reason"] == "model_failure:max_turns"

calls = []
def flaky(prompt):                                               # first reply drops a value, the retry is fine
    calls.append(1)
    out = answer(snap, [True] * 5)
    return J.JudgeOutput(values=out.values[:4]) if len(calls) == 1 else out
assert J.score_question(snap, "q", {"status": "success", "response": "r"}, flaky, "stub")["all_correct"] and len(calls) == 2
try:
    J.score_question(snap, "q", {"status": "success", "response": "r"}, lambda _: J.JudgeOutput(values=[]), "stub")
    raise AssertionError("expected JudgeOutputError")
except J.JudgeOutputError:
    pass

# 5. settings
assert s["judge"]["reasoning_effort"] == "medium" and s["judge"]["temperature"] == 0
shutil.rmtree(tmp)
print("judge checks: OK")
