"""FinRetrieval v2 judge: the prior study's judge (the harness's scoring module), extended.

Kept from the prior judge: the two-task prompt (extract the prediction with the same checklist,
then compare with unit awareness and the same sign rule), the output fields (expected,
prediction, error, is_correct), symptom-only error reasons, and scoring a model failure as
wrong without calling the judge.

Changed for v2 (plan, Nov 9-11):
  - several values per question (snapshot, series: five; beat or miss: actual and verdict), one
    verdict each; the question is correct only if every value is (computed here, not by the judge)
  - each value's tolerance is stated numerically, from the key file
  - a verdict value (beat / miss / in line) is matched by meaning
  - a deterministic cross-check re-tests each extracted number against the key and records any
    disagreement with the judge; it never overrides the judge (it feeds the pilot's agreement gate)

The judge model and request settings come from study_settings.toml. make_llm()
uses its create_llm (reasoning models get reasoning_effort instead of temperature).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from typing import Callable

from pydantic import BaseModel, Field

# ----------------------------------------------------------------------------------------------
# Output schema: the prior ScoringOutput's fields, one block per value
# ----------------------------------------------------------------------------------------------


class ExpectedAnswer(BaseModel):
    answer: str = Field(description="The ground truth as text")
    value: str = Field(description="Numeric part (e.g., '1568'), or the verdict word")
    unit: str = Field(description="Scale (e.g., 'Thousand', 'Million', 'Percent'), or '' for a verdict")
    currency: str | None = Field(default=None, description="Currency code if applicable")


class ChatbotPrediction(BaseModel):
    extracted_value: str | None = Field(default=None, description="Signed number without commas, or the verdict word")
    extracted_unit: str | None = Field(default=None, description="Scale (e.g., 'Million'), or null")
    currency: str | None = Field(default=None, description="Currency code if present")
    could_extract: bool = Field(description="False if no value for this item was found")


class ErrorClassification(BaseModel):
    has_error: bool
    error_reason: str | None = Field(default=None, description="Symptom-focused mismatch description, or null")


class ValueScore(BaseModel):
    value_index: int = Field(description="The value's number in the ground truth list (1, 2, ...)")
    expected: ExpectedAnswer
    prediction: ChatbotPrediction
    error: ErrorClassification
    is_correct: bool


class JudgeOutput(BaseModel):
    """The schema the judge is asked for."""
    values: list[ValueScore]


# ----------------------------------------------------------------------------------------------
# Prompt: the prior VERIFICATION_PROMPT, extended. Unchanged wording is kept verbatim.
# ----------------------------------------------------------------------------------------------
PROMPT_V2 = """You are scoring a chatbot's response to a financial question.

# Ground Truth
Company: {company} ({ticker})

Question: {question}

The question has {n} value(s) to score. Each has its own tolerance.
{values_block}
---

# Task 1: Extract Chatbot's Prediction

Chatbot Response:
{chatbot_response}

For EACH value above, extract the chatbot's prediction using this MANDATORY checklist:

□ STEP 1 - LOCATE VALUE
  - Find the value matching THIS item's METRIC and PERIOD (the response may give several)
  - Multiple values present? → Extract value matching the item's PERIOD and UNIT
  - Table AND prose present? → Prefer TABLE value (more explicit)
  - Precise AND rounded? → Match question's requested precision

□ STEP 2 - HANDLE SIGN
  - Parentheses "(X)" → negative: "(1,234)" → "-1234"
  - Context words → negative: "outflow", "decline", "loss", "decrease", "used", "paid", "deficit"
  - Question asks about outflow + response gives magnitude with directional word → negative
  Example: "£13.5 million (cash outflow)" → extracted_value: "-13.5"

□ STEP 3 - NORMALIZE NUMBER
  - Remove ALL commas: "158,528" → "158528" (commas are NEVER decimals in financial figures)
  - Keep decimal points: "1,234.56" → "1234.56"

□ STEP 4 - CONVERT UNITS (before comparing)
  - thousand ↔ million: multiply/divide by 1000
  - "13.359 million" = "13,359 thousand" ✓

For a VERDICT item (beat / miss / in line), extract the chatbot's conclusion as one of
"beat", "miss" or "in line", by meaning: "beat", "better than the midpoint" → beat; "missed",
"worse than the midpoint" → miss; "met", "at the midpoint" → in line. If the chatbot only says
above or below the midpoint, use the side the item's Metric line names as a beat (for a metric
where lower is better, below the midpoint is a beat).

Output for each item:
- extracted_value: signed number without commas (e.g., "-158528", "1.568"), the verdict word, or null if not found
- extracted_unit: scale (e.g., "Million", "Thousand", "Percent", or null if missing)
- currency: if present (e.g., "AED", "USD")
- could_extract: set to false if no value for this item could be found

If the chatbot provided no answer for an item or refused to answer, set could_extract = false for it.

---

# Task 2: Compare with Unit Awareness

For EACH item, determine if the chatbot's answer is correct by comparing to the ground truth,
within that item's stated tolerance.

NOTE: The question may request a specific unit (e.g., "in USD thousands"). The chatbot's answer is CORRECT
if the value is accurate, regardless of which unit form is used, as long as they are mathematically equivalent.

CORRECT if:
- MANDATORY: Convert units before comparing. Never fail due to unit mismatch when values are equivalent:
  - "13.359 million" = "13,359 thousand" ✓ (13.359 × 1000 = 13359)
  - "1.568 million" = "1,568 thousand" ✓
  - "158.528 million" = "158,528 thousand" ✓
  - "1,568,000" = "1,568 thousand" ✓ (base units expansion)
- The converted value is within the item's tolerance of the ground truth:
  - "within 0.1% of the key" = |response − key| ≤ 0.001 × |key|, or equal at the precision the
    filing reports (a figure reported to one decimal and rounded consistently is correct)
  - "within 0.1 percentage point" = |response − key| ≤ 0.1, both in percent
  - "within 0.01" = |response − key| ≤ 0.01
  - A percentage may be written as a decimal (0.234 = 23.4%) and a ratio with or without "x"
- Sign tolerance for directional questions:
  - Question asks about "outflow/decline/loss" + response gives magnitude with context → CORRECT
  - Example: Expected "-10,000" | Response "10,000 (cash outflow)" → CORRECT
  - Example: Expected "-10,000" | Response "10,000" with no directional context → INCORRECT
- A VERDICT item is correct only if the extracted verdict is the same as the ground truth

Each item is judged on its own: a wrong item does not make another item wrong.

INCORRECT - Describe the mismatch in error_reason:
- State the observable difference factually (response value vs expected value)
- Include magnitude if relevant (e.g., "1000x difference", "opposite sign")
- Note what was returned vs expected (values, units, or "no value provided")
- Do NOT assign blame or speculate on root cause
- Keep to 1 sentence, focused on observable symptoms

Examples of good error_reason:
- "Response 452,573K vs expected 452.573K (1000x magnitude difference)"
- "Response -16,630K vs expected -53K (different value entirely)"
- "No numeric value provided; chatbot stated data not found"
- "Response 13,970M vs expected 13,126M (different figure for same metric)"
- "Response 1,640M vs expected -858M (different magnitude and sign)"
- "Response 23.9% vs expected 23.4% (0.5 point difference, outside 0.1 point tolerance)"

Output, one entry per item, in the ground truth's order:
- value_index: the item's number (1, 2, ...)
- expected.answer: the ground truth answer text
- expected.value: numeric part (e.g., "1568"), or the verdict word
- expected.unit: scale (e.g., "Thousand", "Million", "Percent"), or "" for a verdict
- expected.currency: currency code if applicable (e.g., "USD", "AED", or null)
- is_correct: true if the chatbot's answer for this item matches the ground truth, false otherwise
- error.has_error: true if there is an error, false if correct
- error.error_reason: symptom-focused mismatch description (or null if correct)

Return the complete structured result.
"""

UNIT_WORDS = {"": 1.0, "unit": 1.0, "units": 1.0, "one": 1.0, "thousand": 1e3, "thousands": 1e3, "k": 1e3,
              "million": 1e6, "millions": 1e6, "m": 1e6, "mm": 1e6, "mn": 1e6,
              "billion": 1e9, "billions": 1e9, "b": 1e9, "bn": 1e9, "trillion": 1e12, "t": 1e12}


def tolerance_text(t: dict) -> str:
    if t["type"] == "exact":
        return "exact match of the verdict"
    if t["type"] == "absolute" and t.get("in") == "percentage points":
        return f"within {t['amount']:g} percentage point"
    if t["type"] == "absolute":
        return f"within {t['amount']:g}"
    pct = t["amount"] * 100
    tail = " or equal at the filing's precision" if t.get("or") else ""
    return f"within {pct:g}% of the key{tail}"


def _base_text(g: dict) -> str:
    """The key in full, beside its display form, for scaled reported values."""
    if g["kind"] != "reported" or not isinstance(g["key"], (int, float)):
        return ""
    if (g.get("unit") or "").lower().startswith("percent"):
        return ""
    return f" (= {g['key']:,.10g} in base units)"


def values_block(rec: dict) -> str:
    lines = []
    for g in rec["graded_values"]:
        lines.append(
            f"\nValue {g['index']}:\n"
            f"  Metric: {g['label']}\n"
            f"  Period: {g.get('fiscal_period', '')}\n"
            f"  Value: {g['display']}{_base_text(g)}\n"
            f"  Unit: {g.get('unit') or '(not specified)'}\n"
            f"  Tolerance: {tolerance_text(g['tolerance'])}"
            + (f"\n  How it is computed: {g['formula']}" if g.get("formula") else "")
        )
    return "\n".join(lines) + "\n"


def render_prompt(rec: dict, question: str, chatbot_response: str) -> str:
    text = PROMPT_V2.format(company=rec["company"], ticker=rec["ticker"], question=question,
                            n=len(rec["graded_values"]), values_block=values_block(rec),
                            chatbot_response=chatbot_response)
    if rec.get("task_type") == "cross_company":     # Nov 13: five companies; each value's label names its own
        names = [(src.get("company"), src.get("ticker")) for g in rec["graded_values"] for src in g["sources"][:1]]
        text = text.replace(f"Company: {rec['company']} ({rec['ticker']})",
                            "Companies: " + ", ".join(f"{c} ({t})" for c, t in names), 1)
    return text


# ----------------------------------------------------------------------------------------------
# Deterministic cross-check (records disagreements; never overrides the judge)
# ----------------------------------------------------------------------------------------------
def _to_float(text: str | None) -> float | None:
    if text is None:
        return None
    t = str(text).strip().replace(",", "").replace("%", "").rstrip("x")
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    try:
        x = float(t)
    except ValueError:
        return None
    return -x if neg else x


def code_check(g: dict, p: ChatbotPrediction) -> str:
    """'match', 'mismatch', 'sign_only' (magnitude matches, sign differs) or 'not_checkable'."""
    if not p.could_extract:
        return "mismatch"
    if g["kind"] == "verdict":
        return "match" if (p.extracted_value or "").strip().lower() == g["key"] else "mismatch"
    x = _to_float(p.extracted_value)
    if x is None:
        return "not_checkable"
    unit = (p.extracted_unit or "").strip().lower()
    t, key = g["tolerance"], float(g["key"])
    percentish = g["kind"] in ("percent", "percent_change", "change_points") or (g.get("unit") or "").lower().startswith("percent")
    if percentish:
        cands = [x, x * 100] if abs(x) < 1.5 and abs(key) >= 1.5 else [x]     # 0.234 written for 23.4%
    elif g["kind"] in ("ratio", "currency_per_unit"):
        cands = [x * UNIT_WORDS.get(unit, 1.0)] if unit in UNIT_WORDS else [x]
    else:
        if unit not in UNIT_WORDS:
            return "not_checkable"
        cands = [x * UNIT_WORDS[unit]]
    def ok(v):
        if t["type"] == "absolute":
            return abs(v - key) <= t["amount"] + 1e-12
        return abs(v - key) <= t["amount"] * abs(key) + 1e-9
    if any(ok(v) for v in cands):
        return "match"
    if any(ok(-v) for v in cands):
        return "sign_only"
    return "mismatch"


# ----------------------------------------------------------------------------------------------
# Scoring one question
# ----------------------------------------------------------------------------------------------
class JudgeOutputError(ValueError):
    pass


def check_output(rec: dict, out: JudgeOutput) -> None:
    want = [g["index"] for g in rec["graded_values"]]
    got = [v.value_index for v in out.values]
    if sorted(got) != want:
        raise JudgeOutputError(f"judge returned value indices {got}, expected {want}")
    for v in out.values:
        if v.is_correct == v.error.has_error:
            raise JudgeOutputError(f"value {v.value_index}: is_correct and has_error disagree")


def model_failure_output(rec: dict, failure: str) -> JudgeOutput:
    return JudgeOutput(values=[
        ValueScore(value_index=g["index"],
                   expected=ExpectedAnswer(answer=str(g["display"]), value=str(g["key"]), unit=g.get("unit") or ""),
                   prediction=ChatbotPrediction(could_extract=False),
                   error=ErrorClassification(has_error=True, error_reason=f"model_failure:{failure}"),
                   is_correct=False)
        for g in rec["graded_values"]])


def score_question(rec: dict, question: str, response: dict, judge: Callable[[str], JudgeOutput] | None,
                   judge_model: str, max_tries: int = 2) -> dict:
    """One score row. `response` is a harness row: status, response text, failure_type."""
    if response.get("status") == "model_error":
        out = model_failure_output(rec, response.get("failure_type") or "unknown")
        judged = False
    else:
        prompt = render_prompt(rec, question, response.get("response") or "")
        last = None
        for _ in range(max_tries):
            try:
                out = judge(prompt)
                check_output(rec, out)
                break
            except JudgeOutputError as e:
                last = e
        else:
            raise JudgeOutputError(f"{rec['slot_id']}: {last}")
        judged = True
    by_idx = {g["index"]: g for g in rec["graded_values"]}
    values = []
    for v in sorted(out.values, key=lambda v: v.value_index):
        d = v.model_dump()
        d["code_check"] = code_check(by_idx[v.value_index], v.prediction) if judged else "not_judged"
        d["judge_code_disagree"] = judged and d["code_check"] in ("match", "mismatch") and (
            (d["code_check"] == "match") != v.is_correct)
        values.append(d)
    return {
        "slot_id": rec["slot_id"], "task_type": rec["task_type"], "category": rec["category"],
        "region": rec["region"], "ticker": rec["ticker"],
        "all_correct": all(v["is_correct"] for v in values) and len(values) == len(rec["graded_values"]),
        "n_values": len(values), "n_correct": sum(v["is_correct"] for v in values),
        "any_could_not_extract": any(not v["prediction"]["could_extract"] for v in values),
        "values": values, "judge_model": judge_model,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def make_llm(s: dict) -> Callable[[str], JudgeOutput]:
    """The judge as configured in the settings, via the harness's create_llm."""
    from finretrieval_v2.harness.llm_config import MODEL_REGISTRY, create_llm
    from . import settings
    settings.load_repo_env()
    j = s["judge"]
    alias = j["model"]
    if alias not in MODEL_REGISTRY:
        raise ValueError(f"judge model {alias!r} is not in the harness's MODEL_REGISTRY; add it first")
    kwargs = {"model": alias}
    if MODEL_REGISTRY[alias].reasoning_model:
        kwargs["reasoning_effort"] = j["reasoning_effort"]
    else:
        kwargs["temperature"] = j["temperature"]
    llm = create_llm(**kwargs).with_structured_output(JudgeOutput)
    return llm.invoke
