"""Scoring prompt template for LLM judge."""

VERIFICATION_PROMPT = """You are scoring a chatbot's response to a financial question.

# Ground Truth
Company: {company} ({ticker})
Metric: {metric}
Period: {period}
Value: {value}
Unit: {unit}

Question: {question}
Answer: {answer}

---

# Task 1: Extract Chatbot's Prediction

Chatbot Response:
{chatbot_response}

Extract the numeric prediction using this MANDATORY checklist:

□ STEP 1 - LOCATE VALUE
  - Multiple values present? → Extract value matching question's PERIOD and UNIT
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

Output:
- extracted_value: signed number without commas (e.g., "-158528", "1.568", or null if not found)
- extracted_unit: scale (e.g., "Million", "Thousand", "Percent", or null if missing)
- currency: if present (e.g., "AED", "USD")
- could_extract: set to false if no numeric value could be found

If the chatbot provided no numeric answer or refused to answer, set could_extract = false.

---

# Task 2: Compare with Unit Awareness

Determine if the chatbot's answer is correct by comparing to ground truth.

NOTE: The question may request a specific unit (e.g., "in USD thousands"). The chatbot's answer is CORRECT
if the value is accurate, regardless of which unit form is used, as long as they are mathematically equivalent.

CORRECT if:
- MANDATORY: Convert units before comparing. Never fail due to unit mismatch when values are equivalent:
  - "13.359 million" = "13,359 thousand" ✓ (13.359 × 1000 = 13359)
  - "1.568 million" = "1,568 thousand" ✓
  - "158.528 million" = "158,528 thousand" ✓
  - "1,568,000" = "1,568 thousand" ✓ (base units expansion)
- Sign tolerance for directional questions:
  - Question asks about "outflow/decline/loss" + response gives magnitude with context → CORRECT
  - Example: Expected "-10,000" | Response "10,000 (cash outflow)" → CORRECT
  - Example: Expected "-10,000" | Response "10,000" with no directional context → INCORRECT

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

Output fields:
- expected.answer: the ground truth answer text
- expected.value: numeric part (e.g., "1568")
- expected.unit: scale (e.g., "Thousand", "Million")
- expected.currency: currency code if applicable (e.g., "USD", "AED", or null)
- is_correct: true if chatbot answer matches ground truth, false otherwise
- error.has_error: true if there is an error, false if correct
- error.error_reason: symptom-focused mismatch description (or null if correct)

Return the complete structured result.
"""
