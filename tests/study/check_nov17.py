"""Checks for the Nov 17 change from the pilot: review_v2.py --arms both (web-only failures in the
review). No database or network."""
import json
import sys
import tempfile
from pathlib import Path

from finretrieval_v2 import review_v2 as R
ok = True


def expect(cond, msg):
    global ok
    if not cond:
        ok = False
        print("FAIL:", msg)


# ---- review_v2: web-only configurations load under their own name; overrides map back to the mode
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    s = {"runs": {"models": [{"name": "Opus 5.5", "id": "opus-5.5"}]}}
    row = lambda sid, okv: json.dumps({"slot_id": sid, "all_correct": okv})
    (d / "opus-5.5__mcp_plus_web.jsonl").write_text(row("q1", True) + "\n")
    (d / "opus-5.5__web_only.jsonl").write_text(row("q1", False) + "\n")
    runs = R.load_all(d, None, s, (R.MCP_MODE, R.WEB_MODE))
    expect(set(runs) == {"Opus 5.5", "Opus 5.5" + R.WEB_SUFFIX}, f"both arms loaded: {set(runs)}")
    expect(set(R.load_all(d, None, s)) == {"Opus 5.5"}, "default stays MCP-only, as in the pilot")
    failed = sorted({sid for r in runs.values() for sid, sc in r["scores"].items() if not sc["all_correct"]})
    expect(failed == ["q1"], "a web-only failure is reviewed")

print("Nov 17 checks: OK" if ok else "Nov 17 checks: FAILED")
sys.exit(0 if ok else 1)
