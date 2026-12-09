"""Checks for build_keys.py on the synthetic example draw (values there are in the labelled unit)."""
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

from finretrieval_v2 import build_keys as K
from finretrieval_v2 import settings
HERE = Path(__file__).parent
tmp = Path(tempfile.mkdtemp())
draw = tmp / "draw"
shutil.copytree(HERE / "synthetic_draw_example", draw)
cfg = tmp / "study_settings.toml"
cfg.write_text(Path(settings.DEFAULT_PATH).read_text().replace('input_values = "normalized"', 'input_values = "as_labelled"'))
s = settings.load(cfg)
run = lambda *args: K.main([*args, "--draw", str(draw), "--settings", str(cfg)])
keys = lambda name="keys.jsonl": [json.loads(x) for x in (draw / name).read_text().splitlines()]

# 1. build: every question keyed; beat-or-miss pending until actuals are supplied
assert run("build") == 0
recs = keys()
man = json.loads((draw / "keys_manifest.json").read_text())
bom = [r for r in recs if r["subtype"] == "beat_or_miss"]
n_bom = sum(q["task_type"] == "computation" and q["category"] == "guidance_outlook" for q in K.load_questions(draw))   # 17 of 500
assert len(recs) == 500 and len(bom) == n_bom                            # Nov 13: 5 types x 100
assert {p["reason"] for p in man["pending"]} == {"guidance_actual_missing"} and len(man["pending"]) == n_bom
assert not any("sign_change" in r["key_flags"] for r in recs)          # never drawn
# Nov 13: cross-company keys carry each value's own company, and its label names it
for r in recs:
    if r["task_type"] == "cross_company":
        srcs = [g["sources"][0] for g in r["graded_values"]]
        assert len({x["company_id"] for x in srcs}) == 5 and all(x["ticker"] in g["label"] for x, g in zip(srcs, r["graded_values"]))
n_vals = {"single_value": 1, "period_snapshot": 5, "time_series": 5, "cross_company": 5}
for r in recs:
    if r["task_type"] in n_vals:
        assert len(r["graded_values"]) == n_vals[r["task_type"]] and not r["inputs"]
    elif r["subtype"] != "beat_or_miss":
        assert len(r["graded_values"]) == 1 and len(r["inputs"]) >= 1
        assert math.isfinite(r["graded_values"][0]["key"])
assert run("freeze") == 1                                   # refuses while keys are pending

# 2. computation keys by hand
q = {x["slot_id"]: x for x in K.load_questions(draw)}
chg = next(r for r in recs if r["subtype"] == "change_over_time" and not r["key_flags"])
v = {x["role"]: x["value"] for x in q[chg["slot_id"]]["values"]}
assert math.isclose(chg["graded_values"][0]["key"], (v["input_later"] / v["input_earlier"] - 1) * 100)
# the two worked examples: a loss shrinking from 100 to 50, capex growing from -100 to -150
q0 = {"slot_id": "x", "subtype": "change_over_time", "flags": []}
mk = lambda a, b: [{"role": "input_earlier", "value": a, "unit": "Million", "series_name": "L", "fiscal_period": "2024FY",
                    "calendar_end": "", "series_id": 1, "fundamental_id": 1, "source_url": ""},
                   {"role": "input_later", "value": b, "unit": "Million", "series_name": "L", "fiscal_period": "2025FY",
                    "calendar_end": "", "series_id": 1, "fundamental_id": 2, "source_url": ""}]
g, fl, why = K.computation_keys(q0, mk(-100, -50), s, {})
assert math.isclose(g[0]["key"], -50) and "both_negative_size_change" in fl and "size of" in g[0]["label"]
g, fl, why = K.computation_keys(q0, mk(-100, -150), s, {})
assert math.isclose(g[0]["key"], 50)
g, fl, why = K.computation_keys(q0, mk(-100, 50), s, {})
assert not g and why == "sign_change_should_have_been_redrawn"
fixed = next(r for r in recs if r["subtype"] == "ratio" and not any(f.startswith("named:") for f in r["key_flags"]))
v = {x["role"]: x["value"] for x in q[fixed["slot_id"]]["values"]}
assert math.isclose(fixed["graded_values"][0]["key"], v["numerator"] / v["denominator"] * 100)

# 4. beat-or-miss with analyst actuals: above, below and at the midpoint
acts = tmp / "guidance_actuals.csv"
cols = ["slot_id", "actual_value", "actual_unit", "actual_fundamental_id", "actual_source_url",
        "actual_label", "actual_fiscal_period", "range_is_initial", "beat_direction"]
want = {}
with open(acts, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for i, r in enumerate(bom):
        v = {x["role"]: x for x in q[r["slot_id"]]["values"]}
        lo, hi = sorted([v["guidance_low"]["value"], v["guidance_high"]["value"]])   # synthetic ranges can be inverted
        mid = (lo + hi) / 2
        a = [hi + 1, lo - 1, mid][i % 3]
        d = "higher" if (i // 3) % 2 == 0 else "lower"     # Nov 14: lower is better for costs
        verdicts = ["beat", "miss", "in line"] if d == "higher" else ["miss", "beat", "in line"]
        want[r["slot_id"]] = verdicts[i % 3] if lo != hi or i % 3 == 2 else None
        w.writerow({"slot_id": r["slot_id"], "actual_value": a, "actual_unit": v["guidance_low"]["unit"],
                    "actual_fundamental_id": 1, "actual_source_url": "https://example.com/filing",
                    "actual_label": "Revenue", "actual_fiscal_period": "2026FY", "range_is_initial": "yes",
                    "beat_direction": d})
assert run("build", "--actuals", str(acts)) == 0
recs = keys()
assert not json.loads((draw / "keys_manifest.json").read_text())["pending"]
for r in recs:
    if r["subtype"] == "beat_or_miss":
        assert [g["kind"] for g in r["graded_values"]] == ["reported", "verdict"]
        if want[r["slot_id"]]:
            assert r["graded_values"][1]["key"] == want[r["slot_id"]], (r["slot_id"], r["graded_values"][1])
        v = {x["role"]: x["value"] for x in q[r["slot_id"]]["values"]}
        assert ("range_low_above_high" in r["key_flags"]) == (v["guidance_low"] > v["guidance_high"])
        vd = r["graded_values"][1]
        assert vd["beat_direction"] in ("higher", "lower") and vd["beat_direction"] in vd["label"], vd
assert any(r["graded_values"][1]["beat_direction"] == "lower" for r in recs if r["subtype"] == "beat_or_miss")

# 5. sample for the pilot key check
assert run("sample", "--share", "0.1") == 0
assert len(list(csv.DictReader(open(draw / "key_check_sample.csv")))) > 100

# 6. freeze, verify, refuse to rebuild, detect tampering
assert run("freeze") == 0 and run("verify") == 0
assert run("build", "--actuals", str(acts)) == 1
good = (draw / "keys.jsonl").read_text()
(draw / "keys.jsonl").write_text(good.replace('"key": ', '"key":  ', 1))
assert run("verify") == 1
(draw / "keys.jsonl").write_text(good)
assert run("verify") == 0

# 7. post-run fixes: logged, checked, applied to a copy only
target = next(r for r in recs if r["task_type"] == "single_value")
old = target["graded_values"][0]["key"]
fx = tmp / "key_fixes.csv"
row = {"slot_id": target["slot_id"], "value_index": 1, "old_key": old, "new_key": old * 1000,
       "cause": "unit scale in Daloopa", "evidence_url": "https://example.com/10-K#p45",
       "checked_by": "R1", "date": "2026-11-21"}
def write_fixes(rows):
    with open(fx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=K.FIX_COLS)
        w.writeheader()
        w.writerows(rows)
write_fixes([{**row, "old_key": old + 1}])
assert K.main(["fix", "--draw", str(draw), "--settings", str(cfg), "--fixes", str(fx)]) == 1   # old key mismatch
write_fixes([{**row, "evidence_url": ""}])
assert K.main(["fix", "--draw", str(draw), "--settings", str(cfg), "--fixes", str(fx)]) == 1   # no evidence
write_fixes([row])
assert K.main(["fix", "--draw", str(draw), "--settings", str(cfg), "--fixes", str(fx)]) == 0
fixed_rec = next(r for r in keys("keys_corrected.jsonl") if r["slot_id"] == target["slot_id"])
assert fixed_rec["graded_values"][0]["key"] == old * 1000 and fixed_rec["graded_values"][0]["fixes"]
assert run("verify") == 0                                   # frozen keys untouched

# 8. published-figure rule (Nov 11): unpublished restatements are never keys, so in the example draw
# (restated copies unpublished, as in the data) no key differs from the first-reported figure;
# multi-version points are still flagged
assert s["periods"]["restatement_convention"] == "published"
assert not [r for r in keys() if "keyed_on_restated_version" in r["key_flags"]]
assert any("later_restated" in r["draw_flags"] for r in keys())
assert all(src.get("first_reported_value") is None for r in keys() for g in r["graded_values"] for src in g["sources"])
shutil.rmtree(tmp)
print("key checks: OK")
