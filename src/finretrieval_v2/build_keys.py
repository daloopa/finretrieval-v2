"""Answer keys for FinRetrieval v2 (decided Nov 10; see "Ground truth" in the plan).

The key is the drawn value: Daloopa's published figure for the data point at the draw (Nov 11),
almost always as first reported; where it isn't the earliest real figure, that one is kept beside it. Computation keys are computed here, in code,
from the drawn inputs. Keys are frozen and hashed before the runs; after the runs, fixes go into a
logged corrections file and never touch the frozen keys.

    python build_keys.py build   --draw pilot_draw [--actuals guidance_actuals.csv]
    python build_keys.py sample  --draw pilot_draw                 # values to check against filings
    python build_keys.py freeze  --draw pilot_draw                 # refuses while any key is pending
    python build_keys.py verify  --draw pilot_draw                 # frozen hash still matches
    python build_keys.py fix     --draw main_draw --fixes key_fixes.csv   # after the runs
    python build_keys.py actuals-template --draw main_draw   # Nov 14: the analyst's beat-or-miss sheet

Outputs in the draw folder: keys.jsonl (one question per line), keys_manifest.json, and after
freeze keys.frozen.json; after fix, keys_corrected.jsonl and key_fixes_applied.csv.

Each graded value carries its key, a display string, the tolerance the judge applies and the
source cells, so the judge needs nothing but the key file. Computation inputs are listed but
not graded.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

from . import settings
UNIT_SCALE = {"": 1, "unit": 1, "units": 1, "actual": 1, "thousand": 1e3, "thousands": 1e3,
              "lakh": 1e5, "lakhs": 1e5, "million": 1e6, "millions": 1e6, "crore": 1e7, "crores": 1e7,
              "billion": 1e9, "billions": 1e9, "trillion": 1e12, "trillions": 1e12}
# Nov 14: actual, lakh, crore (read as x1 before), trillion added; a period suffix on a known unit
# ("Thousand(2024Q4)-", 37 such strings in check_units_dates) is read as the unit and flagged.
UNIT_PERIOD_SUFFIX = re.compile(r"\s*\(\s*\d{4}\s*(q[1-4]|h[12]|fy)\s*\)\s*-?\s*$", re.I)
UNIT_OTHER_KNOWN = re.compile(r"^(percent(age)?|%|dollars?|ratio|x|times|bps|basis points?)$", re.I)


def unit_base(unit) -> str:
    """The unit without a trailing period marker: "Thousand(2024Q4)-" -> "Thousand"."""
    return UNIT_PERIOD_SUFFIX.sub("", (unit or "").strip())


def unit_known(unit) -> bool:
    """A unit the key builder can scale or that needs no scale; anything else is flagged (Nov 14)."""
    u = unit_base(unit).lower()
    return u in UNIT_SCALE or bool(UNIT_OTHER_KNOWN.match(u))

# Named ratios: roles in the sampler's order, formula, result kind, and the wording a question uses.
# Defined here, apart from the sampler, so the key is computed independently of the draw code;
# test_keys.py checks the two agree.
NAMED = {
    "interest_coverage": (["operating_income", "interest_expense"], lambda v: v[0] / abs(v[1]), "ratio",
                          "operating income ÷ interest expense"),
    "effective_tax_rate": (["income_tax_expense", "pretax_income"], lambda v: v[0] / v[1], "percent",
                           "income tax expense ÷ income before income taxes"),
    "return_on_equity": (["net_income", "total_equity"], lambda v: v[0] / v[1], "percent",
                         "net income ÷ period-end total equity"),
    "long_term_debt_to_equity": (["long_term_debt", "total_equity"], lambda v: v[0] / v[1], "ratio",
                                 "long-term debt ÷ total equity"),
    "quick_ratio": (["total_current_assets", "inventories", "total_current_liabilities"],
                    lambda v: (v[0] - v[1]) / v[2], "ratio",
                    "(total current assets − inventories) ÷ total current liabilities"),
    "equity_ratio": (["total_equity", "total_assets"], lambda v: v[0] / v[1], "percent",
                     "total equity ÷ total assets"),
    "cash_conversion": (["operating_cash_flow", "net_income_cf"], lambda v: v[0] / v[1], "ratio",
                        "net cash from operating activities ÷ net income"),
    "capex_to_da": (["capex", "depreciation_amortization"], lambda v: abs(v[0]) / v[1], "ratio",
                    "capital expenditures (positive) ÷ depreciation and amortization"),
    "dividends_to_ocf": (["dividends_paid", "operating_cash_flow"], lambda v: abs(v[0]) / v[1], "percent",
                         "dividends paid (positive) ÷ net cash from operating activities"),
    "segment_operating_margin": (["segment_operating_income", "segment_revenue"], lambda v: v[0] / v[1], "percent",
                                 "segment operating income ÷ the same segment's revenue"),
    "revenue_per_unit": (["revenue", "count_kpi"], lambda v: v[0] / v[1], "currency_per_unit",
                         "revenue ÷ the period-end count"),
}
for _n in ("revenue_cagr_3y", "operating_income_cagr_3y", "net_income_cagr_3y", "diluted_eps_cagr_3y"):
    NAMED[_n] = (["start_value", "end_value"], lambda v: (v[1] / v[0]) ** (1 / 3) - 1, "percent",
                 "three-year compound annual growth: (FY end ÷ FY three years earlier)^(1/3) − 1")


class KeyError_(ValueError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_percent(unit: str) -> bool:
    return (unit or "").strip().lower().startswith("percent") or (unit or "").strip() == "%"


def scale(unit: str) -> float:
    return UNIT_SCALE.get(unit_base(unit).lower(), 1)


def base_value(v: dict, input_values: str) -> float:
    """A drawn value in base units (percent figures stay in percent form, e.g. 95.8)."""
    x = float(v["value"])
    if is_percent(v["unit"]) or input_values == "normalized":
        return x
    return x * scale(v["unit"])


def display(x: float, kind: str, unit: str, s: dict) -> str:
    k = s["keys"]
    if kind in ("percent", "percent_change"):
        return f"{x:.{k['decimals_percent']}f}%"
    if kind == "change_points":
        return f"{x:+.{k['decimals_percent']}f} percentage points"
    if kind == "ratio":
        return f"{x:.{k['decimals_ratio']}f}x"
    if kind == "currency_per_unit":
        return f"{x:,.2f} per unit (base currency units)"
    if is_percent(unit):
        return f"{x:g}%"
    sc, unit = scale(unit), unit_base(unit)
    return f"{x / sc:,.6g} {unit}".strip() if sc != 1 else f"{x:,.6g} {unit}".strip()


def tolerance(kind: str, s: dict) -> dict:
    j = s["judge"]
    if kind in ("percent", "percent_change", "change_points"):
        return {"type": "absolute", "amount": j["percent_abs_tolerance"], "in": "percentage points"}
    if kind == "ratio":
        return {"type": "absolute", "amount": j["ratio_abs_tolerance"]}
    if kind == "currency_per_unit":
        return {"type": "relative", "amount": j["currency_rel_tolerance"]}
    if kind == "verdict":
        return {"type": "exact"}
    return {"type": "relative", "amount": j["value_rel_tolerance"], "or": "the filing's precision"}


def source(v: dict) -> dict:
    out = {k: v.get(k) for k in ("role", "series_id", "series_name", "fiscal_period", "calendar_end",
                                 "fundamental_id", "value", "unit", "source_url", "first_reported_value",
                                 "versions")}
    if v.get("company_id"):                        # cross-company (Nov 13): the value's own company
        out.update({k: v.get(k) for k in ("company_id", "ticker", "company", "country", "period_end")})
    return out


def reported_key(i: int, v: dict, s: dict) -> dict:
    x = base_value(v, s["keys"]["input_values"])
    label = f"{v['company']} ({v['ticker']}): {v['series_name']}" if v.get("company_id") else v["series_name"]
    return {"index": i, "kind": "reported", "label": label, "fiscal_period": v["fiscal_period"],
            "calendar_end": v["calendar_end"], "key": x, "unit": v["unit"],
            "display": display(x, "reported", v["unit"], s), "tolerance": tolerance("reported", s),
            "sources": [source(v)]}


def computed_key(kind: str, x: float, label: str, formula: str, vals: list[dict], s: dict, period: str) -> dict:
    return {"index": 1, "kind": kind, "label": label, "fiscal_period": period, "key": x,
            "unit": "percent" if kind in ("percent", "percent_change", "change_points") else kind,
            "display": display(x, kind, "", s), "tolerance": tolerance(kind, s), "formula": formula,
            "sources": [source(v) for v in vals]}


def computation_keys(q: dict, vals: list[dict], s: dict, actuals: dict) -> tuple[list[dict], list[str], str | None]:
    """Graded values, key flags, and a pending reason (None when the key is complete)."""
    iv = s["keys"]["input_values"]
    by_role = {v["role"]: v for v in vals}
    flags: list[str] = []
    sub = q["subtype"]
    if sub == "change_over_time":
        a, b = by_role["input_earlier"], by_role["input_later"]
        x0, x1 = base_value(a, iv), base_value(b, iv)
        label = f"year-on-year change in {b['series_name']}, {a['fiscal_period']} to {b['fiscal_period']}"
        if is_percent(b["unit"]):
            flags.append("percent_series_change_in_points")
            return [computed_key("change_points", x1 - x0, label, "later − earlier, in percentage points",
                                 [a, b], s, b["fiscal_period"])], flags, None
        # Nov 11: same sign → plain change, later ÷ earlier − 1. For two negatives this is the change
        # in size (a loss of 100 → 50 is −50%; capex of −100 → −150 is +50%); the question says so.
        # Sign changes are never drawn (the sampler treats them as invalid pairs); one here is an error.
        if (x0 < 0) != (x1 < 0) or x1 == 0:
            flags.append("sign_change")
            return [], flags, "sign_change_should_have_been_redrawn"
        if x0 < 0:
            flags.append("both_negative_size_change")
            label = f"year-on-year change in the size of {b['series_name']}, {a['fiscal_period']} to {b['fiscal_period']}"
        return [computed_key("percent_change", (x1 / x0 - 1) * 100, label,
                             "(later ÷ earlier − 1) × 100; for two negatives, the change in size",
                             [a, b], s, b["fiscal_period"])], flags, None
    if sub == "ratio":
        named = next((f.split(":", 1)[1] for f in q["flags"] if f.startswith("named_ratio:")), None)
        if named is None:
            n, d = by_role["numerator"], by_role["denominator"]
            if is_percent(n["unit"]) or is_percent(d["unit"]):
                flags.append("percent_input_in_ratio")
            x = base_value(n, iv) / base_value(d, iv) * 100
            label = f"{n['series_name']} as a share of {d['series_name']}, {n['fiscal_period']}"
            return [computed_key("percent", x, label, "numerator ÷ denominator × 100", [n, d], s,
                                 n["fiscal_period"])], flags, None
        roles, f, kind, text = NAMED[named]
        ins = [by_role[r] for r in roles]
        x = f([base_value(v, iv) for v in ins])
        if kind == "percent":
            x *= 100
        if named == "revenue_per_unit" and iv == "as_labelled" and scale(ins[1]["unit"]) == 1 and scale(ins[0]["unit"]) == 1:
            flags.append("check_revenue_scale")
        label = f"{named.replace('_', ' ')}, {ins[-1]['fiscal_period']}"
        return [computed_key(kind, x, label, text, ins, s, ins[-1]["fiscal_period"])], flags + [f"named:{named}"], None
    if sub == "beat_or_miss":
        lo, hi = by_role["guidance_low"], by_role["guidance_high"]
        act = actuals.get(q["slot_id"])
        if act is None:
            return [], flags, "guidance_actual_missing"
        if (act.get("company_id") or "").strip() and str(act["company_id"]).strip() != str(q["company_id"]):
            return [], flags, "guidance_actual_for_another_company"   # Nov 14: the slot was replaced (--replace)
        if str(act.get("range_is_initial", "")).strip().lower() not in ("yes", "y", "true", "1"):
            return [], flags, "initial_range_not_confirmed"
        # Nov 14: which side of the midpoint is a beat, set per question by the analyst: "higher"
        # (revenue, deliveries) or "lower" (costs, D&A, tax rate: coming in below guidance is a beat)
        direction = str(act.get("beat_direction", "")).strip().lower()
        if direction not in ("higher", "lower"):
            return [], flags, "beat_direction_not_set"
        av = {"role": "actual", "series_id": act.get("actual_series_id"), "series_name": act.get("actual_label", ""),
              "fiscal_period": act.get("actual_fiscal_period", ""), "calendar_end": "",
              "fundamental_id": act.get("actual_fundamental_id"), "value": float(act["actual_value"]),
              "unit": act.get("actual_unit", lo["unit"]), "source_url": act.get("actual_source_url", "")}
        xl, xh, xa = base_value(lo, iv), base_value(hi, iv), base_value(av, iv)
        if xl > xh:
            flags.append("range_low_above_high")
        mid = (xl + xh) / 2
        # equal at the reported precision → in line; 1e-9 relative absorbs floating-point noise only
        if math.isclose(xa, mid, rel_tol=1e-9, abs_tol=1e-12):
            verdict = "in line"
        elif direction == "higher":
            verdict = "beat" if xa > mid else "miss"
        else:
            verdict = "beat" if xa < mid else "miss"
        side = "above" if direction == "higher" else "below"
        out = []
        if "actual" in s["keys"]["beat_or_miss_graded"]:
            out.append({**reported_key(1, av, s), "label": f"reported actual: {av['series_name']}"})
        out.append({"index": len(out) + 1, "kind": "verdict",
                    "label": f"beat or miss vs the midpoint of the initial range ({direction} is better: "
                             f"{side} the midpoint is a beat)",
                    "fiscal_period": av["fiscal_period"], "key": verdict, "unit": "", "display": verdict,
                    "tolerance": tolerance("verdict", s), "beat_direction": direction,
                    "formula": (f"actual {'>' if direction == 'higher' else '<'} midpoint → beat; "
                                f"{'<' if direction == 'higher' else '>'} midpoint → miss; equal → in line"),
                    "midpoint": mid, "sources": [source(lo), source(hi), source(av)]})
        return out, flags, None
    raise KeyError_(f"{q['slot_id']}: unknown computation subtype {sub!r}")


CORRECTION_COLS = ("slot_id", "ticker", "fiscal_period", "field", "old", "new", "evidence")


def load_corrections(draw: Path) -> list[dict]:
    """Nov 15: key_corrections.csv in the draw folder, for errors in Daloopa's data found before
    the freeze (the pilot key check found PENN's operating cash flow labelled Million, in
    thousands in the 10-K). Columns slot_id, ticker, fiscal_period, field (unit, value or
    period_end), old, new, evidence (a link to the filing); optional recorded_by, note. After the
    freeze, fixes go through `fix` instead. period_end (Nov 15, pilot review: Andes Technology's
    2021 quarters dated April 5-7, 2021 in the fiscal calendar) changes only the end date shown
    to the question writer, never a key value; new must be YYYY-MM-DD."""
    p = draw / "key_corrections.csv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8-sig") as f:
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    bad = [i + 2 for i, r in enumerate(rows) if any(not r.get(c) for c in CORRECTION_COLS)
           or r["field"] not in ("unit", "value", "period_end") or not r["evidence"].startswith("http")
           or (r["field"] == "period_end" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["new"]))]
    if bad:
        raise SystemExit(f"{p}: lines {bad} need slot_id, ticker, fiscal_period, field (unit, value or period_end; "
                         f"a period_end as YYYY-MM-DD), "
                         f"old, new and an evidence link")
    return rows


def load_questions(draw: Path) -> list[dict]:
    out = []
    with open(draw / "questions.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r["values"] = json.loads(r.pop("values_json"))
            r["flags"] = [x for x in (r.get("flags") or "").split(";") if x]
            out.append(r)
    fixes = load_corrections(draw)
    by_slot = {q["slot_id"]: q for q in out}
    for c in fixes:
        q = by_slot.get(c["slot_id"])
        hits = [v for v in (q["values"] if q else [])
                if (v.get("ticker") or q["ticker"]) == c["ticker"] and v["fiscal_period"] == c["fiscal_period"]
                and str(v.get(c["field"]) or "").strip() in (c["old"], str(_num(c["old"])))]
        if len(hits) != 1:
            raise SystemExit(f"key_corrections.csv: {c['slot_id']} {c['ticker']} {c['fiscal_period']} "
                             f"{c['field']}={c['old']!r} matches {len(hits)} values, not one")
        hits[0][c["field"]] = c["new"] if c["field"] in ("unit", "period_end") else _num(c["new"])
        hits[0]["corrected"] = {"field": c["field"], "old": c["old"], "evidence": c["evidence"]}
        q["flags"].append(f"key_corrected:{c['field']}")
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def load_actuals(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:   # Nov 15: Excel's "CSV UTF-8" adds a BOM
        return {r["slot_id"]: r for r in csv.DictReader(f)}


def build(draw: Path, s: dict, actuals: dict) -> tuple[list[dict], dict]:
    recs, pending, flagged = [], [], 0
    for q in load_questions(draw):
        vals = q["values"]
        if q["task_type"] == "computation":
            graded, kflags, why = computation_keys(q, vals, s, actuals)
            inputs = [source(v) for v in vals]
        else:
            graded, kflags, why, inputs = [reported_key(i + 1, v, s) for i, v in enumerate(vals)], [], None, []
        for g in graded:
            if isinstance(g["key"], float) and not math.isfinite(g["key"]):
                why = "key_not_finite"
        if "later_restated" in q["flags"]:
            kflags.append(f"restatement_convention_{s['periods']['restatement_convention']}")
        if any(unit_base(v.get("unit")) != (v.get("unit") or "").strip() for v in vals):
            kflags.append("unit_period_suffix")              # read as the unit before the suffix
        odd = sorted({str(v.get("unit")) for v in vals if not unit_known(v.get("unit"))})
        if odd:
            kflags.append("unit_unrecognized:" + "|".join(odd))   # scale taken as 1; check by hand
        if any(v.get("first_reported_value") is not None for v in vals):
            kflags.append("keyed_on_restated_version")      # the published key differs from the earliest figure
        if why:
            pending.append({"slot_id": q["slot_id"], "reason": why})
        flagged += bool(kflags)
        recs.append({"slot_id": q["slot_id"], "task_type": q["task_type"], "subtype": q.get("subtype", ""),
                     "category": q["category"], "region": q["region"], "company_id": q["company_id"],
                     "ticker": q["ticker"], "company": q["company"], "draw_flags": q["flags"],
                     "key_flags": kflags, "pending": why, "graded_values": graded, "inputs": inputs})
    manifest = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "questions": len(recs), "graded_values": sum(len(r["graded_values"]) for r in recs),
        "pending": pending, "questions_with_key_flags": flagged,
        "settings_hash": s["_derived"]["hash"], "draw_settings_hash": s["_derived"]["draw_hash"],
        "code_sha256": sha256_file(Path(__file__)),
        "draw_manifest": json.loads((draw / "manifest.json").read_text()) if (draw / "manifest.json").exists() else None,
        "key_corrections_sha256": sha256_file(draw / "key_corrections.csv") if (draw / "key_corrections.csv").exists() else None,
    }
    return recs, manifest


def write_keys(draw: Path, recs: list[dict], manifest: dict) -> None:
    path = draw / "keys.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in recs))
    manifest["keys_sha256"] = sha256_file(path)
    (draw / "keys_manifest.json").write_text(json.dumps(manifest, indent=1))


def cmd_build(a, s) -> int:
    draw = Path(a.draw)
    if (draw / "keys.frozen.json").exists():
        print("keys are frozen; build refuses to overwrite them. Post-run changes go through `fix`.")
        return 1
    recs, man = build(draw, s, load_actuals(a.actuals))
    write_keys(draw, recs, man)
    print(f"{man['questions']} questions, {man['graded_values']} graded values, "
          f"{len(man['pending'])} pending, {man['questions_with_key_flags']} with key flags")
    for p in man["pending"]:
        print(f"  pending {p['slot_id']}: {p['reason']}")
    rec_p = Path(a.pilot_record) if getattr(a, "pilot_record", None) else draw / PILOT_RECORD
    if rec_p.exists():                       # Nov 15
        changed = pilot_changes(draw / "keys.jsonl", rec_p)
        print(f"WARNING: {len(changed)} pilot keys now differ from the pilot freeze: {changed[:10]}" if changed
              else "pilot keys unchanged since the pilot freeze")
    return 0


def cmd_sample(a, s) -> int:
    """A random sample of graded reported values to check against the filings (pilot gate)."""
    draw = Path(a.draw)
    recs = [json.loads(x) for x in (draw / "keys.jsonl").read_text().splitlines()]
    rows = [(r, g, src) for r in recs for g in r["graded_values"] for src in g["sources"]]
    n = max(1, round(len(rows) * (a.share or s["keys"]["pilot_key_check_sample"])))
    rng = random.Random(a.seed)
    pick = sorted(rng.sample(range(len(rows)), min(n, len(rows))))
    with open(draw / "key_check_sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slot_id", "ticker", "series_name", "fiscal_period", "value", "unit", "source_url",
                    "filing_value", "matches", "note"])
        for i in pick:
            r, g, src = rows[i]
            w.writerow([r["slot_id"], src.get("ticker") or r["ticker"], src["series_name"], src["fiscal_period"], src["value"],
                        src["unit"], src["source_url"], "", "", ""])
    print(f"wrote key_check_sample.csv: {len(pick)} of {len(rows)} source values (seed {a.seed}). "
          f"Gate: wrong keys < {s['gates']['max_wrong_key_share']:.0%} of values.")
    return 0


def cmd_freeze(a, s) -> int:
    draw = Path(a.draw)
    man = json.loads((draw / "keys_manifest.json").read_text())
    if (draw / "keys.frozen.json").exists():
        print("already frozen")
        return 1
    if man["pending"]:
        print(f"{len(man['pending'])} keys pending; finish them before freezing")
        return 1
    if sha256_file(draw / "keys.jsonl") != man["keys_sha256"]:
        print("keys.jsonl changed since it was built; rebuild")
        return 1
    if man["code_sha256"] != sha256_file(Path(__file__)) or man["settings_hash"] != s["_derived"]["hash"]:
        print("code or settings changed since the keys were built; rebuild")
        return 1
    rec_p = Path(a.pilot_record) if getattr(a, "pilot_record", None) else draw / PILOT_RECORD
    pilot_sha = None
    if rec_p.exists():                       # Nov 15: the pilot ran on keys frozen earlier
        changed = pilot_changes(draw / "keys.jsonl", rec_p)
        if changed:
            print(f"{len(changed)} pilot keys differ from the pilot freeze ({rec_p}): {changed[:10]}; the pilot "
                  "results were scored on the frozen ones. Record a dated reason and decide before freezing.")
            return 1
        pilot_sha = json.loads(rec_p.read_text())["pilot_keys_sha256"]
        print(f"pilot keys unchanged since the pilot freeze ({rec_p})")
    elif getattr(a, "pilot_record", None):
        print(f"{rec_p} not found")
        return 1
    frozen = {"keys_sha256": man["keys_sha256"], "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "pilot_keys_sha256": pilot_sha,
              "settings_hash": man["settings_hash"], "code_sha256": man["code_sha256"],
              "draw_hash": (man.get("draw_manifest") or {}).get("draw_hash")}
    (draw / "keys.frozen.json").write_text(json.dumps(frozen, indent=1))
    print(json.dumps(frozen, indent=1))
    print("record keys_sha256 in the pre-registration before any run")
    return 0


PILOT_RECORD = "pilot_keys.frozen.json"


def _key_lines(path: Path) -> dict[str, str]:
    return {json.loads(x)["slot_id"]: x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}


def cmd_freeze_pilot(a, s) -> int:
    """Nov 15: freeze the 150 pilot keys only, while non-pilot guidance keys are still pending.
    Checks the main draw's keys as `freeze` does (built from this code and settings, unchanged since),
    that no pilot key is pending, and that each pilot folder's keys.jsonl holds exactly the main
    draw's lines for its questions; then writes keys.frozen.json in each pilot folder (so `verify` and
    harness_v2.py export work there) and pilot_keys.frozen.json in the main draw, with one hash per
    pilot question. The main `freeze` later refuses if any pilot key has changed since."""
    draw = Path(a.draw)
    rec_p = draw / PILOT_RECORD
    if rec_p.exists():
        print(f"pilot keys already frozen ({rec_p})")
        return 1
    man = json.loads((draw / "keys_manifest.json").read_text())
    if sha256_file(draw / "keys.jsonl") != man["keys_sha256"]:
        print("keys.jsonl changed since it was built; rebuild")
        return 1
    if man["code_sha256"] != sha256_file(Path(__file__)) or man["settings_hash"] != s["_derived"]["hash"]:
        print("code or settings changed since the keys were built; rebuild")
        return 1
    samples = json.loads((draw / "pilot_samples.json").read_text(encoding="utf-8"))["samples"]
    groups = {f"pilot_sample_{k}": set(v) for k, v in samples.items()}
    groups["pilot_all"] = set().union(*groups.values())
    pilot = groups["pilot_all"]
    pend = [p["slot_id"] for p in man["pending"] if p["slot_id"] in pilot]
    if pend:
        print(f"{len(pend)} pilot keys pending: {pend}")
        return 1
    lines = _key_lines(draw / "keys.jsonl")
    order = list(lines)
    problems = []
    for name, ids in groups.items():
        f = draw / name / "keys.jsonl"
        got = _key_lines(f) if f.exists() else {}
        if set(got) != ids:
            problems.append(f"{name}: keys.jsonl has {len(got)} questions, the pilot sample {len(ids)}")
        problems += [f"{name}: {sid} differs from the main draw's key" for sid in ids if got.get(sid) != lines.get(sid)]
        if (draw / name / "keys.frozen.json").exists():
            problems.append(f"{name}: keys.frozen.json already exists")
    if problems:
        print("pilot freeze refused (make the pilot-sample folders after the last key build):\n  " + "\n  ".join(problems[:20]))
        return 1
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    base = {"frozen_at": now, "scope": "pilot", "settings_hash": man["settings_hash"], "code_sha256": man["code_sha256"],
            "draw_hash": (man.get("draw_manifest") or {}).get("draw_hash"), "main_keys_sha256": man["keys_sha256"],
            "main_keys_built_at": man["built_at"], "key_corrections_sha256": man.get("key_corrections_sha256")}
    for name in groups:
        frozen = {**base, "group": name, "questions": len(groups[name]),
                  "keys_sha256": sha256_file(draw / name / "keys.jsonl")}
        (draw / name / "keys.frozen.json").write_text(json.dumps(frozen, indent=1))
        print(f"{name}: {frozen['questions']} keys frozen, keys_sha256 {frozen['keys_sha256']}")
    per = {sid: hashlib.sha256(lines[sid].encode("utf-8")).hexdigest() for sid in order if sid in pilot}
    record = {**base, "questions": len(per),
              "pilot_keys_sha256": hashlib.sha256("".join(lines[sid] + "\n" for sid in per).encode("utf-8")).hexdigest(),
              "per_question_sha256": per}
    rec_p.write_text(json.dumps(record, indent=1))
    print(f"wrote {rec_p}: pilot_keys_sha256 {record['pilot_keys_sha256']}")
    print("record pilot_keys_sha256 and the four keys_sha256 in the plan before any pilot run")
    return 0


def pilot_changes(keys_path: Path, record_path: Path) -> list[str]:
    """Pilot questions whose key line differs from the pilot freeze record (missing ones included)."""
    rec = json.loads(record_path.read_text())
    lines = _key_lines(keys_path)
    return [sid for sid, h in rec["per_question_sha256"].items()
            if sid not in lines or hashlib.sha256(lines[sid].encode("utf-8")).hexdigest() != h]


def cmd_verify(a, s) -> int:
    draw = Path(a.draw)
    frozen = json.loads((draw / "keys.frozen.json").read_text())
    ok = sha256_file(draw / "keys.jsonl") == frozen["keys_sha256"]
    print("frozen keys intact" if ok else "keys.jsonl does NOT match the frozen hash")
    return 0 if ok else 1


FIX_COLS = ["slot_id", "value_index", "old_key", "new_key", "cause", "evidence_url", "checked_by", "date"]


def cmd_fix(a, s) -> int:
    """Apply logged post-run corrections to a copy of the frozen keys. Every fix needs the old key
    (must match), a cause, filing evidence and who checked it."""
    draw = Path(a.draw)
    if cmd_verify(a, s):
        return 1
    recs = {json.loads(x)["slot_id"]: json.loads(x) for x in (draw / "keys.jsonl").read_text().splitlines()}
    applied, problems = [], []
    with open(a.fixes, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows, 2):
        missing = [c for c in FIX_COLS if not (r.get(c) or "").strip()]
        if missing:
            problems.append(f"line {i}: missing {missing}")
            continue
        rec = recs.get(r["slot_id"])
        g = next((g for g in (rec or {}).get("graded_values", []) if str(g["index"]) == r["value_index"]), None)
        if g is None:
            problems.append(f"line {i}: no value {r['value_index']} in {r['slot_id']}")
            continue
        old = g["key"]
        same = (str(old) == r["old_key"]) if isinstance(old, str) else math.isclose(float(r["old_key"]), old, rel_tol=1e-12, abs_tol=0)
        if not same:
            problems.append(f"line {i}: old_key {r['old_key']} doesn't match the frozen key {old}")
            continue
        g["key"] = r["new_key"] if isinstance(old, str) else float(r["new_key"])
        g["display"] = r["new_key"] if isinstance(old, str) else display(g["key"], g["kind"], g["unit"], s)
        g.setdefault("fixes", []).append({k: r[k] for k in FIX_COLS})
        applied.append(r)
    if problems:
        print("no fixes applied:\n  " + "\n  ".join(problems))
        return 1
    (draw / "keys_corrected.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in recs.values()))
    with open(draw / "key_fixes_applied.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIX_COLS)
        w.writeheader()
        w.writerows(applied)
    print(f"{len(applied)} fixes applied to keys_corrected.jsonl; frozen keys.jsonl untouched")
    return 0


# Nov 14: one sheet for the analyst per draw. Each beat-or-miss question gets either the actual
# (and range_is_initial = yes) or a cannot_key_reason with evidence; a question that can't be keyed
# was replaced in the draw by the next company in the region's seeded order (option B).
ACTUALS_COLS = ["slot_id", "company_id", "ticker", "company", "guidance_low_label", "guidance_high_label",
                "announced_fiscal_period", "guidance_low", "guidance_high", "guidance_unit",
                "low_source_url", "high_source_url",
                "actual_value", "actual_unit", "actual_label", "actual_fiscal_period", "actual_series_id",
                "actual_fundamental_id", "actual_source_url", "range_is_initial", "beat_direction",
                "cannot_key_reason", "evidence", "recorded_by", "note"]


def cmd_actuals_template(a, s) -> int:
    draw = Path(a.draw)
    out = Path(a.out or draw / "guidance_actuals_template.csv")
    if out.exists():
        print(f"{out} exists; not overwritten (it may hold the analyst's work)")
        return 1
    rows = []
    for q in load_questions(draw):
        if q["task_type"] != "computation" or q.get("subtype") != "beat_or_miss":
            continue
        by = {v["role"]: v for v in q["values"]}
        lo, hi = by["guidance_low"], by["guidance_high"]
        rows.append({"slot_id": q["slot_id"], "company_id": q["company_id"], "ticker": q["ticker"],
                     "company": q["company"], "guidance_low_label": lo["series_name"],
                     "guidance_high_label": hi["series_name"], "announced_fiscal_period": lo["fiscal_period"],
                     "guidance_low": lo["value"], "guidance_high": hi["value"], "guidance_unit": lo["unit"],
                     "low_source_url": lo["source_url"], "high_source_url": hi["source_url"]})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ACTUALS_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} beat-or-miss questions -> {out}. Fill in the actual, range_is_initial and "
          f"beat_direction (higher or lower: which side of the midpoint is a beat), or a "
          f"cannot_key_reason ({', '.join(s['computation']['guidance_replacement_reasons'])}) with evidence.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FinRetrieval v2 answer keys")
    ap.add_argument("command", choices=["build", "sample", "freeze", "freeze-pilot", "verify", "fix",
                                           "actuals-template"])
    ap.add_argument("--draw", required=True, help="draw output folder")
    ap.add_argument("--settings", default=str(settings.DEFAULT_PATH))
    ap.add_argument("--actuals", help="guidance_actuals.csv for beat-or-miss keys")
    ap.add_argument("--fixes", help="key_fixes.csv (fix)")
    ap.add_argument("--share", type=float, help="sample share (default [keys] pilot_key_check_sample)")
    ap.add_argument("--seed", type=int, default=1, help="sample seed")
    ap.add_argument("--out", help="output file (actuals-template)")
    ap.add_argument("--pilot-record", help="pilot_keys.frozen.json of the pilot freeze, when the bank has moved to "
                                           "a new draw folder (build, freeze); default: the draw folder's own")
    a = ap.parse_args(argv)
    s = settings.load(a.settings)
    return {"build": cmd_build, "sample": cmd_sample, "freeze": cmd_freeze, "freeze-pilot": cmd_freeze_pilot,
            "verify": cmd_verify, "fix": cmd_fix, "actuals-template": cmd_actuals_template}[a.command](a, s)


if __name__ == "__main__":
    sys.exit(main())
