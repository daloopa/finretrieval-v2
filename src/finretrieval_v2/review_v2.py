"""FinRetrieval v2 post-run review (plan, Nov 10): every question an MCP configuration got wrong
is traced to a cause and its key checked against the filing; fixes are logged.

Mirrors the prior study's review (the harness's cli/extract_single_failure.py and
merge_failure_analysis.py and its error-analysis write-up): one markdown dossier per
failed question with every MCP configuration's response, tool calls, score and the judge's
reason, a "Root Cause" line per failing configuration, and counts by category. Changed for v2:
  - root causes are codes from a fixed list (the prior taxonomy, plus a few v2 types), not free
    text sorted by keyword afterwards
  - a key check per value (matches / wrong / unclear, with the filing value and evidence), which
    becomes key_fixes.csv for `build_keys.py fix`
  - judge corrections (the paper's "manual override") are logged with evidence and applied to a
    copy of the score files; the originals are never changed

    python review_v2.py extract --scores scores/ --runs runs/ --keys main_draw/keys.jsonl \\
        --questions main_draw/drafted_questions.jsonl --out review/
    (fill in the Review blocks in review/*.md)
    python review_v2.py collect --review review/ --keys main_draw/keys.jsonl --reviewer R1
    python review_v2.py apply --scores scores/ --overrides review/score_overrides.csv --out scores_corrected/

Run records (runs/): per model and mode, <model id>__<mode>.responses.jsonl (harness response
rows) and <model id>__<mode>.stats.jsonl (rows with tool_calls), each row carrying
metadata.slot_id.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import settings
# The prior study's categories (error-analysis-multi.md), as codes, plus v2 additions (marked).
ROOT_CAUSES = {
    "agent/query_period": "Query construction: wrong period requested",
    "agent/query_series": "Query construction: wrong series requested",
    "agent/period_confusion": "Response interpretation: fiscal/calendar or period confusion",
    "agent/series_selection": "Chose the wrong series among several",
    "agent/sign_error": "Sign handling",
    "agent/field_selection": "Wrong field or value extracted from a correct result",
    "agent/search_strategy": "Ineffective search or exploration; gave up",
    "agent/computation": "v2: right inputs, wrong arithmetic or formula",
    "agent/incomplete": "v2: some of a multi-value answer missing",
    "agent/other": "Other agent error",
    "scorer": "Judge marked a right answer wrong (or the reverse)",
    "system/api_error": "Tool or API error (e.g. 403)",
    "system/timeout": "Timeout or turn limit",
    "system/data_unavailable": "Data not available to the agent",
    "data/key_wrong": "v2: the key doesn't match the filing",
    "data/restated_after_draw": "v2: a newer version (restatement) appeared after the draw (build_keys recheck)",
    "data/mislabel": "Daloopa series mislabelled or mistranslated",
    "question/wording": "v2: the question is ambiguous or doesn't match the key",
}
KEY_CHECK = ("matches", "wrong", "unclear")
MCP_MODE = "mcp_plus_web"
WEB_MODE = "web_only"
WEB_SUFFIX = " [web only]"   # Nov 17: web-only failures reviewed too (--arms both), so key fixes cut both ways
FIX_COLS = ["slot_id", "value_index", "old_key", "new_key", "cause", "evidence_url", "checked_by", "date"]
OVERRIDE_COLS = ["slot_id", "model", "mode", "value_index", "is_correct", "reason", "evidence", "checked_by", "date"]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()] if path.exists() else []


def _by_slot(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for r in rows:
        sid = r.get("slot_id") or (r.get("metadata") or {}).get("slot_id")
        if sid:
            out[sid] = r
    return out


def file_stem(model_id: str, mode: str) -> str:
    return f"{model_id.replace('/', '_')}__{mode}"


def load_all(scores: Path, runs: Path | None, s: dict, modes=(MCP_MODE,)) -> dict:
    """{configuration name: {"scores", "responses", "stats"}}. MCP mode by default; with WEB_MODE in
    modes, web-only configurations are added under the model name plus WEB_SUFFIX."""
    out = {}
    for mode in modes:
        for m in s["runs"]["models"]:
            stem = file_stem(m["id"], mode)
            out[m["name"] + ("" if mode == MCP_MODE else WEB_SUFFIX)] = {
                "scores": _by_slot(_jsonl(scores / f"{stem}.jsonl")),
                "responses": _by_slot(_jsonl(runs / f"{stem}.responses.jsonl")) if runs else {},
                "stats": _by_slot(_jsonl(runs / f"{stem}.stats.jsonl")) if runs else {},
            }
    return out


def _short(x, n=160) -> str:
    t = json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x
    return t if len(t) <= n else t[:n] + "…"


def dossier(key: dict, q: dict | None, runs: dict) -> str:
    """One question's dossier, in the prior study's layout, with the v2 review block."""
    failing = [m for m, r in runs.items() if key["slot_id"] in r["scores"] and not r["scores"][key["slot_id"]]["all_correct"]]
    L = [f"## {key['slot_id']}: {key['ticker']} ({key['task_type']}{'/' + key['subtype'] if key.get('subtype') else ''})", "",
         f"**Company**: {key['company']} | **Category**: {key['category']} | **Region**: {key['region']}", "",
         f"**Question**: {(q or {}).get('question', '(not drafted)')}", "",
         f"**Expected**: {(q or {}).get('answer', '')}", "", "**Values**:"]
    for g in key["graded_values"]:
        srcs = ", ".join(f"[{src.get('series_name', '')} {src.get('fiscal_period', '')}]({src.get('source_url', '')})"
                         for src in g["sources"])
        L.append(f"- Value {g['index']}: {g['label']} = **{g['display']}** ({g['kind']}) — {srcs}")
        if g.get("formula"):
            L.append(f"  - computed as {g['formula']}")
    if key["key_flags"] or key["draw_flags"]:
        L.append(f"\n**Flags**: {', '.join(key['draw_flags'] + key['key_flags'])}")
    arms = "both arms" if any(m.endswith(WEB_SUFFIX) for m in runs) else "MCP + web"
    L += ["", f"### Configuration results ({len(failing)}/{len(runs)} failed, {arms})", ""]
    for m, r in runs.items():
        sc = r["scores"].get(key["slot_id"])
        st = r["stats"].get(key["slot_id"]) or {}
        calls = st.get("tool_calls") or []
        L += ["---", "", f"#### {m}", ""]
        if sc is None:
            L.append("(no score row)")
            continue
        if sc["all_correct"]:
            L.append(f"✅ CORRECT ({len(calls)} tool calls)")
            continue
        resp = r["responses"].get(key["slot_id"]) or {}
        L += ["**Response**:", (resp.get("response") or f"(status {resp.get('status', '?')}: "
                                f"{resp.get('failure_type') or resp.get('error_message') or 'no response'})"), "",
              f"**Tool Calls** ({len(calls)}):"]
        for i, c in enumerate(calls, 1):
            err = " ⚠️ error" if c.get("is_error") else ""
            L.append(f"{i}. {c.get('name')}({_short(c.get('input', {}))}){err} → {_short(c.get('output'), 120)}")
        L += ["", f"**Score**: ❌ INCORRECT ({sc['n_correct']}/{sc['n_values']} values)"]
        for v in sc["values"]:
            mark = "✅" if v["is_correct"] else "❌"
            chk = f" [code check: {v['code_check']}{', DISAGREES with judge' if v.get('judge_code_disagree') else ''}]"
            L.append(f"- {mark} value {v['value_index']}: {v['prediction'].get('extracted_value')} "
                     f"{v['prediction'].get('extracted_unit') or ''} — {v['error'].get('error_reason') or ''}{chk}")
        L += ["", "**Root Cause**: `TODO` — evidence: ", ""]
    L += ["---", "", "### Review", "",
          "Root cause codes: " + ", ".join(f"`{c}`" for c in ROOT_CAUSES), "",
          "Key check per value (`matches` / `wrong` / `unclear`; for `wrong`, the filing's value and where it is):", ""]
    for g in key["graded_values"]:
        L.append(f"**Key Check {g['index']}**: `TODO` | filing value: | evidence: ")
    L += ["", "Judge overrides, if any (one line each; `correct` or `incorrect`, with the reason):",
          "**Override**: none", ""]
    return "\n".join(L)


def cmd_extract(a, s) -> int:
    keys = {k["slot_id"]: k for k in _jsonl(Path(a.keys))}
    qs = _by_slot(_jsonl(Path(a.questions))) if a.questions else {}
    modes = (MCP_MODE, WEB_MODE) if a.arms == "both" else (MCP_MODE,)
    runs = load_all(Path(a.scores), Path(a.runs) if a.runs else None, s, modes)
    failed = sorted({sid for r in runs.values() for sid, sc in r["scores"].items() if not sc["all_correct"]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for sid in failed:
        f = out / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', sid)}.md"
        if f.exists() and not a.overwrite:
            continue                                   # never overwrite a dossier someone may have filled in
        f.write_text(dossier(keys[sid], qs.get(sid), runs))
        written += 1
    n_fail = sum(1 for r in runs.values() for sc in r["scores"].values() if not sc["all_correct"])
    who = "configuration" if a.arms == "both" else "MCP configuration"
    print(f"{len(failed)} questions failed by at least one {who} ({n_fail} failures in all); "
          f"wrote {written} dossiers to {out}")
    return 0


ROOT_RE = re.compile(r"^#### (.+?)\n(.*?)(?=^#### |^---\n\n### Review|\Z)", re.S | re.M)


def parse_dossier(text: str) -> dict:
    sid = re.search(r"^## (\S+):", text, re.M).group(1)
    causes = {}
    for m in ROOT_RE.finditer(text):
        rc = re.search(r"\*\*Root Cause\*\*: `([^`]+)` — evidence: ?(.*)", m.group(2))
        if rc:
            causes[m.group(1).strip()] = (rc.group(1).strip(), rc.group(2).strip())
    checks = {int(i): (c.strip(), fv.strip(), ev.strip()) for i, c, fv, ev in
              re.findall(r"\*\*Key Check (\d+)\*\*: `([^`]+)` \| filing value: ?(.*?) \| evidence: ?(.*)", text)}
    overrides = []
    for line in re.findall(r"^\*\*Override\*\*: (.+)$", text, re.M):
        if line.strip().lower() == "none":
            continue
        m = re.match(r"(.+?) \| value (\d+) \| (correct|incorrect) \| (.+?)(?: \| evidence: (.*))?$", line.strip())
        overrides.append(m.groups() if m else ("PARSE_ERROR", line, "", "", ""))
    return {"slot_id": sid, "causes": causes, "checks": checks, "overrides": overrides}


def cmd_collect(a, s) -> int:
    keys = {k["slot_id"]: k for k in _jsonl(Path(a.keys))}
    rev = Path(a.review)
    today = dt.date.today().isoformat()
    rows, fixes, overrides, problems = [], [], [], []
    counts = defaultdict(Counter)
    for f in sorted(rev.glob("*.md")):
        if f.name.startswith("summary"):
            continue
        d = parse_dossier(f.read_text())
        key = keys[d["slot_id"]]
        for model, (code, ev) in d["causes"].items():
            if code not in ROOT_CAUSES:
                problems.append(f"{f.name}: {model}: root cause {code!r} is not a known code")
                continue
            if not ev:
                problems.append(f"{f.name}: {model}: root cause has no evidence")
            counts[model][code] += 1
            rows.append({"slot_id": d["slot_id"], "model": model, "root_cause": code, "evidence": ev})
        for g in key["graded_values"]:
            c = d["checks"].get(g["index"])
            if c is None or c[0] not in KEY_CHECK:
                problems.append(f"{f.name}: key check {g['index']} missing or not one of {KEY_CHECK}")
                continue
            if c[0] == "wrong":
                if not c[1] or not c[2]:
                    problems.append(f"{f.name}: key check {g['index']} is 'wrong' but lacks the filing value or evidence")
                    continue
                fixes.append({"slot_id": d["slot_id"], "value_index": g["index"], "old_key": g["key"], "new_key": c[1],
                              "cause": "post-run review: key doesn't match filing", "evidence_url": c[2],
                              "checked_by": a.reviewer, "date": today})
        for o in d["overrides"]:
            if o[0] == "PARSE_ERROR":
                problems.append(f"{f.name}: override line not understood: {o[1]!r} "
                                f"(format: <model> | value <n> | correct|incorrect | <reason> | evidence: <...>)")
                continue
            name = o[0].strip()
            web = name.endswith(WEB_SUFFIX.strip())
            overrides.append({"slot_id": d["slot_id"], "model": name[:-len(WEB_SUFFIX.strip())].strip() if web else name,
                              "mode": WEB_MODE if web else MCP_MODE, "value_index": o[1],
                              "is_correct": o[2] == "correct", "reason": o[3].strip(), "evidence": (o[4] or "").strip(),
                              "checked_by": a.reviewer, "date": today})
    if problems:
        print("review incomplete:\n  " + "\n  ".join(problems))
        return 1
    def write(name, cols, data):
        with open(rev / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    write("review.csv", ["slot_id", "model", "root_cause", "evidence"], rows)
    write("key_fixes.csv", FIX_COLS, fixes)
    write("score_overrides.csv", OVERRIDE_COLS, overrides)
    models = [m["name"] for m in s["runs"]["models"]]
    lines = ["# Post-run review: root causes of MCP failures", "",
             "| Root cause | " + " | ".join(models) + " | Total |", "| --- |" + " --- |" * (len(models) + 1)]
    for code, desc in ROOT_CAUSES.items():
        n = [counts[m][code] for m in models]
        if sum(n):
            lines.append(f"| {code} ({desc}) | " + " | ".join(map(str, n)) + f" | {sum(n)} |")
    tot = [sum(counts[m].values()) for m in models]
    lines += ["| **Total** | " + " | ".join(map(str, tot)) + f" | {sum(tot)} |", "",
              f"Keys found wrong: {len(fixes)} value(s) in {len({x['slot_id'] for x in fixes})} question(s) "
              f"→ key_fixes.csv (apply with `build_keys.py fix`, then re-judge those questions).",
              f"Judge overrides: {len(overrides)} → score_overrides.csv (apply with `review_v2.py apply`)."]
    (rev / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-2:]))
    return 0


def cmd_apply(a, s) -> int:
    """Apply logged judge overrides to a copy of the score files; recompute all_correct."""
    with open(a.overrides, newline="", encoding="utf-8-sig") as fh:
        ovs = list(csv.DictReader(fh))
    names = {m["name"]: m["id"] for m in s["runs"]["models"]}
    by_file = defaultdict(list)
    for o in ovs:
        if not o.get("reason") or not o.get("checked_by"):
            print(f"override for {o['slot_id']} lacks a reason or reviewer")
            return 1
        by_file[file_stem(names[o["model"]], o["mode"])].append(o)
    src, out = Path(a.scores), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    applied = 0
    for f in sorted(src.glob("*.jsonl")):
        rows = _jsonl(f)
        idx = {r["slot_id"]: r for r in rows}
        for o in by_file.get(f.stem, []):
            r = idx[o["slot_id"]]
            v = next(v for v in r["values"] if str(v["value_index"]) == str(o["value_index"]))
            v["is_correct"] = str(o["is_correct"]).lower() == "true"
            v.setdefault("overrides", []).append({k: o[k] for k in OVERRIDE_COLS})
            r["all_correct"] = all(x["is_correct"] for x in r["values"])
            r["n_correct"] = sum(x["is_correct"] for x in r["values"])
            r["overridden"] = True
            applied += 1
        (out / f.name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    if applied != len(ovs):
        print(f"only {applied} of {len(ovs)} overrides matched a score row")
        return 1
    print(f"{applied} overrides applied; corrected scores in {out} (originals untouched)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FinRetrieval v2 post-run review")
    ap.add_argument("command", choices=["extract", "collect", "apply"])
    ap.add_argument("--settings", default=str(settings.DEFAULT_PATH))
    ap.add_argument("--scores")
    ap.add_argument("--runs")
    ap.add_argument("--keys")
    ap.add_argument("--questions")
    ap.add_argument("--review")
    ap.add_argument("--overrides")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--out")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--arms", choices=["mcp", "both"], default="mcp",
                    help="extract: MCP failures only (as in the pilot) or both arms (the full run, Nov 17)")
    a = ap.parse_args(argv)
    s = settings.load(a.settings)
    if a.command == "collect" and not a.reviewer:
        ap.error("collect needs --reviewer (initials recorded with every fix)")
    return {"extract": cmd_extract, "collect": cmd_collect, "apply": cmd_apply}[a.command](a, s)


if __name__ == "__main__":
    sys.exit(main())
