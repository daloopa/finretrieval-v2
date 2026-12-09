"""Rebuild report_stats.py's inputs from the published Hugging Face dataset.

report_stats.py reads the study's own layout: a scores folder with one <model id>__<mode>.jsonl per
configuration, and a runs folder with <model id>__<mode>.responses.jsonl and .stats.jsonl. The
dataset stores the same records as tables (questions, responses, scores, tool_traces), with model
display names. This writes that layout from the tables, field for field, so the published
statistics can be recomputed:

    finretrieval-v2 from-dataset --data data/finretrieval-v2 --out data/v2-from-dataset
    finretrieval-v2 stats --scores data/v2-from-dataset/scores-corrected \\
        --scores-as-scored data/v2-from-dataset/scores-as-scored \\
        --runs data/v2-from-dataset/runs --out report_stats.json

Only the fields report_stats.py reads are written. Rows are written in the order of the study's
score files when the dataset records it (column score_file_row): one statistic, the bootstrap
interval for the US / non-US difference of gaps, draws questions in that order, so it reproduces
exactly only with it. Without the column, rows follow question_index.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from . import settings


def _bool(x) -> bool:
    """Tool-trace flags are stored as text ('True' / 'False')."""
    return x if isinstance(x, bool) else str(x).strip().lower() == "true"


def _input(x):
    """Tool inputs are stored as text (a Python dict literal); give back the dict where possible."""
    if not isinstance(x, str):
        return x
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return x


def _int(x):
    return None if x is None or x != x else int(x)          # NaN-safe


def _float(x):
    return None if x is None or x != x else float(x)


def _tool_calls(text: str | None) -> list[dict]:
    calls = json.loads(text) if text else []
    return [{"name": c.get("name"), "input": _input(c.get("input")), "output": c.get("output") or "",
             "is_error": _bool(c.get("is_error"))} for c in calls]


def convert(data: Path, out: Path, settings_path: str | None = None) -> dict[str, int]:
    import pandas as pd

    s = settings.load(settings_path or settings.DEFAULT_PATH)
    alias = {f"Claude {m['name']}" if m["account"] == "Anthropic" else m["name"]: m["id"] for m in s["runs"]["models"]}
    alias.update({m["name"]: m["id"] for m in s["runs"]["models"]})

    q = pd.read_parquet(data / "questions.parquet").set_index("question_id")
    r = pd.read_parquet(data / "responses.parquet")
    t = pd.read_parquet(data / "tool_traces.parquet")
    unknown = sorted(set(r["model"]) - set(alias))
    if unknown:
        raise ValueError(f"models in the dataset that are not in the settings roster: {unknown}")

    traces = {(row.model, row.arm, row.question_id): row.tool_calls for row in t.itertuples(index=False)}
    dirs = {k: out / k for k in ("scores-corrected", "scores-as-scored", "runs")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for (model, arm), g in r.groupby(["model", "arm"], sort=True):
        stem = f"{alias[model]}__{arm}"
        files = {"corrected": open(dirs["scores-corrected"] / f"{stem}.jsonl", "w", encoding="utf-8"),
                 "as_scored": open(dirs["scores-as-scored"] / f"{stem}.jsonl", "w", encoding="utf-8"),
                 "resp": open(dirs["runs"] / f"{stem}.responses.jsonl", "w", encoding="utf-8"),
                 "stats": open(dirs["runs"] / f"{stem}.stats.jsonl", "w", encoding="utf-8")}
        try:
            order = "score_file_row" if "score_file_row" in g.columns else None
            g = g.sort_values(order) if order else g.assign(_i=g["question_id"].map(q["question_index"])).sort_values("_i")
            for row in g.itertuples(index=False):
                sid = row.question_id
                qq = q.loc[sid]
                base = {"slot_id": sid, "task_type": qq["task_type"], "region": qq["region"]}
                files["corrected"].write(json.dumps({**base, "all_correct": bool(row.fully_correct_corrected)}) + "\n")
                files["as_scored"].write(json.dumps({**base, "all_correct": bool(row.fully_correct_as_scored)}) + "\n")
                tokens = {"input_tokens": _int(row.input_tokens), "cached_input_tokens": _int(row.cached_input_tokens),
                          "cache_write_input_tokens": _int(row.cache_write_tokens), "output_tokens": _int(row.output_tokens),
                          "total_tokens": _int(row.total_tokens)}
                files["resp"].write(json.dumps({"slot_id": sid, "response": row.response, "status": row.status,
                                                "question_cost_usd": _float(row.cost_usd), "attempts": _int(row.attempts),
                                                "question_tokens": tokens}, ensure_ascii=False) + "\n")
                stats = {"slot_id": sid, "total_duration_ms": _float(row.duration_ms),
                         "harness": {"openai_hosted_actions": {"billed": _int(row.billed_search_actions) or 0},
                                     "final_turn_nudge": bool(row.turn_limit_nudged)},
                         "tool_calls": _tool_calls(traces.get((model, arm, sid)))}
                files["stats"].write(json.dumps(stats, ensure_ascii=False) + "\n")
        finally:
            for f in files.values():
                f.close()
        counts[stem] = len(g)
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="finretrieval-v2 from-dataset",
                                 description="Rebuild report_stats.py's input folders from the Hugging Face dataset")
    ap.add_argument("--data", required=True, help="folder with the dataset's parquet files")
    ap.add_argument("--out", required=True, help="folder to write scores-corrected/, scores-as-scored/ and runs/ into")
    ap.add_argument("--settings", default=None)
    a = ap.parse_args(argv)
    counts = convert(Path(a.data), Path(a.out), a.settings)
    print(f"wrote {len(counts)} configurations ({sum(counts.values())} answers) to {a.out}")
    return 0
