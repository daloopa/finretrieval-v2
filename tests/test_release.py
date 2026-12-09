"""Checks that this release matches the published study: model strings, statistics settings,
and (with the dataset downloaded) the headline results."""
import os
from pathlib import Path

import pytest

from finretrieval_v2 import settings
from finretrieval_v2.harness.llm_config import MODEL_REGISTRY

# The API model strings the study ran (model_api_id in the dataset's responses table)
RUN_MODEL_STRINGS = {
    "opus-5.5": "claude-opus-5-5",
    "sonnet-5.5": "claude-sonnet-5-5",
    "gpt-6.1-sol": "gpt-6.1-sol",
    "gpt-6-luna": "gpt-6-luna",
    "gemini-3.8-flash-or": "google/gemini-3.8-flash",
    "gemini-4-argon-or": "google/gemini-4-argon",
    "deepseek-v4.1-flash-1017": "deepseek/deepseek-v4.1-flash-1017",
    "deepseek-v4-pro-0813": "deepseek/deepseek-v4-pro-0813",
}


def test_roster_uses_the_run_model_strings():
    s = settings.load()
    roster = {m["id"] for m in s["runs"]["models"]}
    assert roster == set(RUN_MODEL_STRINGS)
    for alias, api_id in RUN_MODEL_STRINGS.items():
        assert MODEL_REGISTRY[alias].model_id == api_id, alias
    for role in ("judge", "drafting"):                         # judge GPT-6.1 Sol, writer GPT-6 Astra
        assert s[role]["model"] in MODEL_REGISTRY, role


def test_report_stats_defaults_match_the_settings():
    import argparse

    from finretrieval_v2 import report_stats

    seen = {}

    def capture(self, args=None, namespace=None):
        seen.update(vars(original(self, ["--scores", "x", "--runs", "y"])))
        raise SystemExit(0)

    original = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = capture
    try:
        with pytest.raises(SystemExit):
            report_stats.main([])
    finally:
        argparse.ArgumentParser.parse_args = original
    st = settings.load()["statistics"]
    assert (seen["boot"], seen["seed"]) == (st["bootstrap_resamples"], st["bootstrap_seed"]) == (4000, 20261116)


DATA = Path(os.environ.get("FINRETRIEVAL_V2_DATA", "data/finretrieval-v2"))


@pytest.mark.skipif(not (DATA / "responses.parquet").exists(),
                    reason="dataset not downloaded (set FINRETRIEVAL_V2_DATA; see the README)")
def test_headline_results_reproduce_from_the_dataset():
    import pandas as pd

    r = pd.read_parquet(DATA / "responses.parquet")
    opus = r[r["model"] == "Claude Opus 5.5"].groupby("arm")["fully_correct_corrected"].sum()
    assert opus.to_dict() == {"mcp_plus_web": 485, "web_only": 450}
    assert len(r) == 8000 and r.groupby(["model", "arm"]).size().eq(500).all()


@pytest.mark.skipif(not (DATA / "tool_traces.parquet").exists(),
                    reason="dataset not downloaded (set FINRETRIEVAL_V2_DATA; see the README)")
def test_report_statistics_recompute_from_the_dataset(tmp_path):
    import json

    from finretrieval_v2 import from_dataset, report_stats

    from_dataset.convert(DATA, tmp_path)
    out = tmp_path / "report_stats.json"
    assert report_stats.main(["--scores", str(tmp_path / "scores-corrected"),
                              "--scores-as-scored", str(tmp_path / "scores-as-scored"),
                              "--runs", str(tmp_path / "runs"), "--out", str(out)]) == 0
    rs = json.loads(out.read_text())
    opus = rs["models"]["opus-5.5"]["accuracy"]
    assert (opus["mcp_correct"], opus["web_correct"], opus["only_mcp"], opus["only_web"]) == (485, 450, 47, 12)
    assert opus["ci95_pp"] == [4.0, 10.0]
    assert rs["models"]["opus-5.5"]["accuracy_as_scored"]["mcp_correct"] == 474
    assert rs["sign_test"]["positive"] == 8 and len(rs["models"]) == 8
    assert rs["domain"]["searches"] == 45438 and rs["domain"]["answers_citing_web_only"] == 138
    # the region-gap bootstrap draws questions in score-file order (responses.score_file_row)
    import pandas as pd
    if "score_file_row" in pd.read_parquet(DATA / "responses.parquet", columns=None).columns:
        lo, hi = rs["region_gap_difference"]["ci95_pp"]
        assert round(lo, 2) == 0.55 and round(hi, 2) == 8.30
