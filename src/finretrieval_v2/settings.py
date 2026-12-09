"""Load, validate and hash study_settings.toml (FinRetrieval v2).

Every script (sampler, key builder, judge, scoring) reads the design from here, so a design
change is an edit to study_settings.toml. Settings the code does not yet vary on are pinned:
changing one raises an error that says code must change too, so the file never claims a design
the code doesn't follow.

    python settings.py                 # validate and print the hash
    python settings.py other.toml
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import tomllib
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("study_settings.toml")

# Choices recorded in the file that the code implements one way only.
PINNED = {
    ("population", "us_rule"): "us_traded_or_us_hq",
    ("population", "fiscal_year_end_quota"): False,
    ("population", "exclude_prior_study_points"): False,
    ("periods", "keep_fy_and_q4_balance_copies"): True,
    ("computation", "change_share"): 0.5,
    ("computation", "guidance"): "beat_or_miss",
    ("judge", "per_value"): True,
    ("judge", "blank_counts_as_wrong"): True,
    ("statistics", "test"): "paired",                  # Nov 13: McNemar + paired bootstrap (was two_proportion_z)
    ("statistics", "paired_test"): "mcnemar_exact",
    ("statistics", "paired_interval"): "bootstrap",
    ("statistics", "multiple_comparison_correction"): "none",
}
KNOWN_NAMED_RATIOS = {
    "interest_coverage", "effective_tax_rate", "return_on_equity",
    "revenue_cagr_3y", "operating_income_cagr_3y", "net_income_cagr_3y", "diluted_eps_cagr_3y",
    "long_term_debt_to_equity", "quick_ratio", "equity_ratio",
    "cash_conversion", "capex_to_da", "dividends_to_ocf",
    "segment_operating_margin", "revenue_per_unit",
}
KNOWN_TYPES = ["single_value", "period_snapshot", "time_series", "computation", "cross_company"]
KNOWN_LINE_ITEMS = {"revenue", "gross_profit", "operating_income", "net_income", "total_assets",
                    "total_equity", "cash", "operating_cash_flow", "capex"}


class SettingsError(ValueError):
    pass


def cal_index(d: dt.date) -> int:
    """Calendar quarter index used by the sampler: year * 4 + quarter (Sep 30, 2026 -> 2026*4+3)."""
    return d.year * 4 + (d.month - 1) // 3 + 1


def _check(cond: bool, msg: str, errors: list[str]):
    if not cond:
        errors.append(msg)


def validate(s: dict) -> None:
    e: list[str] = []
    for (sec, key), want in PINNED.items():
        got = s.get(sec, {}).get(key)
        _check(got == want, f"[{sec}] {key} = {got!r}: the code implements only {want!r}; "
                            f"changing it needs a code change, not just this file", e)
    b, p = s["bank"], s["pilot"]
    _check(b["types"] == KNOWN_TYPES, f"[bank] types must be {KNOWN_TYPES} (code draws these five)", e)
    cc = s.get("cross_company", {})
    _check(cc.get("companies", 0) >= 2, "[cross_company] companies must be at least 2", e)
    _check(set(cc.get("categories", [])) <= set(b["categories"]) and cc.get("categories"),
           "[cross_company] categories must be bank categories", e)
    _check(cc.get("line_items") and not set(cc["line_items"]) - KNOWN_LINE_ITEMS,
           f"[cross_company] line_items must come from {sorted(KNOWN_LINE_ITEMS)}", e)
    _check(cc.get("fiscal_years_only") is True, "[cross_company] fiscal_years_only: the code draws fiscal years only", e)
    _check(cc.get("max_peer_candidates", 0) >= 4, "[cross_company] max_peer_candidates too small", e)
    _check(len(b["categories"]) == 6 and len(set(b["categories"])) == 6, "[bank] needs six distinct categories", e)
    for name, sec in (("bank", b), ("pilot", p)):
        n, us = sec["questions_per_type"], sec["us_per_type"]
        _check(n >= len(b["categories"]), f"[{name}] questions_per_type below the number of categories", e)
        _check(0 < us < n, f"[{name}] us_per_type must be between 0 and questions_per_type", e)
    _check(b["snapshot_size"] >= 2 and b["series_length"] >= 2, "[bank] snapshot_size and series_length must be >= 2", e)
    per = s["periods"]
    _check(2000 <= per["first_fiscal_year"] <= 2030, "[periods] first_fiscal_year out of range", e)
    _check(per["restatement_convention"] in ("published", "A", "B", "C"),
           "[periods] restatement_convention must be published, A, B or C", e)
    c = s["computation"]
    try:
        by = dt.date.fromisoformat(c.get("guidance_announced_by", ""))
        _check(by < dt.date.fromisoformat(per["last_period_end"]),
               "[computation] guidance_announced_by must be before [periods] last_period_end", e)
    except ValueError:
        e.append("[computation] guidance_announced_by must be a date, YYYY-MM-DD")
    _check(isinstance(c.get("guidance_exclude_name_terms"), list)
           and all(isinstance(t, str) and t.strip() for t in c["guidance_exclude_name_terms"]),
           "[computation] guidance_exclude_name_terms must be a list of words", e)
    _check(isinstance(c.get("guidance_max_years_ahead"), int) and c["guidance_max_years_ahead"] >= 0,
           "[computation] guidance_max_years_ahead must be a non-negative integer", e)
    _check(isinstance(c.get("guidance_first_in_run"), bool), "[computation] guidance_first_in_run must be true or false", e)
    _check(c.get("guidance_replacement_reasons") == ["no_actual_yet", "not_initial_range", "withdrawn", "basis_mismatch",
                                                     "announcement_screen"],
           "[computation] guidance_replacement_reasons: the code implements no_actual_yet, not_initial_range, "
           "withdrawn, basis_mismatch, announcement_screen", e)
    _check(isinstance(c.get("guidance_annual_year_end_only"), bool),
           "[computation] guidance_annual_year_end_only must be true or false", e)
    _check(isinstance(c.get("amends_draw_settings_hash", ""), str),
           "[computation] amends_draw_settings_hash must be a hash string", e)
    unknown = set(s["computation"]["named_ratios"]) - KNOWN_NAMED_RATIOS
    _check(not unknown, f"[computation] unknown named ratios {sorted(unknown)}", e)
    r = s["runs"]
    ids = [m["id"] for m in r["models"]]
    names = [m["name"] for m in r["models"]]
    _check(len(set(ids)) == len(ids) and len(set(names)) == len(names), "[runs] model names and ids must be unique", e)
    _check(r["first_model"] in ids, "[runs] first_model must be one of the models' ids", e)
    _check(r["modes"] == ["mcp_plus_web", "web_only"], "[runs] modes must be mcp_plus_web and web_only", e)
    _check(r["search_backend"] in ("openai", "tavily") and r["search_depth"] in ("basic", "deep"),
           "[runs] search_backend openai|tavily, search_depth basic|deep", e)
    _check(r["max_turns"] == 30, "[runs] max_turns: the harness fixes 30 (MAX_TURNS); changing it needs a HARNESS_VERSION bump", e)
    j = s["judge"]
    _check(j["model"] in ids, "[judge] model should be one of the roster's ids (as in the paper and the Sept 26 harness run)", e)
    _check(j.get("reasoning_effort") in ("low", "medium", "high"), "[judge] reasoning_effort must be low, medium or high", e)
    for k in ("value_rel_tolerance", "percent_abs_tolerance", "ratio_abs_tolerance", "currency_rel_tolerance"):
        _check(0 < j[k] < 1, f"[judge] {k} must be between 0 and 1", e)
    st = s["statistics"]
    _check(isinstance(st.get("bootstrap_resamples"), int) and st["bootstrap_resamples"] >= 1000,
           "[statistics] bootstrap_resamples must be an integer of at least 1,000", e)
    _check(isinstance(st.get("bootstrap_seed"), int) and st["bootstrap_seed"] > 0, "[statistics] bootstrap_seed must be set", e)
    _check(0 < st["alpha"] < 1 and 0 < st["interval"] < 1, "[statistics] alpha and interval must be between 0 and 1", e)
    _check(st["headline_interval"] in ("wald", "wilson") and st["subgroup_interval"] in ("wald", "wilson"),
           "[statistics] intervals must be wald or wilson", e)
    scopes = {"all", *KNOWN_TYPES}
    for t in [st["primary"], *st["secondary"]]:
        _check(t.get("kind") in ("mcp_vs_web", "us_vs_non_us"), f"[statistics] kind {t.get('kind')!r} unknown", e)
        _check(t["model"] in names, f"[statistics] {t['model']!r} is not a roster model name", e)
        _check(t["scope"] in scopes, f"[statistics] scope {t['scope']!r} must be 'all' or a type", e)
        if t.get("kind") == "us_vs_non_us":
            _check(t.get("mode") in r["modes"], f"[statistics] us_vs_non_us needs a mode from {r['modes']}", e)
    k_ = s["keys"]
    _check(k_["input_values"] in ("normalized", "as_labelled"), "[keys] input_values must be normalized or as_labelled", e)
    _check(k_["beat_or_miss_graded"] in (["actual", "verdict"], ["verdict"]),
           "[keys] beat_or_miss_graded must be [\"actual\", \"verdict\"] or [\"verdict\"]", e)
    _check(0 < k_["pilot_key_check_sample"] <= 1, "[keys] pilot_key_check_sample must be a share", e)
    d = s["drafting"]
    _check(d["quarter_fiscal_share"] == 0.5, "[drafting] quarter_fiscal_share: the prior study used 0.5; changing it needs a code change", e)
    _check(d["max_attempts"] >= 1 and d["context_rows"] >= 0, "[drafting] max_attempts >= 1 and context_rows >= 0", e)
    _check(d["percent_decimals"] >= 1 and d["ratio_decimals"] >= 2,
           "[drafting] requested decimals must keep rounding inside the judge tolerance", e)
    for k, v in s["gates"].items():
        _check(0 < v < 1, f"[gates] {k} must be a share between 0 and 1", e)
    t_ = s.get("pilot_target", {})
    _check(t_.get("model") in names, "[pilot_target] model must be a roster model name", e)
    _check(0 < t_.get("min_mcp_advantage_points", 0) < 100, "[pilot_target] min_mcp_advantage_points must be in points (0-100)", e)
    _check(t_.get("rule") == "pooled_and_positive_in_every_sample", "[pilot_target] rule: the code implements pooled_and_positive_in_every_sample", e)
    _check(0 < t_.get("review_if_any_model_behind_points", 0) < 100, "[pilot_target] review_if_any_model_behind_points must be in points", e)
    rule = s.get("seed_rule", {})
    _check(set(rule) == {"beacon", "pulse_time_utc", "committed_draw_settings_hash"},
           "[seed_rule] needs beacon, pulse_time_utc and committed_draw_settings_hash", e)
    seeds = s["seeds"]
    _check(all(isinstance(v, int) and v >= 0 for v in seeds.values()), "[seeds] must be non-negative integers", e)
    _check(not (seeds["pilot"] and seeds["pilot"] == seeds["main"]), "[seeds] pilot and main seeds must differ", e)
    if e:
        raise SettingsError("study settings are invalid:\n  - " + "\n  - ".join(e))


def settings_hash(s: dict) -> str:
    """SHA-256 of the parsed settings (key order and comments don't matter), first 16 hex."""
    blob = json.dumps(s, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


DRAW_SECTIONS = ("bank", "population", "periods", "computation", "cross_company")


def file_sha256(path: Path) -> str | None:
    """Full SHA-256 of a file's bytes, or None if it doesn't exist."""
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def coverage_path(s: dict, settings_path: str | Path) -> Path:
    """The coverage list the settings name, relative to the settings file's folder."""
    return Path(settings_path).resolve().parent / s["population"]["coverage_file"]


def draw_settings_hash(s: dict, coverage_sha256: str | None = None) -> str:
    """Hash of everything that shapes the draw: the draw settings and (Nov 13) the coverage list's
    bytes, so a changed company list can't go unnoticed after the commitment. Committed in the
    plan at sign-off and mixed into the main seed; run, judge and statistics settings can change
    without touching it."""
    return settings_hash({**{k: s[k] for k in DRAW_SECTIONS}, "coverage_sha256": coverage_sha256})


def load(path: str | Path = DEFAULT_PATH) -> dict:
    with open(path, "rb") as f:
        s = tomllib.load(f)
    validate(s)
    last = s["periods"]["last_period_end"]
    cov_sha = file_sha256(coverage_path(s, path))
    s["_derived"] = {
        "last_end_cal_index": cal_index(last if isinstance(last, dt.date) else dt.date.fromisoformat(last)),
        "hash": settings_hash({k: v for k, v in s.items() if k != "_derived"}),
        "draw_hash": draw_settings_hash(s, cov_sha),
        "coverage_sha256": cov_sha,
        "path": str(path),
    }
    return s


def load_repo_env() -> None:
    """Load .env from the working folder (run the commands from the repository root).

    load_dotenv() alone searches from this module's own folder, so it would not find the
    repository's .env (Nov 12). Variables already set in the session, such as API keys, are
    not overridden."""
    from dotenv import load_dotenv
    env = Path.cwd() / ".env"
    if not env.exists():
        raise FileNotFoundError(f"no .env in {Path.cwd()}: run this from the repository root")
    load_dotenv(env, override=False)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else DEFAULT_PATH
    try:
        s = load(path)
    except SettingsError as err:
        print(err)
        return 1
    print(f"settings OK: {path}")
    print(f"hash {s['_derived']['hash']}  (record this with each draw and in the pre-registration)")
    print(f"draw-settings hash {s['_derived']['draw_hash']}  (commit this in the plan at sign-off; covers the coverage list too)")
    print(f"coverage list {s['population']['coverage_file']}: sha256 {s['_derived']['coverage_sha256'] or 'not included in this release'}")
    if not s["seeds"]["main"]:
        print("open: main seed not yet set (comes from the beacon after pilot sign-off)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
