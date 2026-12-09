"""Checks for settings.py and study_settings.toml."""
import re
import shutil
import tempfile
from pathlib import Path

from finretrieval_v2 import settings

BASE = Path(settings.DEFAULT_PATH).read_text()


VARIANT_DIR = Path(tempfile.mkdtemp())


def variant(old: str, new: str) -> str:
    """A changed copy of the settings."""
    assert BASE.count(old) == 1, old
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False, dir=VARIANT_DIR)
    f.write(BASE.replace(old, new))
    f.close()
    return f.name


def fails(path: str, fragment: str):
    try:
        settings.load(path)
    except settings.SettingsError as e:
        assert fragment in str(e), str(e)
        return
    raise AssertionError(f"expected a SettingsError mentioning {fragment!r}")


# 1. the shipped file is valid
s = settings.load()
assert s["_derived"]["last_end_cal_index"] == 2026 * 4 + 3
# the reported statistics: report_stats.py's defaults are the settings' bootstrap (Nov 20)
assert s["statistics"]["bootstrap_resamples"] == 4000 and s["statistics"]["bootstrap_seed"] == 20261116

# 2. hash: comments and spacing don't change it; a value does
h = s["_derived"]["hash"]
assert settings.load(variant("[study]", "# a new comment\n[study]"))["_derived"]["hash"] == h
assert settings.load(variant("max_paid_attempts = 5", "max_paid_attempts = 4"))["_derived"]["hash"] != h

# 3. pinned choices can't be changed in the file alone
fails(variant("fiscal_year_end_quota = false", "fiscal_year_end_quota = true"), "needs a code change")
fails(variant('test = "paired"', 'test = "two_proportion_z"'), "needs a code change")   # Nov 13: the paired test is pinned

# 4. other validation
fails(variant('restatement_convention = "published"', 'restatement_convention = "D"'), "published, A, B or C")
fails(variant('"revenue_per_unit",\n]', '"revenue_per_unit", "made_up_ratio",\n]'), "unknown named ratios")
fails(variant('model = "gpt-6.1-sol"\ntemperature', 'model = "gpt-9"\ntemperature'), "[judge] model")
# Nov 15: the main seed is set since Nov 14, so match whatever it is
fails(variant(re.search(r"pilot = 20261111\nmain = \d+", BASE).group(0), "pilot = 20261111\nmain = 20261111"), "must differ")
fails(variant('primary = { kind = "mcp_vs_web", model = "Opus 5.5", scope = "all" }', 'primary = { kind = "mcp_vs_web", model = "Opus 9", scope = "all" }'), "not a roster model")
fails(variant('mode = "mcp_plus_web", scope = "all" }', 'mode = "both", scope = "all" }'), "needs a mode")

print("settings checks: OK; hash", h)

# 5. seeds: pilot fixed, main from the Nov 14 beacon; the draw-settings hash ignores run settings
assert s["seeds"]["pilot"] == 20261111 and s["seeds"]["main"] == 30767989019381028   # Nov 14 beacon seed
dh = s["_derived"]["draw_hash"]
assert settings.load(variant("max_paid_attempts = 5", "max_paid_attempts = 4"))["_derived"]["draw_hash"] == dh
assert settings.load(variant("first_fiscal_year = 2015", "first_fiscal_year = 2016"))["_derived"]["draw_hash"] != dh
print("seed checks: OK")

# load_repo_env: reads .env from the working folder (repository root), never overrides the session
import os
tmp = Path(tempfile.mkdtemp()); here = Path.cwd(); os.chdir(tmp)
try:
    try:
        settings.load_repo_env(); raise AssertionError("no .env should fail")
    except FileNotFoundError:
        pass
    (tmp / ".env").write_text("V2_TEST_KEY=from-file\nV2_TEST_SESSION=from-file\n")
    os.environ["V2_TEST_SESSION"] = "from-session"
    settings.load_repo_env()
    assert os.environ["V2_TEST_KEY"] == "from-file" and os.environ["V2_TEST_SESSION"] == "from-session"
finally:
    os.chdir(here); shutil.rmtree(tmp)
print("repo .env checks: OK")
