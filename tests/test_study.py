"""The study's own checks (tests/study/check_*.py), run as they were during the study: each is a
script that asserts as it goes, on the synthetic draw in tests/study/synthetic_draw_example.
No model, database or network is used."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

STUDY = Path(__file__).with_name("study")
CHECKS = sorted(STUDY.glob("check_*.py"))


@pytest.mark.parametrize("script", CHECKS, ids=[p.stem for p in CHECKS])
def test_study_check(script, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(STUDY)}
    run = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
