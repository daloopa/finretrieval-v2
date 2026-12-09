# Changelog

## 2.0.0: first public release

This is the code that produced the FinRetrieval v2 results, cleaned up for release. Behaviour is unchanged except where noted below, so the published numbers reproduce exactly.

### Where the code comes from

- **Study code** (`src/finretrieval_v2/*.py`): settings, key building, harness export and collection, the judge, the review and the statistics, as they stood when the results were final (November 2026).
- **Controlled harness** (`src/finretrieval_v2/harness/`): the agent loop that ran every model, at HARNESS_VERSION 1.6.0 with the settings of its September 26, 2026 benchmark run. It includes the additions made for v2: four new model aliases and an MCP tool-list fingerprint on every MCP-arm question.

### Changes from the code as run

**Study fixes, now part of the code** (each marked with a one-line comment):
- `review_v2.py` splits record files on `"\n"` only, not `splitlines()`, because response text contains U+2028 and U+0085.
- `report_stats.py` leaves answers without a reported cost (`question_cost_usd` is None, for example a retried OpenRouter question where one attempt had no provider-reported cost) out of cost comparisons, pairwise, and reports how many. Time, tokens and accuracy use every question.

**Settings:**
- `[statistics]` now says `bootstrap_resamples = 4000` and `bootstrap_seed = 20261116`, the values behind the reported figures (`report_stats.py` defaults). The study's settings file said 10,000 and 20261113, which only the earlier `stats_v2.py` read.
- Removed the internal link to the study plan and the internal harness repository, branch and commit fields. Comments no longer name individuals.
- Because of these edits, the settings hash differs from the study's final settings file (`f350d816a936e1fa`). The draw-settings hash also differs (`0e39519fc7fa815c` in the study) because it covers the company coverage list, which is not released.

**Not included** (they read Daloopa's internal database, or were single-use):
- The sampler, the coverage list, the seed script and the database checks (`check_db*.py`, `key_checks.py`, `db_source.py`).
- The question writer (`drafting_v2.py` and its prompt), with the harness code it used: the database connection, context rows and Marketplace screenshot capture. It depends on Daloopa's internal database, so it can't be run outside Daloopa, and it would expose internal schema details. The approved questions are in the dataset.
- `build_keys.py recheck` (compared keys with the database just before and after the runs) and `build_keys.py replacements` (fed the sampler).
- `stats_v2.py`, superseded by `report_stats.py` for the reported statistics.
- One-off repair scripts (see below).

**Harness, trimmed to what the study ran:**
- Kept the controlled-harness collector, its retry path, the orchestrator's `run`, `status` and `merge` steps, and cost pricing.
- Removed the native agent-SDK and browser chatbot collectors, the browser and database helpers, the harness's own question generator, and the orchestrator's `score` and `all` steps, which used the v1 single-value judge. v2 scores with `judge_v2.py`. `--judge-model` stays in the run manifest as part of a run's identity.
- Renamed the package to `finretrieval_v2.harness`. `model_registry.yaml` (list prices) now ships in the package, and the cost functions the study imported from the harness's scripts are in `harness/estimate_cost.py`, copied unchanged.
- The web-fetch tool's default User-Agent no longer carries a personal contact email; set `HARNESS_FETCH_USER_AGENT` to one with your own. The OpenRouter attribution headers name this repository. Neither affects answers or scores (the User-Agent's hash is recorded in each run's provenance, so it differs from the study's).

**Added:**
- `finretrieval-v2 from-dataset` (`from_dataset.py`) rebuilds the score and run folders `report_stats.py` reads from the Hugging Face dataset's tables, so every published statistic can be recomputed from the dataset. Each answer's row in its corrected score file (`responses.score_file_row`) is kept, because the US / non-US region-gap bootstrap draws questions in that order. Checked against the study's final report: all 1,148 values match.

**Tests:**
- The study's test scripts are in `tests/study/check_*.py` and run under pytest through `tests/test_study.py`. Parts that exercised the sampler, the seed script or the database checks were removed.
- The harness's tests for removed collectors and steps were removed. `tests/test_release.py` checks the model strings and statistics settings, and, with the dataset downloaded, the headline results.

### Study-time repairs (one-off scripts, not included)

- **Burlington period end (Nov 19):** in `computation:segments_geography:08`, the reviewer's approved wording said Burlington's fiscal Q1 2023 ended April 30, 2023. It ended Saturday, April 29, 2023, and the question was corrected before the runs.
- **Key-check sheet (Nov 19):** the approved question wording was added as a column to the main key-check sample sheet, so each sampled value could be checked against the question that asks for it. No key changed.
- **Question review first pass (Nov 19):** a first-pass review of the drafted questions was copied into the reviewer columns where they were still empty. Every row was confirmed by the reviewer, rows marked unsure were left for the reviewer, and the 150 pilot questions already reviewed were not touched.
- **Guidance actuals carried between draw rounds (Nov 17):** the analyst's beat-or-miss actuals were carried into the next draw round's sheet only where both the slot and the company were unchanged. A replaced slot (new company) was filled afresh.

### Dated decisions

Dates are when each choice was made. Every choice was made before any result it could affect.

- **Nov 6:** model roster and runs: eight models, two modes, one run each, on the controlled harness with its September 26 settings.
- **Nov 9:**
  - Statistics: accuracy as share fully correct; alpha 0.05, two-sided; comparisons named in advance.
  - Grading per value, with a question correct only if every value is.
- **Nov 10:**
  - Answer keys are computed in code from the drawn values, and frozen and hashed before the runs. Fixes go into a logged corrections file.
  - Seed rules; no fiscal-year-end quota.
- **Nov 11:**
  - The key is Daloopa's published figure, almost always as first reported.
  - Questions use the filing's line-item names, the period and its end date, the unit and the restatement convention.
  - GPT-6 Astra writes the questions.
  - The judge and the writer run with reasoning effort `medium`.
  - Cost, time and tokens per question count every paid attempt.
  - Every MCP-arm question records the MCP server version and a tool-list fingerprint.
  - DeepSeek V4.1 Flash (the version then served) replaces V4 Flash 0731.
- **Nov 13:**
  - A fifth question type (cross-company values), giving 5 × 100 questions.
  - MCP versus web comparisons are paired: McNemar's exact test and a paired bootstrap interval. The paper's pooled z-test is reported beside them.
  - The pilot's too-easy gate applies to the best web-only configuration.
  - Tickers containing a digit are classed as non-US.
- **Nov 14:**
  - The main seed comes from the NIST randomness beacon.
  - Beat-or-miss eligibility rules.
  - A beat-or-miss question that can't be keyed is replaced by the next company in its region's seeded order (option B).
- **Nov 15:**
  - Only initial guidance ranges are drawn.
  - Pilot questions are worded with the main seed.
  - Half-year period ends are read from the fiscal calendar.
  - Temporal derivation from the prior study is restored in drafting.
- **Nov 17:**
  - Keys are checked against the company's other series for the same line item before the main freeze.
  - The failure review covers web-only failures too.
  - The question review sheet shows currencies and screenshot status.
- **Nov 18:** drafting reconnects to the database after a dropped connection.
- **Nov 20:** answers without a reported cost are left out of cost comparisons, pairwise.
