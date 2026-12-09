# FinRetrieval v2

Code for FinRetrieval v2, the second round of the [FinRetrieval](https://github.com/daloopa/finretrieval) benchmark for AI agents that retrieve historical financial data.

FinRetrieval v2 compared eight models. Each answered the same 500 financial questions twice, once with the [Daloopa MCP server](https://docs.daloopa.com/docs/daloopa-mcp) plus web search and once with web search only. That makes 16 configurations and 8,000 answers, collected on November 19–20, 2026. Every model ran in the same controlled agent loop, with the same prompt, tools and limits.

📊 [Dataset](https://huggingface.co/datasets/daloopa/finretrieval-v2) · 📄 [FinRetrieval v1 paper](https://arxiv.org/abs/2603.04403) · 💻 [FinRetrieval v1 code](https://github.com/daloopa/finretrieval)

## What's new in v2

- **Five question types, 100 questions each:** single values, period snapshots, five-period time series, computations (year-on-year changes, ratios and guidance beat-or-miss), and cross-company values. Half of each type is about US companies and half about non-US companies.
- **Several values per question.** The judge gives one verdict per value, and a question counts as correct only if every value is.
- **Paired comparisons.** Both modes answer the same questions, so MCP-versus-web gaps use McNemar's exact test and a paired bootstrap interval.
- **A controlled harness.** One agent loop drives every model, with the same tools and limits, in place of each provider's own agent SDK. Its code is in `src/finretrieval_v2/harness`.
- **Logged corrections.** Wrong answer keys and judge errors found in the post-run review are corrected with filing evidence in copies of the keys and scores. The frozen keys and the original scores are never changed.

## Installation

The code needs Python 3.12. [uv](https://docs.astral.sh/uv/) installs the exact versions the study ran with, from `uv.lock`:

```bash
git clone https://github.com/daloopa/finretrieval-v2.git
cd finretrieval-v2
uv sync
```

Or with pip (versions resolve from `pyproject.toml`, so they may be newer than the study's):

```bash
pip install -e .
```

Either way, this installs the `finretrieval-v2` command. Run `finretrieval-v2 --help` to list the steps.

## Reproduce the results

Reproducing the results needs no API keys and no Daloopa access.

1. Download the dataset:

   ```bash
   pip install -U huggingface_hub
   hf download daloopa/finretrieval-v2 --repo-type dataset --local-dir data/finretrieval-v2
   ```

2. Check the headline results (Claude Opus 5.5: 485/500 fully correct with MCP + web, 450/500 web only, after corrections):

   ```bash
   FINRETRIEVAL_V2_DATA=data/finretrieval-v2 uv run pytest tests/test_release.py
   ```

3. Recompute every statistic in the report. `from-dataset` rebuilds the folders `report_stats.py` reads from the dataset's tables, and `stats` writes every analysis to one JSON file. That covers accuracy and McNemar tests per model, bootstrap intervals, time, cost and tokens per question, and results by question type and region:

   ```bash
   finretrieval-v2 from-dataset --data data/finretrieval-v2 --out data/v2-from-dataset
   finretrieval-v2 stats --scores data/v2-from-dataset/scores-corrected \
       --scores-as-scored data/v2-from-dataset/scores-as-scored \
       --runs data/v2-from-dataset/runs --out report_stats.json
   ```

   The bootstrap uses 4,000 resamples with seed 20261116, so the intervals reproduce exactly.

## Models

| Model | Harness alias | API model string | Served by |
|---|---|---|---|
| Claude Opus 5.5 | `opus-5.5` | `claude-opus-5-5` | Anthropic |
| Claude Sonnet 5.5 | `sonnet-5.5` | `claude-sonnet-5-5` | Anthropic |
| GPT-6.1 Sol | `gpt-6.1-sol` | `gpt-6.1-sol` | OpenAI |
| GPT-6 Luna | `gpt-6-luna` | `gpt-6-luna` | OpenAI |
| Gemini 4 Argon | `gemini-4-argon-or` | `google/gemini-4-argon` | OpenRouter |
| Gemini 3.8 Flash | `gemini-3.8-flash-or` | `google/gemini-3.8-flash` | OpenRouter |
| DeepSeek V4 Pro | `deepseek-v4-pro-0813` | `deepseek/deepseek-v4-pro-0813` | OpenRouter |
| DeepSeek V4.1 Flash | `deepseek-v4.1-flash-1017` | `deepseek/deepseek-v4.1-flash-1017` | OpenRouter |

Two more models had fixed roles: GPT-6.1 Sol was the judge and GPT-6 Astra wrote the questions. Every model ran with reasoning effort `medium`.

Harness settings (version 1.6.0): web search through the OpenAI backend at `basic` depth, with GPT-6 Luna as the fixed search model; at most 30 model requests per attempt, 5 paid attempts per question (20 attempts in all) and a 1,200-second response timeout. All study settings are in [`src/finretrieval_v2/study_settings.toml`](src/finretrieval_v2/study_settings.toml).

## Run the benchmark yourself

### API keys and MCP access

```bash
cp .env.example .env               # add your model provider keys and Daloopa API key
cp .mcp.example.json .mcp.json     # the Daloopa MCP server; reads DALOOPA_BEARER_TOKEN
uv run python scripts/refresh_daloopa_token.py   # API key -> bearer token, into .env and .mcp.json
```

| Variable | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | Claude models |
| `OPENAI_API_KEY` | GPT models, the web-search model, the judge and the question writer |
| `OPENROUTER_API_KEY` | Gemini and DeepSeek models |
| `DALOOPA_API_KEY` | The MCP + web arm (see [Daloopa MCP](https://docs.daloopa.com/docs/daloopa-mcp) for access) |
| `HARNESS_FETCH_USER_AGENT` | The User-Agent the harness sends when it opens web pages; include your own contact email, e.g. `my-research-bot/1.0 (contact: you@example.org)`. SEC EDGAR asks automated clients for one. |

`.env` and `.mcp.json` are in `.gitignore`. Never commit them.

### Pipeline

Run each step from the repository root. Steps 1 and 2 used Daloopa's internal data, so their code is not in this release. Steps 3–7 run on a draw folder.

| # | Step | Command | Needs |
|---|---|---|---|
| 1 | **Sample**: a seeded draw of 500 questions from Daloopa's coverage | not in this release (see below) | Daloopa internal database |
| 2 | **Draft**: a model (GPT-6 Astra) writes each question from the drawn values and a screenshot of the source cell; a reviewer approves or edits every question | not in this release (see below) | Daloopa internal database |
| 3 | **Keys**: build answer keys in code, freeze and hash them before any run | `finretrieval-v2 keys build \| freeze \| verify --draw <draw>` | — |
| 4 | **Run**: export the approved questions, run the 16 configurations, collect the answers with cost, time and tokens | `finretrieval-v2 harness export`, `finretrieval-v2 harness command` (prints the `finretrieval-v2 matrix run / status / merge` commands), then `finretrieval-v2 harness collect` | Provider keys, Daloopa MCP |
| 5 | **Judge**: one verdict per value | `finretrieval-v2 judge --draw <draw> --name <run>` | OpenAI key |
| 6 | **Review**: a dossier per failed question, root causes, key checks and judge overrides | `finretrieval-v2 review extract \| collect \| apply`, then `finretrieval-v2 keys fix` | — |
| 7 | **Statistics** | `finretrieval-v2 stats --scores ... --runs ...` | — |

The sampler, the question writer, the company coverage list and the database checks are not included, because they read Daloopa's internal database. The draw itself is described by its settings in `study_settings.toml`: seed `30767989019381028` (from the NIST randomness beacon, Nov 14, 2026), 100 questions per type, 50 US and 50 non-US, six categories, and fiscal periods from 2015 through September 30, 2026. The drafted questions, frozen keys and source links are in the dataset.

## Scoring

- **Per value:** the judge (GPT-6.1 Sol, prompt in [`judge_v2.py`](src/finretrieval_v2/judge_v2.py)) extracts each value from the answer and compares it with the key, allowing for units. A question is **fully correct** only if every value is correct. A blank counts as wrong.
- **Tolerances:**
  - reported values: within 0.1% of the key, or at the filing's precision
  - computed percentages: within 0.1 percentage point
  - computed plain ratios: within 0.01
  - computed currency amounts: within 0.1%
- **Model failures** (turn limit, errors after the attempt cap) are scored wrong without calling the judge.
- **Code cross-check:** a deterministic check re-tests every extracted number against the key and records any disagreement with the judge. It never overrides the judge.

### Corrections

Corrections are applied to copies. The frozen keys (`keys.jsonl`, hash recorded before the runs) and the original score files are never changed.

- **Key fixes:** a key found wrong in review is logged in `key_fixes.csv` with the old and new value, its cause, filing evidence and the reviewer. `finretrieval-v2 keys fix` writes `keys_corrected.jsonl`.
- **Judge overrides:** a verdict found wrong in review is logged in `score_overrides.csv` with the reason and evidence. `finretrieval-v2 review apply` writes a corrected copy of the scores.

The dataset reports both **as scored** and **corrected** results, and lists every correction in its `corrections` table.

## Repository layout

```
src/finretrieval_v2/
  cli.py                  the finretrieval-v2 command
  study_settings.toml     every design choice the code reads
  settings.py             loads and validates the settings, and hashes them
  build_keys.py           answer keys: build, sample, freeze, verify, fix (steps 3 and 6)
  harness_v2.py           export, collect and score on the harness (steps 4 and 5)
  judge_v2.py             the judge prompt and per-value scoring
  review_v2.py            the post-run failure review (step 6)
  report_stats.py         the reported statistics (step 7)
  from_dataset.py         rebuilds report_stats.py's inputs from the Hugging Face dataset
  harness/                the controlled harness (version 1.6.0)
    collection/collectors/harness/   agent loop, provider adapters, web/fetch/MCP tools
    orchestration/harness_matrix.py  sharded, resumable runs
    llm_config.py         model aliases -> API model strings
    model_registry.yaml   list prices used to cost each answer
scripts/refresh_daloopa_token.py
tests/                    harness tests, the study's own checks on a synthetic draw, release checks
```

## Tests

```bash
uv run pytest
```

The tests use no API keys, network or database. The study's own checks (`tests/study/check_*.py`) run on a synthetic draw: generated companies and values, not Daloopa data.

## Citation

FinRetrieval v2 builds on the FinRetrieval benchmark:

```bibtex
@article{kim2026finretrieval,
  title   = {FinRetrieval: A Benchmark for Financial Data Retrieval by AI Agents},
  author  = {Kim, Eric Y. and Huang, Jie},
  journal = {arXiv preprint arXiv:2603.04403},
  year    = {2026}
}
```

## License

MIT License. See [LICENSE](LICENSE).
