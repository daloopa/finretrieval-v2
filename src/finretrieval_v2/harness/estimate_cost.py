"""Per-question cost: model cost plus tool cost over every paid attempt.

The functions below are copied unchanged from the harness (its cost estimator's `question_cost`
and `attempt_costs`, and its leaderboard's `_tokens` and `_compute_cost`), so a
question's cost here is exactly what the harness reports. Model cost is the provider-reported
cost when present (OpenRouter); otherwise tokens x the list prices in model_registry.yaml, with
cache reads and writes at their cache rates.
"""

import warnings

import pandas as pd

from .pricing.registry import ModelMeta


def _tokens(row: pd.Series, column: str) -> int:
    """Token count from an optional column (missing/null -> 0)."""
    value = row.get(column)
    return 0 if value is None or pd.isna(value) else value


def _compute_cost(
    row: pd.Series, registry: dict[str, ModelMeta], warned: set[str] | None = None
) -> float | None:
    """Compute estimated cost for a single metrics row.

    Provider-reported cost wins (native Claude, OpenRouter). Otherwise registry pricing:
    tokens_input is uncached input only, and harness rows add disjoint cache-read
    (tokens_cached_input) and cache-write (tokens_cache_write) buckets priced at the
    model's cache rates, falling back to the input rate when a cache price is missing
    (conservatively overstated -- warned once per model via `warned`). Native rows have
    no cache columns, so their cost is input + output exactly as before.
    """
    if pd.notna(row.get("cost_usd")):
        return row["cost_usd"]

    # Fall back to registry pricing (requires both pricing and token data)
    model = row.get("model")
    if model and model in registry:
        meta = registry[model]
        if (meta.input_price_per_mtok is not None
                and meta.output_price_per_mtok is not None
                and pd.notna(row.get("tokens_input"))
                and pd.notna(row.get("tokens_output"))):
            cached = _tokens(row, "tokens_cached_input")
            writes = _tokens(row, "tokens_cache_write")
            if cached > 0 and meta.cache_read_price_per_mtok is None:
                if warned is None or model not in warned:
                    warnings.warn(
                        f"Model '{model}' has cached input tokens but no "
                        "cache_read_price_per_mtok in the registry; pricing them at the "
                        "input rate (cost overstated)",
                        stacklevel=2,
                    )
                    if warned is not None:
                        warned.add(model)
            read_price = meta.cache_read_price_per_mtok
            write_price = meta.cache_write_price_per_mtok
            input_cost = row["tokens_input"] * meta.input_price_per_mtok / 1_000_000
            cached_cost = cached * (
                read_price if read_price is not None else meta.input_price_per_mtok
            ) / 1_000_000
            write_cost = writes * (
                write_price if write_price is not None else meta.input_price_per_mtok
            ) / 1_000_000
            output_cost = row["tokens_output"] * meta.output_price_per_mtok / 1_000_000
            return input_cost + cached_cost + write_cost + output_cost

    return None


def question_cost(
    stat: dict, model: str, registry: dict[str, ModelMeta]
) -> tuple[float | None, float, str]:
    """(model cost, tool cost, basis) for one stats row; basis is 'api' or 'tokens'."""
    harness = stat.get("harness") or {}
    row = pd.Series({
        "model": model,
        "cost_usd": stat.get("cost_usd"),
        "tokens_input": stat.get("input_tokens"),
        "tokens_output": stat.get("output_tokens"),
        "tokens_cached_input": harness.get("cached_input_tokens"),
        "tokens_cache_write": harness.get("cache_write_input_tokens"),
    })
    basis = "api" if stat.get("cost_usd") is not None else "tokens"
    return _compute_cost(row, registry), float(stat.get("tool_cost_usd") or 0.0), basis


def attempt_costs(
    rows: list[dict], model: str, registry: dict[str, ModelMeta]
) -> dict[int, tuple[float | None, float, str]]:
    """Per index: (model + tool cost over EVERY paid attempt, tool cost, basis).

    Every stats row for the index counts (retry passes append rows), plus the harness's
    in-collector attempts recorded in harness.prior_attempts. None if any attempt can't be
    priced.
    """
    out: dict[int, tuple[float | None, float, str]] = {}
    for row in rows:
        idx = row.get("index", (row.get("metadata") or {}).get("index"))
        attempts = [row] + [
            {
                "input_tokens": p.get("input_tokens"),
                "output_tokens": p.get("output_tokens"),
                "cost_usd": p.get("cost_usd"),
                "tool_cost_usd": p.get("tool_cost_usd"),
                "harness": {
                    "cached_input_tokens": p.get("cached_input_tokens"),
                    "cache_write_input_tokens": p.get("cache_write_input_tokens"),
                },
            }
            for p in (row.get("harness") or {}).get("prior_attempts") or []
        ]
        total, tool, basis = out.get(idx, (0.0, 0.0, "api"))
        for attempt in attempts:
            model_cost, tool_cost, attempt_basis = question_cost(attempt, model, registry)
            tool += tool_cost
            if attempt_basis == "tokens":
                basis = "tokens"
            total = None if total is None or model_cost is None else total + model_cost + tool_cost
        out[idx] = (total, tool, basis)
    return out
