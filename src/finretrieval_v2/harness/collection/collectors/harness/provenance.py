"""Guard against re-running `retry harness` / `collect harness --resume` with a
different arm, model, search backend or search depth than the file was originally collected with.
"""

import json
from pathlib import Path


def check_harness_file_matches(
    stats_path: Path,
    alias: str,
    arm: str,
    search_backend: str = "tavily",
    search_model: str | None = None,
    search_depth: str = "deep",
) -> None:
    """Raise if the last harness row in `stats_path` was collected with a different
    arm/model/search backend (and, for the openai backend, a different search model or
    search depth).

    Rows written before search backends existed have no `search_backend` and count as
    "tavily" (the only backend then); openai rows written before search depths existed have
    no `search_depth` and count as "deep". Depth is ignored for tavily.

    No-op if the file doesn't exist or has no rows with a `harness` dict (e.g. a brand-new
    file, or one written before the harness existed). Only the LAST harness row is checked,
    matching how `load_stats()` dedupes stats by index and keeps the latest retry. A line
    that fails to decode as JSON (e.g. a partial line left by a crash mid-write) is skipped
    rather than raised, so it doesn't block --resume/retry.
    """
    if not stats_path.exists():
        return

    last_harness: dict | None = None
    with stats_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A crash mid-write can leave a partial JSON line as the last line of the
                # file; skip it rather than blocking --resume/retry on it.
                continue
            harness = row.get("harness")
            if harness:
                last_harness = harness

    if last_harness is None:
        return

    file_arm = last_harness.get("arm")
    file_alias = last_harness.get("model_alias")
    file_backend = last_harness.get("search_backend") or "tavily"
    file_search_model = last_harness.get("search_model") if file_backend == "openai" else None
    passed_search_model = search_model if search_backend == "openai" else None
    file_depth = (last_harness.get("search_depth") or "deep") if file_backend == "openai" else None
    passed_depth = search_depth if search_backend == "openai" else None

    if (
        file_arm != arm
        or file_alias != alias
        or file_backend != search_backend
        or file_search_model != passed_search_model
        or file_depth != passed_depth
    ):
        def describe(
            a: str | None, m: str | None, b: str, sm: str | None, d: str | None
        ) -> str:
            text = f"arm={a} model={m} search_backend={b}"
            return text + (f" search_model={sm} search_depth={d}" if b == "openai" else "")

        raise ValueError(
            f"file was collected with "
            f"{describe(file_arm, file_alias, file_backend, file_search_model, file_depth)}; "
            f"you passed "
            f"{describe(arm, alias, search_backend, passed_search_model, passed_depth)} "
            "(use --no-mcp / --model / --search-backend / --search-model / --search-depth ...)"
        )
