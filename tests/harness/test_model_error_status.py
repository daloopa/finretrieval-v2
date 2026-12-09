"""model_error status: a completed row (not an infrastructure failure), retried until the cap."""

import asyncio
import json

from finretrieval_v2.harness.collection.cli_helpers import CollectionStats
from finretrieval_v2.harness.collection.io import filter_responses_by_status, read_completed_indices
from finretrieval_v2.harness.collection.types import CollectionResponse
from finretrieval_v2.harness.collection.workflows import collect_responses_workflow


def _row(index: int, status: str) -> dict:
    return {"question": "q", "status": status, "metadata": {"index": index}}


def _response(status: str, metadata: dict) -> CollectionResponse:
    if status == "success":
        return CollectionResponse.create_success("q", "answer", 1.0, metadata=metadata)
    if status == "model_error":
        return CollectionResponse.create_model_error(
            "q", "Model failure: max_turns", "max_turns", 1.0, metadata=metadata
        )
    return CollectionResponse.create_error("q", "boom", 1.0, metadata=metadata)


class ScriptedCollector:
    """Returns a scripted status per question."""

    def __init__(self, statuses: list[str]):
        self.statuses = list(statuses)
        self.calls = 0

    async def collect(self, request):
        self.calls += 1
        return _response(self.statuses.pop(0), request.metadata), None

    async def apply_inter_request_delay(self):
        return None


def _run(statuses: list[str], tmp_path) -> tuple[ScriptedCollector, CollectionStats]:
    collector = ScriptedCollector(statuses)
    items = [{"question": f"q{i}", "index": i} for i in range(len(statuses))]
    stats = asyncio.run(
        collect_responses_workflow(
            collector,
            items,
            tmp_path / "out.jsonl",
            extract_metadata=lambda item: {"index": item["index"]},
        )
    )
    return collector, stats


def test_create_model_error_fields():
    resp = CollectionResponse.create_model_error(
        "q", "Model failure: refusal", "refusal", 2.0, metadata={"index": 3}
    )
    assert resp.status == "model_error"
    assert resp.response is None
    assert resp.failure_type == "refusal"
    assert resp.error_message == "Model failure: refusal"


def test_model_error_resets_consecutive_failure_counter(tmp_path):
    collector, stats = _run(["error", "model_error", "error", "success"], tmp_path)
    assert collector.calls == 4
    assert (stats.successful, stats.failed, stats.model_errors) == (1, 2, 1)


def test_two_consecutive_infra_failures_still_stop(tmp_path):
    collector, _ = _run(["error", "error", "success"], tmp_path)
    assert collector.calls == 2


def test_consecutive_model_errors_do_not_stop(tmp_path):
    collector, stats = _run(["model_error", "model_error", "model_error"], tmp_path)
    assert collector.calls == 3
    assert stats.model_errors == 3
    assert stats.failed == 0


def test_filter_selects_model_error_rows_for_retry():
    rows = [_row(1, "error"), _row(2, "model_error"), _row(3, "timeout"), _row(4, "success")]
    assert [r["metadata"]["index"] for r in filter_responses_by_status(rows, "all")] == [1, 2, 3]
    assert [r["metadata"]["index"] for r in filter_responses_by_status(rows, "model_error")] == [2]
    assert [r["metadata"]["index"] for r in filter_responses_by_status(rows, indices={2})] == [2]


def test_read_completed_indices_counts_model_error(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [_row(1, "success"), _row(2, "model_error")]))
    assert read_completed_indices(path) == {1, 2}


def test_stats_increment_model_error():
    stats = CollectionStats()
    for status in ("success", "model_error", "error", "timeout"):
        stats.increment(status)
    assert (stats.successful, stats.model_errors, stats.failed, stats.timeouts) == (1, 1, 1, 1)
