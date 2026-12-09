"""collect_responses_concurrent stops scheduling after a fatal tool-backend error."""

import asyncio
import json

import pytest

from finretrieval_v2.harness.collection.errors import FATAL_TOOL_ERROR_MARKERS, is_fatal_tool_error
from finretrieval_v2.harness.collection.types import CollectionResponse
from finretrieval_v2.harness.collection.workflows import collect_responses_concurrent


class FakeCollector:
    """The `fatal_call`-th question to START fails at once with `message`; others take `delay`.

    Keyed on start order, not index: the workflow doesn't start tasks in input order.
    """

    def __init__(self, fatal_call: int, message: str, delay: float = 0.05):
        self.fatal_call = fatal_call
        self.message = message
        self.delay = delay
        self.started: list[int] = []
        self.fatal_index: int | None = None

    async def collect(self, request):
        index = request.metadata["index"]
        self.started.append(index)
        if len(self.started) == self.fatal_call:
            self.fatal_index = index
            return CollectionResponse.create_error(
                request.question, f"Error during collection: {self.message}", 0.1,
                metadata=request.metadata,
            ), None
        await asyncio.sleep(self.delay)
        return CollectionResponse.create_success(
            request.question, "answer", 0.1, metadata=request.metadata
        ), None


def _run(collector, tmp_path, n=20, concurrency=2):
    items = [{"question": f"q{i}", "index": i} for i in range(n)]
    out = tmp_path / "out.jsonl"
    stats = asyncio.run(collect_responses_concurrent(
        collector, items, out, extract_metadata=lambda item: {"index": item["index"]},
        concurrency=concurrency,
    ))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    return stats, rows


@pytest.mark.parametrize("message", [
    "tavily_fatal: HTTP 432: plan limit",
    "openai_search_fatal: HTTP 401: bad key",
])
def test_fatal_backend_error_stops_new_questions(message, tmp_path, capsys):
    collector = FakeCollector(fatal_call=2, message=message)

    stats, rows = _run(collector, tmp_path, concurrency=2)

    # The fatal question was the 2nd to start and failed at once: the 1st was in flight,
    # nothing new was admitted after it
    assert len(collector.started) == 2
    assert len(rows) == 2  # every started question wrote its row
    assert collector.fatal_index in {r["metadata"]["index"] for r in rows}
    assert stats.failed == 1 and stats.successful == 1
    out = capsys.readouterr().out
    assert "Stopped scheduling" in out and message.split(":")[0] in out


def test_in_flight_questions_finish_after_the_fatal_error(tmp_path):
    collector = FakeCollector(fatal_call=4, message="tavily_fatal: HTTP 401")

    stats, rows = _run(collector, tmp_path, concurrency=4)

    # Calls 1-3 were in flight when call 4 failed: they finish and write rows
    assert len(collector.started) == 4
    assert set(collector.started) == {r["metadata"]["index"] for r in rows}
    assert (stats.successful, stats.failed) == (3, 1)


def test_ordinary_errors_do_not_trip_the_breaker(tmp_path, capsys):
    collector = FakeCollector(fatal_call=2, message="provider_error: upstream 502", delay=0.001)

    stats, rows = _run(collector, tmp_path)

    assert len(rows) == 20
    assert "Stopped scheduling" not in capsys.readouterr().out


def test_fatal_markers_match_the_harness_messages():
    assert FATAL_TOOL_ERROR_MARKERS == ("tavily_fatal:", "openai_search_fatal:")
    assert is_fatal_tool_error("Error during collection: openai_search_fatal: HTTP 400: x")
    assert not is_fatal_tool_error("Error during collection: mcp_unavailable: x")
    assert not is_fatal_tool_error(None)
