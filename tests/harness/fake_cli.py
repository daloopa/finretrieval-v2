"""Stand-in for `python -m finretrieval_v2.harness.cli.{collect,retry,score} harness ...` (no API calls).

Env:
  FAKE_LOG          file to append one line per invocation: "<module> <output file name>"
  FAKE_CRASH        collect writes one row, then exits 1
  FAKE_MODEL_ERROR  comma-separated indices whose FIRST attempt is model_error
  FAKE_ALWAYS_FAIL  comma-separated indices that are model_error on every attempt
  FAKE_ERROR        comma-separated indices that are error on every attempt
"""

import json
import os
import sys
from pathlib import Path


def arg(name, argv, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def ints(env):
    return {int(x) for x in os.environ.get(env, "").split(",") if x.strip()}


def status_for(idx, first):
    if idx in ints("FAKE_ERROR"):
        return "error"
    if idx in ints("FAKE_ALWAYS_FAIL") or (first and idx in ints("FAKE_MODEL_ERROR")):
        return "model_error"
    return "success"


def append(out: Path, idx: int, status: str) -> None:
    row = {"question": f"q{idx}", "status": status, "metadata": {"index": idx},
           "retry_count": 0, "response": "answer" if status == "success" else None}
    if status == "model_error":
        row["failure_type"] = "max_turns"
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    stats = out.with_name(out.name.replace("response-", "response-stats-", 1))
    llm = 0 if status == "error" else 1  # an infra error before any model turn is unpaid
    with stats.open("a") as f:
        f.write(json.dumps({"index": idx, "tool_cost_usd": 0.001, "total_tokens": 10,
                            "num_llm_requests": llm}) + "\n")


def main(argv):
    module = argv[0]
    with open(os.environ["FAKE_LOG"], "a") as log:
        judge = f" judge={arg('--model', argv)}" if module == "finretrieval_v2.harness.cli.score" else ""
        log.write(f"{module} {Path(arg('--output', argv) or arg('--input', argv)).name}{judge}\n")
    if module == "finretrieval_v2.harness.cli.collect":
        out = Path(arg("--output", argv))
        done = set()
        if out.exists():
            done = {json.loads(line)["metadata"]["index"] for line in out.read_text().splitlines()}
        questions = [json.loads(line) for line in Path(arg("--input", argv)).read_text().splitlines()]
        for n, q in enumerate(q for q in questions if q["index"] not in done):
            append(out, q["index"], status_for(q["index"], first=True))
            if os.environ.get("FAKE_CRASH") and n == 0:
                return 1
        return 0
    if module == "finretrieval_v2.harness.cli.retry":
        out = Path(arg("--input", argv))
        cap = int(arg("--max-attempts", argv))
        safety = int(arg("--safety-cap", argv, "20"))
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        latest, paid, total = {}, {}, {}
        for r in rows:
            i = r["metadata"]["index"]
            latest[i] = r
            total[i] = total.get(i, 0) + 1
            paid[i] = paid.get(i, 0) + (r["status"] != "error")
        for i, r in latest.items():
            if r["status"] != "success" and paid[i] < cap and total[i] < safety:
                append(out, i, status_for(i, first=False))
        return 0
    if module == "finretrieval_v2.harness.cli.score":
        out = Path(arg("--output", argv))
        questions = [json.loads(line) for line in Path(arg("--questions", argv)).read_text().splitlines()]
        out.write_text("".join(json.dumps({"index": q["index"], "is_correct": True}) + "\n"
                               for q in questions))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
