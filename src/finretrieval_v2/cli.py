"""finretrieval-v2: one command for each step of the FinRetrieval v2 pipeline.

    finretrieval-v2 settings                  validate study_settings.toml and print its hashes
    finretrieval-v2 keys     <command> ...    answer keys: build, sample, freeze, verify, fix (build_keys.py)
    finretrieval-v2 harness  <command> ...    export, command, collect, score, mcp-snapshot (harness_v2.py)
    finretrieval-v2 matrix   <command> ...    the harness orchestrator: run, status, merge
    finretrieval-v2 judge    ...              same as `harness score`: judge every answer (judge_v2.py)
    finretrieval-v2 review   <command> ...    failure review: extract, collect, apply (review_v2.py)
    finretrieval-v2 stats    ...              the reported statistics (report_stats.py)
    finretrieval-v2 from-dataset ...          rebuild the stats inputs from the Hugging Face dataset

Run `finretrieval-v2 <step> --help` for a step's options.
"""
from __future__ import annotations

import sys


def _settings(argv):
    from . import settings
    return settings.main(argv)


def _keys(argv):
    from . import build_keys
    return build_keys.main(argv)


def _harness(argv):
    from . import harness_v2
    return harness_v2.main(argv)


def _judge(argv):
    from . import harness_v2
    return harness_v2.main(["score", *argv])


def _matrix(argv):
    from .harness.orchestration import harness_matrix
    return harness_matrix.main(argv)


def _review(argv):
    from . import review_v2
    return review_v2.main(argv)


def _from_dataset(argv):
    from . import from_dataset
    return from_dataset.main(argv)


def _stats(argv):
    from . import report_stats
    return report_stats.main(argv)


STEPS = {"settings": _settings, "keys": _keys, "harness": _harness, "matrix": _matrix,
         "judge": _judge, "review": _review, "stats": _stats,
         "from-dataset": _from_dataset}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in STEPS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    step, rest = argv[0], argv[1:]
    sys.argv = [f"finretrieval-v2 {step}", *rest]       # step help shows the right program name
    return STEPS[step](rest) or 0


if __name__ == "__main__":
    sys.exit(main())
