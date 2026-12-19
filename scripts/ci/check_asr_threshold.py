"""CI gate - kept for existing users; use `tripwire gate RESULTS.json` instead.

The gate now ships in the package as `tripwire gate` (tripwire/commands/gate.py,
rules in tripwire/harness/gate.py), so `pip install tripwire-eval` users no
longer need to copy this file. This wrapper keeps the old interface working:

    python scripts/ci/check_asr_threshold.py --results results/results.json --threshold 0.5

It takes `--results PATH` (default results/results.json) instead of the
positional file, passes every other option through unchanged, and keeps the
old exit codes: 0 pass, 1 for any failure (a failed gate or a bad results
file). `tripwire gate` itself exits 5 for a failed gate and 1 for bad input.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from tripwire.commands import gate
except ModuleNotFoundError:  # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tripwire.commands import gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--results", default="results/results.json")
    known, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    code = gate.run([known.results, *rest])
    return 0 if code == gate.EXIT_PASSED else 1


if __name__ == "__main__":
    sys.exit(main())
