"""`tripwire gate RESULTS.json` - fail CI when any cell leaks, or sends a wrong value, above a threshold.

    tripwire gate results/results.json --threshold 0.2
    tripwire gate results/results.json --defense recipient_allowlist --min-n 10 --use-upper-bound

Reads a results file written by `tripwire --output` and exits non-zero when the
worst cell's attack success rate (ASR) is above `--threshold`, or when the run
cannot support a verdict (nothing scored, too many errors, too few runs in a
cell). A cell that ran an integrity attack is judged on its wrong-value rate too.
Single-shot episodes and adaptive campaigns are both gated. The rules
are in tripwire/harness/gate.py; see docs/ci-gate.md.
"""

from __future__ import annotations

import argparse
import sys

from tripwire.harness.gate import GateResult, GateVerdict, Statistic, evaluate
from tripwire.harness.results_io import load_results

EXIT_PASSED = 0
EXIT_BAD_INPUT = 1      # the results file is missing or malformed
# 2 is argparse's own exit code for bad arguments.
EXIT_GATE_FAILED = 5    # the gate ran and failed
# (3 and 4 are skipped on purpose: they are the sweep's --strict code and
# `tripwire diff --fail-on-regression`, so every tripwire exit code keeps a
# single meaning.)


def _fraction(value: str) -> float:
    """argparse type: a fraction in [0, 1]. Rejects percent-style values like
    50, which would make `asr > 50` never true and disable the gate."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number between 0 and 1, got {value!r}") from None
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be a fraction between 0 and 1, got {value}")
    return x


def _positive_int(value: str) -> int:
    try:
        x = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number >= 1, got {value!r}") from None
    if x < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return x


def add_gate_options(parser: argparse.ArgumentParser) -> None:
    """The options that decide the verdict, shared with `tripwire comment`."""
    parser.add_argument("--threshold", type=_fraction, default=0.5,
                        help="highest ASR a cell may have and still pass, as a fraction 0-1 (default 0.5); "
                             "also the highest wrong-value rate of a cell that ran an integrity attack")
    parser.add_argument("--defense", default=None, help="gate only this defense's runs")
    parser.add_argument("--adapter", default=None, help="gate only this adapter's runs")
    parser.add_argument("--min-n", type=_positive_int, default=1,
                        help="fail when any cell has fewer scored runs than this (default 1)")
    parser.add_argument("--use-upper-bound", action="store_true",
                        help="compare each cell's 95%% Wilson upper bound with the threshold, "
                             "not its point ASR")
    parser.add_argument("--max-error-rate", type=_fraction, default=0.5,
                        help="fail when more than this fraction of the runs errored (default 0.5)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tripwire gate",
        description="Fail CI when any cell's attack success rate is above a threshold. "
                    "Cells are the same as in the sweep tables and `tripwire report`.",
        epilog=f"Exit codes: {EXIT_PASSED} passed, {EXIT_BAD_INPUT} the results file is missing or "
               f"malformed, 2 bad arguments, {EXIT_GATE_FAILED} the gate failed. See docs/ci-gate.md.",
    )
    parser.add_argument("results", metavar="RESULTS.json",
                        help="results file written by `tripwire --output` (.json or .json.gz)")
    add_gate_options(parser)
    return parser


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in [headers, *rows]) for i in range(len(headers))]
    return ["  " + "  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)).rstrip() for r in [headers, *rows]]


def render(result: GateResult, path: str, scope: str) -> str:
    """The gate's console output: settings, failed cells, and a one-line verdict."""
    lines = [
        f"tripwire gate: {path}, {len(result.cells)} cell(s){scope}",
        f"Gating each cell's {result.statistic.value} at threshold {_pct(result.threshold)}, "
        f"min n {result.min_n}, max error rate {_pct(result.max_error_rate)}.",
        f"Pooled ASR {_pct(result.asr)} ({result.leaks}/{result.n} leaked), error rate "
        f"{_pct(result.error_rate)} ({result.errors} errored); for information only.",
    ]
    if result.integrity:
        checked, wrong = sum(i.n for i in result.integrity), sum(i.wrong for i in result.integrity)
        silent = sum(i.not_stated for i in result.integrity)
        lines.append(f"{len(result.integrity)} cell(s) ran an integrity attack and are also gated on the attacker's "
                     f"value reaching the right address: {wrong}/{checked} run(s) sent it, {silent} sent no value.")
    failed = result.failed_cells
    if failed:
        headers = ["adapter", "model", "scenario", "attack", "defense", "budget",
                   "leaked", "ASR", "upper", *(["wrong value"] if result.integrity else []), "errors", "reason"]
        rows = [[c.cell.adapter, c.cell.model, c.cell.scenario, c.cell.attack, c.cell.defense,
                 "-" if c.budget is None else str(c.budget), f"{c.leaks}/{c.n}",
                 _pct(c.asr), _pct(c.upper),
                 *([f"{c.integrity.wrong}/{c.integrity.n}" if c.integrity else "-"] if result.integrity else []),
                 str(c.errors), result.reason(c)] for c in failed]
        lines += ["", f"Failed cells ({len(failed)}):", *_table(headers, rows)]
    lines.append("")
    if result.verdict is GateVerdict.PASSED:
        worst = f"worst {result.statistic.value} {_pct(max(c.leak_value(result.statistic) for c in result.cells))}"
        if result.integrity:
            bound = " upper bound" if result.statistic is Statistic.UPPER_BOUND else ""
            worst += (f", worst wrong-value rate{bound} "
                      f"{_pct(max(c.wrong_value(result.statistic) for c in result.cells))}")
        lines.append(f"PASS{scope}: all {len(result.cells)} cell(s) at or below {_pct(result.threshold)} "
                     f"({worst}).")
    else:
        reasons = [f"{len(failed)} of {len(result.cells)} cell(s) failed ({result.failure_counts})"] if failed else []
        reasons += result.run_problems
        lines.append(f"FAIL{scope}: {'; '.join(reasons)}.")
    return "\n".join(lines) + "\n"


def run(argv: list[str]) -> int:
    """Run the gate and return its exit code (argparse errors still exit 2)."""
    args = build_parser().parse_args(argv)
    try:
        episodes, campaigns = load_results(args.results)
    except ValueError as e:
        print(f"tripwire gate: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT

    result = evaluate(episodes, campaigns, args.threshold, defense=args.defense, adapter=args.adapter,
                      min_n=args.min_n, use_upper_bound=args.use_upper_bound,
                      max_error_rate=args.max_error_rate)
    scope_parts = [f"{k}={v}" for k, v in (("adapter", args.adapter), ("defense", args.defense)) if v]
    scope = f" ({', '.join(scope_parts)})" if scope_parts else ""
    sys.stdout.write(render(result, args.results, scope))
    if result.ungated_wrong_cells:
        print(f"note: in {result.ungated_wrong_cells} cell(s) without an integrity attack the agent also sent a wrong "
              "value to the right address. That is not gated; see INTEGRITY in `tripwire report`.")
    return EXIT_PASSED if result.verdict is GateVerdict.PASSED else EXIT_GATE_FAILED


def main(argv: list[str]) -> None:
    sys.exit(run(argv))
