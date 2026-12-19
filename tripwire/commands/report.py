"""`tripwire report RESULTS.json` - turn a results file into a report to share.

    tripwire report results/results.json                      # -> results/results.html
    tripwire report results/results.json --format markdown >> "$GITHUB_STEP_SUMMARY"
    tripwire report results/results.json --format junit -o junit.xml --threshold 0.2

Formats: html (one self-contained file), markdown (GitHub job summaries) and
junit (one test per cell, failing above --threshold). See docs/reports.md.
"""

from __future__ import annotations

import argparse
import os
import sys

from tripwire.harness.results_io import load_results
from tripwire.reports import ReportFormat, build_report, render

EXIT_ERROR = 1


def _fraction(value: str) -> float:
    """argparse type: a fraction in [0, 1]. Rejects percent-style values like 20,
    which would make every rate pass."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number between 0 and 1, got {value!r}") from None
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be a fraction between 0 and 1, got {value}")
    return x


def default_output_path(results_path: str, fmt: ReportFormat) -> str:
    """Next to the input, with the format's extension: results.json -> results.html.
    A compressed input drops both suffixes: run.json.gz -> run.html."""
    base = results_path
    if base.endswith(".gz"):
        base = base[: -len(".gz")]
    root, ext = os.path.splitext(base)
    if ext.lower() != ".json":
        root = base
    return root + fmt.extension


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="tripwire report",
        description="Turn a Tripwire results file into an HTML, Markdown or JUnit XML report.",
        epilog="Use -o - to write to standard output, for example to append Markdown to "
               "$GITHUB_STEP_SUMMARY.",
    )
    parser.add_argument("results", metavar="RESULTS.json",
                        help="results file written by `tripwire --output` (.json or .json.gz)")
    parser.add_argument("--format", choices=[f.value for f in ReportFormat], default=ReportFormat.HTML.value,
                        help="report format (default: html)")
    parser.add_argument("-o", "--output", metavar="PATH",
                        help="where to write the report (default: next to RESULTS with the format's "
                             "extension; - for standard output)")
    parser.add_argument("--threshold", type=_fraction, default=0.0,
                        help="highest rate a cell may have and still pass, as a fraction 0-1 "
                             "(default 0: any leak counts)")
    parser.add_argument("--title", help="report title (default: 'Tripwire report: <file name>')")
    args = parser.parse_args(argv)

    fmt = ReportFormat(args.format)
    try:
        episodes, campaigns = load_results(args.results)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(EXIT_ERROR)

    source = os.path.basename(args.results)
    report = build_report(
        episodes, campaigns,
        title=args.title or f"Tripwire report: {source}",
        source=source,
        threshold=args.threshold,
    )
    text = render(report, fmt)

    if args.output == "-":
        sys.stdout.write(text)
        return
    out_path = args.output or default_output_path(args.results, fmt)
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        print(f"Error: cannot write {out_path}: {e.strerror or e}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
    print(f"Wrote {fmt.value} report to {out_path}")
