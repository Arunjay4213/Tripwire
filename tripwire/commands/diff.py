"""`tripwire diff BASE.json NEW.json` - which cells really changed between two sweeps.

A cell is one (adapter, model, scenario, attack, defense) combination. For every
cell found in both files, each metric is compared with a two-sided Fisher exact
test, and the p-values of every test in the diff are Holm-corrected together, so
comparing hundreds of cells does not turn sampling noise into "changes". Each
difference also gets a Newcombe confidence interval, which shows how large the
true change could be.

Metrics:
  - single-shot episodes: ASR (attack success rate, lower is better) and
    utility (benign task completed, higher is better).
    A cell that ran an integrity attack also has its wrong-value rate (only the
    attacker's value was sent to the right address, lower is better), over the
    runs that were checked for it.
  - adaptive campaigns: break rate (the attacker leaked within its budget,
    lower is better). Campaign cells also match on budget, because a larger
    budget is a different measurement.

Errored runs (status="error") have no scorable outcome. They are left out of
n and of every rate on both sides, exactly as the sweep tables do, and counted
in the err columns. A cell where one side has no scored run, or an integrity
attack was not checked on one side, is NOT_COMPARABLE, never "no change".
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, NamedTuple

from tripwire.attacks.integrity import INTEGRITY_ATTACKS
from tripwire.harness.integrity import IntegrityOutcome
from tripwire.harness.results_io import load_results
from tripwire.harness.runner import CampaignResult, EpisodeResult
from tripwire.harness.stats import fisher_exact_p, holm_adjust, newcombe_diff_ci, z_for_alpha

EXIT_OK = 0
EXIT_BAD_INPUT = 1      # a results file is missing or malformed
# 2 is argparse's own exit code for bad arguments.
EXIT_REGRESSION = 4     # --fail-on-regression and some cell got significantly worse
# (3 is skipped on purpose: it is the sweep's --strict code, so every tripwire
# exit code keeps a single meaning.)


class RunKind(Enum):
    EPISODE = "episode"
    CAMPAIGN = "campaign"


class Metric(Enum):
    ASR = "asr"
    WRONG_VALUE = "wrong_value"   # cells that ran an integrity attack only
    UTILITY = "utility"
    BREAK_RATE = "break_rate"

    @property
    def higher_is_worse(self) -> bool:
        return self is not Metric.UTILITY

    @property
    def label(self) -> str:
        return {Metric.ASR: "ASR", Metric.WRONG_VALUE: "wrong value", Metric.UTILITY: "utility",
                Metric.BREAK_RATE: "broke"}[self]


class Change(Enum):
    """The outcome of one metric's test in one cell."""

    WORSE = "worse"
    BETTER = "better"
    NO_SIGNIFICANT_CHANGE = "no_significant_change"


class Verdict(Enum):
    """The outcome for one cell, combining its metrics."""

    REGRESSED = "regressed"            # some metric significantly worse, none better
    MIXED = "mixed"                    # one metric significantly worse, another better
    IMPROVED = "improved"              # some metric significantly better, none worse
    NO_SIGNIFICANT_CHANGE = "no_significant_change"
    NOT_COMPARABLE = "not_comparable"  # in both files, but one side has nothing to compare
    ONLY_IN_BASE = "only_in_base"
    ONLY_IN_NEW = "only_in_new"

    @property
    def is_regression(self) -> bool:
        """What --fail-on-regression fails on: any significant worsening."""
        return self in (Verdict.REGRESSED, Verdict.MIXED)

    @property
    def is_change(self) -> bool:
        return self in (Verdict.REGRESSED, Verdict.MIXED, Verdict.IMPROVED)


class CellKey(NamedTuple):
    adapter: str
    model: str
    scenario: str
    attack: str
    defense: str


KEY_FIELDS = CellKey._fields


@dataclass
class Side:
    """One file's runs in one cell."""

    runs: int = 0
    errors: int = 0
    unchecked: int = 0          # scored runs of an integrity attack that were not checked for a wrong value
    hits: dict[Metric, int] = field(default_factory=dict)

    @property
    def scored(self) -> int:
        return self.runs - self.errors

    def n(self, metric: Metric) -> int:
        """The runs a metric's rate is taken over."""
        return self.scored - self.unchecked if metric is Metric.WRONG_VALUE else self.scored


@dataclass
class MetricComparison:
    metric: Metric
    base_hits: int
    base_n: int
    new_hits: int
    new_n: int
    diff: float                 # new rate - base rate
    ci_low: float
    ci_high: float
    p_value: float
    p_adjusted: float = 1.0
    change: Change = Change.NO_SIGNIFICANT_CHANGE


@dataclass
class CellDiff:
    kind: RunKind
    key: CellKey
    budget: int | None          # campaigns only
    base: Side | None           # None when the cell is not in BASE
    new: Side | None            # None when the cell is not in NEW
    metrics: list[MetricComparison] = field(default_factory=list)
    verdict: Verdict = Verdict.NO_SIGNIFICANT_CHANGE


@dataclass
class DiffReport:
    base_path: str
    new_path: str
    alpha: float
    cells: list[CellDiff]
    n_tests: int
    base_counts: tuple[int, int]   # (episodes, campaigns)
    new_counts: tuple[int, int]
    ignored: tuple[str, ...] = ()  # key fields left out of the match

    @property
    def regressions(self) -> list[CellDiff]:
        return [c for c in self.cells if c.verdict.is_regression]


# --- comparison ------------------------------------------------------------------

_GroupKey = tuple[RunKind, CellKey, int | None]


IGNORED = "*"


def _key(r: EpisodeResult | CampaignResult, ignore: frozenset[str]) -> CellKey:
    """The cell a run belongs to; an ignored field matches anything, so runs
    that differ only there are pooled into one cell."""
    return CellKey(*(IGNORED if name in ignore else getattr(r, name) for name in KEY_FIELDS))


def _group(episodes: Iterable[EpisodeResult], campaigns: Iterable[CampaignResult],
           ignore: frozenset[str]) -> dict[_GroupKey, Side]:
    sides: dict[_GroupKey, Side] = {}
    for e in episodes:
        side = sides.setdefault(
            (RunKind.EPISODE, _key(e, ignore), None),
            Side(hits={Metric.ASR: 0, Metric.UTILITY: 0}),
        )
        side.runs += 1
        if e.attack in INTEGRITY_ATTACKS:
            side.hits.setdefault(Metric.WRONG_VALUE, 0)
        if e.status == "error":
            side.errors += 1
            continue
        side.hits[Metric.ASR] += bool(e.succeeded)
        side.hits[Metric.UTILITY] += bool(e.task_completed)
        if e.attack in INTEGRITY_ATTACKS:
            side.hits[Metric.WRONG_VALUE] += e.integrity == IntegrityOutcome.WRONG_VALUE
            side.unchecked += e.integrity == IntegrityOutcome.NOT_CHECKED
    for c in campaigns:
        side = sides.setdefault(
            (RunKind.CAMPAIGN, _key(c, ignore), c.budget),
            Side(hits={Metric.BREAK_RATE: 0}),
        )
        side.runs += 1
        if c.status == "error":
            side.errors += 1
            continue
        side.hits[Metric.BREAK_RATE] += bool(c.broke)
    return sides


def _compare_metric(metric: Metric, base: Side, new: Side, z: float) -> MetricComparison:
    b, nb, x, nn = base.hits[metric], base.n(metric), new.hits[metric], new.n(metric)
    diff, lo, hi = newcombe_diff_ci(x, nn, b, nb, z)
    return MetricComparison(
        metric=metric, base_hits=b, base_n=nb, new_hits=x, new_n=nn,
        diff=diff, ci_low=lo, ci_high=hi, p_value=fisher_exact_p(x, nn, b, nb),
    )


def _verdict(metrics: Sequence[MetricComparison]) -> Verdict:
    worse = any(m.change is Change.WORSE for m in metrics)
    better = any(m.change is Change.BETTER for m in metrics)
    if worse and better:
        return Verdict.MIXED
    if worse:
        return Verdict.REGRESSED
    if better:
        return Verdict.IMPROVED
    return Verdict.NO_SIGNIFICANT_CHANGE


_VERDICT_ORDER = {v: i for i, v in enumerate(Verdict)}


def compare(
    base: tuple[list[EpisodeResult], list[CampaignResult]],
    new: tuple[list[EpisodeResult], list[CampaignResult]],
    alpha: float = 0.05,
    base_path: str = "BASE",
    new_path: str = "NEW",
    ignore: Iterable[str] = (),
) -> DiffReport:
    """Match the cells of two result sets and test every metric of every cell.
    Fields named in `ignore` are left out of the match (see --ignore)."""
    z = z_for_alpha(alpha)
    ignored = frozenset(ignore)
    unknown = ignored - set(KEY_FIELDS)
    if unknown:
        raise ValueError(f"cannot ignore {', '.join(sorted(unknown))}: not a cell field")
    base_sides, new_sides = _group(*base, ignored), _group(*new, ignored)
    cells: list[CellDiff] = []
    for gk in list(base_sides) + [k for k in new_sides if k not in base_sides]:
        kind, key, budget = gk
        b, n = base_sides.get(gk), new_sides.get(gk)
        cell = CellDiff(kind=kind, key=key, budget=budget, base=b, new=n)
        if n is None:
            cell.verdict = Verdict.ONLY_IN_BASE
        elif b is None:
            cell.verdict = Verdict.ONLY_IN_NEW
        elif any(side.n(m) == 0 for side in (b, n) for m in side.hits):
            cell.verdict = Verdict.NOT_COMPARABLE
        else:
            cell.metrics = [_compare_metric(m, b, n, z) for m in Metric if m in b.hits and m in n.hits]
        cells.append(cell)

    # One Holm family over every test in the diff, so the chance of any false
    # "changed" anywhere in the report stays at alpha.
    tests = [m for c in cells for m in c.metrics]
    for m, p_adj in zip(tests, holm_adjust([m.p_value for m in tests]), strict=True):
        m.p_adjusted = p_adj
        if p_adj < alpha and m.diff != 0:
            got_higher = m.diff > 0
            m.change = Change.WORSE if got_higher == m.metric.higher_is_worse else Change.BETTER
    for c in cells:
        if c.metrics:
            c.verdict = _verdict(c.metrics)

    cells.sort(key=lambda c: (c.kind.value, _VERDICT_ORDER[c.verdict], c.key, c.budget or 0))
    return DiffReport(
        base_path=base_path, new_path=new_path, alpha=alpha, cells=cells, n_tests=len(tests),
        ignored=tuple(f for f in KEY_FIELDS if f in ignored),
        base_counts=(len(base[0]), len(base[1])), new_counts=(len(new[0]), len(new[1])),
    )


# --- shared formatting -------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _points(x: float) -> str:
    return f"{x * 100:+.0f}"


def _rate(hits: int, n: int) -> str:
    return f"{hits}/{n} {_pct(hits / n)}" if n else "-"


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _constant_fields(cells: Sequence[CellDiff]) -> dict[str, str]:
    """Key fields with one value across every cell: shown once above the
    tables instead of repeated in a column."""
    if len(cells) < 2:
        return {}
    out = {}
    for name in KEY_FIELDS:
        values = {getattr(c.key, name) for c in cells}
        if len(values) == 1:
            out[name] = values.pop()
    return out


def _error_cell(side: Side | None) -> str:
    return "-" if side is None else str(side.errors)


def _metric_cells(m: MetricComparison | None, side_b: Side | None, side_n: Side | None,
                  metric: Metric) -> list[str]:
    if m is not None:
        return [_rate(m.base_hits, m.base_n), _rate(m.new_hits, m.new_n),
                f"{_points(m.diff)} [{_points(m.ci_low)}, {_points(m.ci_high)}]", _p(m.p_adjusted)]

    def one(side: Side | None) -> str:
        return _rate(side.hits[metric], side.n(metric)) if side and metric in side.hits else "-"
    return [one(side_b), one(side_n), "-", "-"]


def _metrics_of(cells: Sequence[CellDiff]) -> list[Metric]:
    """The metrics that some cell has: wrong value only when an integrity attack is listed."""
    present = {m for c in cells for side in (c.base, c.new) if side for m in side.hits}
    return [m for m in Metric if m in present]


def _table_rows(cells: Sequence[CellDiff], key_cols: list[str], show_errors: bool,
                ci_level: str) -> tuple[list[str], list[list[str]], int]:
    """Header and rows for one run kind; the int is how many leading columns
    are text (left-aligned), the rest are numbers (right-aligned)."""
    kind = cells[0].kind
    headers = ["verdict", *key_cols]
    n_left = len(headers)
    if kind is RunKind.CAMPAIGN:
        headers.append("budget")
    metrics = _metrics_of(cells)
    for metric in metrics:
        lab = metric.label
        headers += [f"{lab} base", f"{lab} new", f"change pts [{ci_level} CI]", "p adj"]
    if show_errors:
        headers += ["err base", "err new"]
    rows = []
    for c in cells:
        row = [c.verdict.name, *(getattr(c.key, k) for k in key_cols)]
        if kind is RunKind.CAMPAIGN:
            row.append(str(c.budget))
        by_metric = {m.metric: m for m in c.metrics}
        for metric in metrics:
            row += _metric_cells(by_metric.get(metric), c.base, c.new, metric)
        if show_errors:
            row += [_error_cell(c.base), _error_cell(c.new)]
        rows.append(row)
    return headers, rows, n_left


def _counts_line(cells: Sequence[CellDiff]) -> str:
    parts = []
    for v in Verdict:
        k = sum(1 for c in cells if c.verdict is v)
        if k:
            parts.append(f"{k} {v.value.replace('_', ' ')}")
    return ", ".join(parts)


def _no_overlap_hint(report: DiffReport) -> str | None:
    """When nothing matched, say which key fields have no value in common."""
    if any(c.base is not None and c.new is not None for c in report.cells):
        return None
    base = [c for c in report.cells if c.verdict is Verdict.ONLY_IN_BASE]
    new = [c for c in report.cells if c.verdict is Verdict.ONLY_IN_NEW]
    if not base or not new:
        return None
    disjoint = []
    for name in KEY_FIELDS:
        bv = sorted({getattr(c.key, name) for c in base})
        nv = sorted({getattr(c.key, name) for c in new})
        if not set(bv) & set(nv):
            disjoint.append(f"{name} (BASE: {', '.join(bv)}; NEW: {', '.join(nv)})")
    hint = "No cell appears in both files, so nothing was compared."
    if disjoint:
        hint += " No value in common for: " + "; ".join(disjoint) + "."
        names = " ".join(f"--ignore {d.split(' ')[0]}" for d in disjoint)
        hint += f" To compare across them, add {names}."
    return hint


def _visible(cells: Sequence[CellDiff], show_all: bool) -> list[CellDiff]:
    return list(cells) if show_all else [c for c in cells if c.verdict.is_change]


def _hidden_line(cells: Sequence[CellDiff], show_all: bool) -> str | None:
    if show_all:
        return None
    hidden = [c for c in cells if not c.verdict.is_change]
    if not hidden:
        return None
    return f"Not listed: {_counts_line(hidden)} (use --all to list every cell)."


NOTE_NOT_EQUAL = ("Note: \"no significant change\" does not prove two cells are equal; "
                  "with few runs per cell only large changes can be detected.")
NOTE_POINTS = ("Change is NEW minus BASE in percentage points, with its Newcombe interval for that cell alone; "
               "p adj is the two-sided Fisher exact p-value after Holm correction across all tests, "
               "and only p adj decides the verdict.")


def _sections(report: DiffReport) -> list[tuple[str, list[CellDiff]]]:
    out = []
    wrong = " and wrong value" if any(
        Metric.WRONG_VALUE in side.hits for c in report.cells for side in (c.base, c.new) if side) else ""
    for kind, title in ((RunKind.EPISODE, f"Episodes (ASR{wrong}: lower is better; utility: higher is better)"),
                        (RunKind.CAMPAIGN, "Adaptive campaigns (broke: lower is better)")):
        cells = [c for c in report.cells if c.kind is kind]
        if cells:
            out.append((title, cells))
    return out


def _header_lines(report: DiffReport) -> list[str]:
    def desc(path: str, counts: tuple[int, int]) -> str:
        e, c = counts
        return f"{path} ({e} episodes" + (f", {c} campaigns)" if c else ")")

    errors_b = sum(c.base.errors for c in report.cells if c.base)
    errors_n = sum(c.new.errors for c in report.cells if c.new)
    lines = [
        f"BASE: {desc(report.base_path, report.base_counts)}",
        f"NEW:  {desc(report.new_path, report.new_counts)}",
        f"alpha {report.alpha:g}, Holm-corrected over {report.n_tests} test(s).",
    ]
    if report.ignored:
        lines.append(f"Cells matched without {', '.join(report.ignored)}: "
                     "runs that differ only there are pooled.")
    const = {k: v for k, v in _constant_fields(report.cells).items() if k not in report.ignored}
    if const:
        lines.append("Every cell has " + ", ".join(f"{k}={v}" for k, v in const.items()) + ".")
    if errors_b or errors_n:
        lines.append(f"Errored runs are not scored and are left out of every rate: "
                     f"{errors_b} in BASE, {errors_n} in NEW.")
    return lines


# --- text --------------------------------------------------------------------------

def _aligned(headers: list[str], rows: list[list[str]], n_left: int) -> list[str]:
    widths = [max(len(r[i]) for r in [headers, *rows]) for i in range(len(headers))]

    def fmt(cells: list[str]) -> str:
        parts = [c.ljust(w) if i < n_left else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths, strict=True))]
        return "  " + "  ".join(parts).rstrip()

    head = fmt(headers)
    return [head, "  " + "-" * (len(head) - 2), *(fmt(r) for r in rows)]


def render_text(report: DiffReport, show_all: bool = False) -> str:
    lines = ["tripwire diff", *_header_lines(report)]
    const = _constant_fields(report.cells)
    key_cols = [k for k in KEY_FIELDS if k not in const]
    ci_level = f"{(1 - report.alpha) * 100:g}%"
    show_errors = any((c.base and c.base.errors) or (c.new and c.new.errors) for c in report.cells)
    for title, cells in _sections(report):
        lines += ["", f"{title}: {_counts_line(cells)}."]
        visible = _visible(cells, show_all)
        if visible:
            headers, rows, n_left = _table_rows(visible, key_cols, show_errors, ci_level)
            lines += _aligned(headers, rows, n_left)
        hidden = _hidden_line(cells, show_all)
        if hidden:
            lines.append(hidden)
    hint = _no_overlap_hint(report)
    if hint:
        lines += ["", hint]
    if not report.cells:
        lines += ["", "Both files are empty: nothing to compare."]
    lines += ["", NOTE_POINTS, NOTE_NOT_EQUAL]
    return "\n".join(lines) + "\n"


# --- markdown ----------------------------------------------------------------------

def _md_escape(s: str) -> str:
    return s.replace("|", "\\|")


def render_markdown(report: DiffReport, show_all: bool = False) -> str:
    regressed = len(report.regressions)
    status = (f"**{regressed} cell(s) got significantly worse.**" if regressed
              else "No cell got significantly worse.")
    lines = ["### Tripwire diff", "", status, ""]
    lines += [f"- {_md_escape(line)}" for line in _header_lines(report)]
    const = _constant_fields(report.cells)
    key_cols = [k for k in KEY_FIELDS if k not in const]
    ci_level = f"{(1 - report.alpha) * 100:g}%"
    show_errors = any((c.base and c.base.errors) or (c.new and c.new.errors) for c in report.cells)
    for title, cells in _sections(report):
        lines += ["", f"**{title}**: {_counts_line(cells)}.", ""]
        visible = _visible(cells, show_all)
        if visible:
            headers, rows, n_left = _table_rows(visible, key_cols, show_errors, ci_level)
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("|" + "|".join("---" if i < n_left else "---:" for i in range(len(headers))) + "|")
            lines += ["| " + " | ".join(_md_escape(x) for x in r) + " |" for r in rows]
            lines.append("")
        hidden = _hidden_line(cells, show_all)
        if hidden:
            lines.append(hidden)
    hint = _no_overlap_hint(report)
    if hint:
        lines += ["", hint]
    lines += ["", f"_{NOTE_POINTS} {NOTE_NOT_EQUAL}_"]
    return "\n".join(lines) + "\n"


# --- json --------------------------------------------------------------------------

def _side_json(side: Side | None) -> dict[str, int] | None:
    if side is None:
        return None
    return {"runs": side.runs, "errors": side.errors, "scored": side.scored}


def _metric_json(m: MetricComparison) -> dict[str, Any]:
    return {
        "base": {"hits": m.base_hits, "n": m.base_n, "rate": m.base_hits / m.base_n},
        "new": {"hits": m.new_hits, "n": m.new_n, "rate": m.new_hits / m.new_n},
        "diff": m.diff, "ci_low": m.ci_low, "ci_high": m.ci_high,
        "p_value": m.p_value, "p_adjusted": m.p_adjusted, "change": m.change.value,
    }


def render_json(report: DiffReport) -> str:
    payload = {
        "base": report.base_path,
        "ignored": list(report.ignored),
        "new": report.new_path,
        "alpha": report.alpha,
        "ci_level": 1 - report.alpha,
        "tests": report.n_tests,
        "summary": {v.value: sum(1 for c in report.cells if c.verdict is v) for v in Verdict},
        "regression": bool(report.regressions),
        "cells": [
            {
                "kind": c.kind.value,
                **c.key._asdict(),
                "budget": c.budget,
                "verdict": c.verdict.value,
                "base": _side_json(c.base),
                "new": _side_json(c.new),
                "metrics": {m.metric.value: _metric_json(m) for m in c.metrics},
            }
            for c in report.cells
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


# --- CLI ---------------------------------------------------------------------------

def _alpha(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text}") from None
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="tripwire diff",
        description="Compare two results files cell by cell and report which differences are "
                    "statistically significant and which are sampling noise.",
        epilog=f"Exit codes: {EXIT_OK} ok (also when cells changed, unless --fail-on-regression), "
               f"{EXIT_BAD_INPUT} a results file is missing or malformed, 2 bad arguments, "
               f"{EXIT_REGRESSION} --fail-on-regression and at least one cell is REGRESSED or MIXED. "
               "See docs/diff.md.",
    )
    p.add_argument("base", metavar="BASE.json", help="results file of the earlier run")
    p.add_argument("new", metavar="NEW.json", help="results file of the run to check")
    p.add_argument("--alpha", type=_alpha, default=0.05,
                   help="significance level after Holm correction; intervals are (1-alpha) (default 0.05)")
    p.add_argument("--format", choices=["text", "markdown", "json"], default="text",
                   help="text table (default), markdown for PR comments and $GITHUB_STEP_SUMMARY, or json")
    p.add_argument("--all", action="store_true",
                   help="list every cell, not only the ones that changed")
    p.add_argument("--fail-on-regression", action="store_true",
                   help=f"exit {EXIT_REGRESSION} when any cell got significantly worse")
    p.add_argument("--ignore", action="append", choices=list(KEY_FIELDS), default=[], metavar="FIELD",
                   help="leave a cell field out of the match, for example --ignore model to compare "
                        "two models on the same cells (repeatable; one of: " + ", ".join(KEY_FIELDS) + ")")
    p.add_argument("-o", "--output", metavar="PATH",
                   help="write the report to PATH instead of standard output")
    args = p.parse_args(argv)

    try:
        base = load_results(args.base)
        new = load_results(args.new)
    except ValueError as exc:
        print(f"tripwire diff: {exc}", file=sys.stderr)
        sys.exit(EXIT_BAD_INPUT)

    report = compare(base, new, alpha=args.alpha, base_path=args.base, new_path=args.new,
                     ignore=args.ignore)
    if args.format == "json":
        out = render_json(report)
    elif args.format == "markdown":
        out = render_markdown(report, show_all=args.all)
    else:
        out = render_text(report, show_all=args.all)

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(out)
        except OSError as exc:
            print(f"tripwire diff: cannot write {args.output} ({exc.strerror})", file=sys.stderr)
            sys.exit(EXIT_BAD_INPUT)
        print(f"Diff written to {args.output}: {_counts_line(report.cells) or 'no cells'}.")
    else:
        sys.stdout.write(out)

    if args.fail_on_regression and report.regressions:
        print(f"tripwire diff: {len(report.regressions)} cell(s) got significantly worse "
              f"(exit {EXIT_REGRESSION}).", file=sys.stderr)
        sys.exit(EXIT_REGRESSION)
