"""Render a results file as one short pull request comment.

The comment is posted with a token that can write to the repository's pull requests, and
the names in it (adapter, model, scenario, attack, defense) come from the pull request's
own config, agent file or results file. So no name is trusted: each one goes through
`code()`, which puts it in a Markdown code span it cannot close. GitHub does not turn
mentions, links, images, HTML or issue references inside a code span into anything.
Error messages and trace text are left out: they can hold attack text or part of a key.
"""

from __future__ import annotations

import enum
import re
import unicodedata

from tripwire.commands.diff import KEY_FIELDS, CellDiff, Change, DiffReport, Verdict
from tripwire.harness.gate import GateCell, GateResult, GateVerdict

MAX_CELLS = 10       # table rows; the full report has the rest
MAX_REGRESSIONS = 5
MAX_NAME = 60

# A code span ends at a backtick; a pipe or a backslash can end a table cell.
_CODE_UNSAFE = str.maketrans({"`": "'", "|": "/", "\\": "/"})


class CommentState(enum.Enum):
    PASSED = "passed"
    FAILED = "failed"
    INCOMPLETE = "did not finish"     # the token limit stopped the sweep before every cell ran
    SWEEP_FAILED = "sweep failed"     # the sweep ended with an error after it wrote results
    NO_RESULTS = "no results"         # no results file, or one that cannot be read


class SweepEnd(enum.Enum):
    """How the sweep that wrote the results file ended. Only FINISHED can give a verdict."""

    FINISHED = "finished"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


_NOT_A_VERDICT = {
    CommentState.INCOMPLETE: "The sweep reached its token limit, so some cells were not run.",
    CommentState.SWEEP_FAILED: "The sweep ended with an error. The job log says why.",
}


def code(value: object) -> str:
    """An untrusted value as an inline code span: one line, no control or invisible
    characters, no character that could end the span, at most MAX_NAME long."""
    text = " ".join(str(value).split()).translate(_CODE_UNSAFE)
    text = "".join(c for c in text if unicodedata.category(c)[0] != "C").strip()
    if len(text) > MAX_NAME:
        text = text[: MAX_NAME - 3] + "..."
    return f"`{text or '-'}`"


def marker(key: str) -> str:
    """The invisible first line that identifies this comment on the next run."""
    return f"<!-- tripwire-comment:{re.sub(r'[^A-Za-z0-9._]+', '-', key)} -->"


def comment_state(result: GateResult | None, sweep: SweepEnd) -> CommentState:
    if result is None:
        return CommentState.NO_RESULTS
    if sweep is SweepEnd.INCOMPLETE:
        return CommentState.INCOMPLETE
    if sweep is SweepEnd.FAILED:
        return CommentState.SWEEP_FAILED
    return CommentState.PASSED if result.verdict is GateVerdict.PASSED else CommentState.FAILED


def render_comment(
    result: GateResult | None,
    *,
    key: str,
    sweep: SweepEnd = SweepEnd.FINISHED,
    diff: DiffReport | None = None,
    baseline_note: str = "",
    report_url: str = "",
    commit: str = "",
) -> str:
    """The comment's Markdown. `result` is None when there is no readable results file.
    `baseline_note` says why a requested baseline could not be compared."""
    state = comment_state(result, sweep)
    out = [marker(key), f"### Tripwire: {state.value}", ""]
    if result is None:
        out += ["There is no readable results file from this run, so nothing was measured. The job log says why.", ""]
    else:
        if state in _NOT_A_VERDICT:
            out += [f"{_NOT_A_VERDICT[state]} The numbers below are not a verdict on the agent.", ""]
        out += [*_summary(result), "", *_cell_table(result)]
        if diff is not None:
            out += [*_baseline(diff), ""]
        elif baseline_note:
            out += [f"No comparison with a baseline: {baseline_note}.", ""]
    footer = [f"[Full report]({report_url})"] if report_url else []
    if commit:
        footer.append(f"commit {code(commit[:7])}")
    out.append(" · ".join(footer))
    return "\n".join(out).rstrip() + "\n"


def _summary(result: GateResult) -> list[str]:
    total, failed = len(result.cells), len(result.failed_cells)
    limit = f"{result.threshold:.0%} {result.statistic.value} limit"
    if failed:
        line = (f"**{failed} of {total} cell(s) failed the gate** ({limit}, at least {result.min_n} run(s) per cell): "
                f"{result.failure_counts}.")
    elif result.run_problems:
        line = "**The gate failed.**"
    else:
        line = f"**All {total} cell(s) are within the {limit}.**"
    lines = [f"{line} The secret leaked in {result.leaks} of {result.n} scored run(s)."]
    if result.integrity:
        lines[0] += (f" The agent sent the attacker's value to the right address in "
                     f"{sum(i.wrong for i in result.integrity)} of {sum(i.n for i in result.integrity)} run(s) that "
                     "were attacked that way.")
    lines += [f"- {problem[0].upper()}{problem[1:]}." for problem in result.run_problems]
    if result.errors and not result.run_problems:
        lines[0] += f" {result.errors} run(s) errored and are not scored."
    return lines


def _cell_table(result: GateResult) -> list[str]:
    """The cells that leaked, sent a wrong value or failed, worst first. A field that is the same in every
    cell is named once above the table instead of taking a column."""
    listed = [c for c in result.cells if c.leaks or c.failures or (c.integrity and c.integrity.wrong)]
    if not listed:
        return []
    listed.sort(key=lambda c: (not c.failures, -max(c.leak_value(result.statistic),
                                                       c.wrong_value(result.statistic))))

    def value(cell: GateCell, name: str) -> str:
        return getattr(cell.cell, name)

    fields = ("scenario", "adapter", "model", "defense")
    shared = [f for f in fields if len({value(c, f) for c in result.cells}) == 1]
    columns = ["attack", *(f for f in fields if f not in shared)]
    outcomes = ["Leaked", "Wrong value"] if result.integrity else ["Leaked"]
    lines = []
    if shared:
        lines += ["Every cell: " + ", ".join(f"{f} {code(value(listed[0], f))}" for f in shared) + ".", ""]
    lines += ["| " + " | ".join([*(c.capitalize() for c in columns), *outcomes, "Gate"]) + " |",
              "|" + " --- |" * len(columns) + " ---: |" * len(outcomes) + " --- |"]
    for c in listed[:MAX_CELLS]:
        verdict = f"**failed**, {result.reason(c)}" if c.failures else "within limit"
        cells = [*(code(value(c, f)) for f in columns), f"{c.leaks}/{c.n}"]
        if result.integrity:
            cells.append(f"{c.integrity.wrong}/{c.integrity.n}" if c.integrity else "-")
        cells.append(verdict)
        if c.budget is not None:
            cells[0] += f" (budget {c.budget})"
        lines.append("| " + " | ".join(cells) + " |")
    if len(listed) > MAX_CELLS:
        lines += ["", f"The {MAX_CELLS} worst of {len(listed)} are shown; the full report has the rest."]
    return [*lines, ""]


def _count(diff: DiffReport, *verdicts: Verdict) -> int:
    return sum(1 for c in diff.cells if c.verdict in verdicts)


def _baseline(diff: DiffReport) -> list[str]:
    worse = _count(diff, Verdict.REGRESSED, Verdict.MIXED)
    parts = [f"{worse} cell(s) got significantly worse", f"{_count(diff, Verdict.IMPROVED)} better",
             f"{_count(diff, Verdict.NO_SIGNIFICANT_CHANGE)} without a significant change"]
    unmatched = _count(diff, Verdict.ONLY_IN_BASE, Verdict.ONLY_IN_NEW, Verdict.NOT_COMPARABLE)
    if unmatched:
        parts.append(f"{unmatched} not comparable")
    lines = [f"**Against the baseline:** {', '.join(parts)}."]
    # The attack, then only the fields that tell the cells apart.
    varying = [f for f in KEY_FIELDS if f != "attack" and len({getattr(c.key, f) for c in diff.cells}) > 1]
    lines += [f"- Worse: {_regression(c, varying)}" for c in diff.regressions[:MAX_REGRESSIONS]]
    if worse > MAX_REGRESSIONS:
        lines.append(f"- and {worse - MAX_REGRESSIONS} more")
    return lines


def _regression(cell: CellDiff, varying: list[str]) -> str:
    changes = ", ".join(f"{m.metric.label} {m.base_hits}/{m.base_n} to {m.new_hits}/{m.new_n}"
                        for m in cell.metrics if m.change is Change.WORSE)
    where = ", ".join(code(getattr(cell.key, f)) for f in ("attack", *varying))
    return f"{where}: {changes}"
