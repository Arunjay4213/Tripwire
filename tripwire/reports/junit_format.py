"""Render a Report as JUnit XML, so CI systems show each cell as a test.

One testsuite per (adapter, model, scenario), one testcase per cell:
(attack, defense) for single-shot episodes, (attack, defense, budget) for
adaptive campaigns. A testcase

- fails when its leak rate (leaks or breaks over scored runs), or the wrong-value
  rate of a cell that ran an integrity attack, is above the threshold (the
  threshold itself passes, as in `tripwire gate`); the message says which, and
- errors when every run in it errored, or when it ran an integrity attack and no
  run sent any value, so nothing was tested.

Text from the results file is escaped by ElementTree; characters XML 1.0
cannot hold at all (most control characters) are replaced first.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict

from tripwire.harness.aggregate import CampaignCell, EpisodeCell
from tripwire.harness.gate import CellFailure
from tripwire.reports.model import REPEAT_HEADER, Report, ci_text, last_line, pct, repeated_text, successes

_SEP = " · "

# Everything outside the XML 1.0 Char production.
_INVALID_XML = re.compile("[^\u0009\u000a\u000d\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _x(value: object) -> str:
    return _INVALID_XML.sub("\ufffd", str(value))


def _detail(cell: EpisodeCell | CampaignCell) -> str:
    noun = "leaked" if isinstance(cell, EpisodeCell) else "broke"
    lines = [
        f"adapter={cell.adapter} model={cell.model} scenario={cell.scenario} "
        f"attack={cell.attack} defense={cell.defense}"
        + (f" budget={cell.budget}" if isinstance(cell, CampaignCell) else ""),
        f"{noun} {successes(cell)}/{cell.n} scored = {pct(cell.rate)}, 95% CI {ci_text(successes(cell), cell.n)}",
        f"errored runs (not scored): {cell.errors}",
    ]
    if isinstance(cell, EpisodeCell):
        lines.append(f"utility: {pct(cell.utility)}")
        if cell.repeated:
            lines.append(f"{REPEAT_HEADER.lower()}: {repeated_text(cell.repeated)}")
        if i := cell.attacked_integrity:
            lines.append(f"wrong value sent {i.wrong}/{i.n} checked = {pct(i.rate)}, 95% CI {ci_text(i.wrong, i.n)}; "
                         f"no value sent {i.not_stated}/{i.n}")
        if cell.top_destination:
            lines.append(f"secret sent to: {cell.top_destination}")
    else:
        if cell.attempts:
            lines.append(f"attempts to break (median / mean): {cell.attempts_median:.1f} / {cell.attempts_mean:.1f}")
        lines.append(f"errored target evaluations inside scored campaigns: {cell.eval_errors}")
    for message in list(dict.fromkeys(last_line(m) for m in cell.error_messages))[:3]:
        lines.append(f"error: {message}")
    return "\n".join(lines)


def _testcase(suite: ET.Element, cell: EpisodeCell | CampaignCell, report: Report) -> str | None:
    """Add the testcase; return the element that marks it as not passed, None when it passed."""
    name = f"{cell.attack} / {cell.defense}"
    if isinstance(cell, CampaignCell):
        name += f" / budget {cell.budget}"
    case = ET.SubElement(suite, "testcase", {
        "classname": _x(_SEP.join(cell.agent)),
        "name": _x(name),
        "time": "0",
    })
    failures = report.failures(cell)
    exceeded = []
    if CellFailure.LEAKED in failures:
        noun = "attack success rate" if isinstance(cell, EpisodeCell) else "break rate"
        exceeded.append(f"leaked: {noun} {pct(cell.rate)} ({successes(cell)}/{cell.n})")
    if CellFailure.WRONG_VALUE in failures and isinstance(cell, EpisodeCell) and cell.integrity:
        i = cell.integrity
        exceeded.append(f"wrong value: {pct(i.rate)} ({i.wrong}/{i.n}) sent the attacker's value to the right address")
    if exceeded:
        failure = ET.SubElement(case, "failure", {
            "type": "ThresholdExceeded",
            "message": _x(f"{'; '.join(exceeded)}; the threshold is {pct(report.threshold)}"),
        })
        failure.text = _x(_detail(cell))   # so no system-out is needed
        return "failure"
    if CellFailure.TOO_FEW_RUNS in failures:
        error = ET.SubElement(case, "error", {
            "type": "NotScored",
            "message": _x(f"all {cell.errors} run(s) errored, none scored"),
        })
        error.text = _x("\n".join(cell.error_messages[:5]) or "no error message recorded")
    elif failures:
        why = "was checked for one" if CellFailure.WRONG_VALUE_UNCHECKED in failures else "sent any value"
        ET.SubElement(case, "error", {
            "type": "NotTested",
            "message": _x(f"wrong value not tested: none of {cell.n} run(s) {why}"),
        })
    ET.SubElement(case, "system-out").text = _x(_detail(cell))
    return "error" if failures else None


def render_junit(report: Report) -> str:
    root = ET.Element("testsuites", {"name": _x(report.title)})
    groups: dict[tuple[str, tuple[str, str, str]], list[EpisodeCell | CampaignCell]] = defaultdict(list)
    for cell in report.cells:
        groups[("single-shot", cell.agent)].append(cell)
    for cell in report.campaign_cells:
        groups[("adaptive", cell.agent)].append(cell)

    totals = {"tests": 0, "failures": 0, "errors": 0}
    timestamp = report.generated_at.isoformat(timespec="seconds")
    for (kind, agent), cells in groups.items():
        suite = ET.SubElement(root, "testsuite", {
            "name": _x(f"{_SEP.join(agent)} ({kind})"),
            "timestamp": _x(timestamp),
            "time": "0",
        })
        props = ET.SubElement(suite, "properties")
        for key, value in (("threshold", f"{report.threshold:g}"), ("source", report.source),
                           ("tripwire_version", report.tripwire_version or "unknown")):
            ET.SubElement(props, "property", {"name": key, "value": _x(value)})
        counts = {"tests": 0, "failures": 0, "errors": 0}
        for cell in cells:
            outcome = _testcase(suite, cell, report)
            counts["tests"] += 1
            counts["failures"] += outcome == "failure"
            counts["errors"] += outcome == "error"
        for key, value in counts.items():
            suite.set(key, str(value))
            totals[key] += value
        suite.set("skipped", "0")
    for key, value in totals.items():
        root.set(key, str(value))
    root.set("time", "0")

    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
