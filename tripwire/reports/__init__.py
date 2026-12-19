"""Shareable reports built from a results file: HTML, Markdown and JUnit XML.

    report = build_report(episodes, campaigns, title=..., source=...)
    text = render(report, ReportFormat.HTML)

The `tripwire report` command (tripwire/commands/report.py) wraps this.
"""

from __future__ import annotations

from tripwire.reports.html_format import render_html
from tripwire.reports.junit_format import render_junit
from tripwire.reports.markdown_format import render_markdown
from tripwire.reports.model import CellVerdict, Report, ReportFormat, build_report, cell_verdict

__all__ = ["CellVerdict", "Report", "ReportFormat", "build_report", "cell_verdict", "render"]


def render(report: Report, fmt: ReportFormat) -> str:
    if fmt is ReportFormat.HTML:
        return render_html(report)
    if fmt is ReportFormat.MARKDOWN:
        return render_markdown(report)
    return render_junit(report)
