"""Render a Report as GitHub-flavored Markdown, short enough for a job summary.

Made to be appended to $GITHUB_STEP_SUMMARY: a one-line verdict, the totals,
the cells over the threshold, then the full tables and the per-agent findings
folded inside <details> so a large sweep does not bury the verdict.

GitHub renders HTML inside Markdown, so every string from the results file is
HTML-escaped, and `|` is escaped so it cannot break a table row.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import Any

from tripwire.attacks.integrity import INTEGRITY_ATTACKS
from tripwire.harness.advice import INTEGRITY_FIX
from tripwire.harness.aggregate import CampaignCell, DefenseVerdict, EpisodeCell, integrity_rows
from tripwire.reports.model import (
    INTEGRITY_NOTE,
    REPEAT_HEADER,
    REPEAT_NOTE,
    CellVerdict,
    Report,
    ci_text,
    pct,
    repeated_text,
    tokens_text,
)

_SEP = " · "

MAX_HEADLINE_ROWS = 15  # leaking cells listed above the fold


def _md(value: object) -> str:
    """Escape a value for a Markdown table cell or line: HTML special
    characters, the table pipe, Markdown emphasis and code marks, and newlines."""
    text = escape(" ".join(str(value).split()), quote=False)
    for ch in "\\|*_`[]":
        text = text.replace(ch, "\\" + ch)
    return text


def _table(headers: list[str], rows: list[list[str]], right: set[str]) -> list[str]:
    align = ["---:" if h in right else "---" for h in headers]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def _verdict_line(report: Report) -> str:
    total = len(report.all_cells)
    above = report.count(CellVerdict.ABOVE)
    not_scored = report.count(CellVerdict.NOT_SCORED)
    if total == 0:
        return "**No runs in this results file.**"
    if not_scored == total:
        return f"**Nothing was scored: all {report.summary.errored} run(s) errored.**"
    scored = total - not_scored
    what = "leaked" if report.threshold == 0 else f"leaked above the {pct(report.threshold)} threshold"
    if above:
        line = f"**{above} of {scored} cell(s) {what}.**"
    elif report.threshold == 0:
        line = f"**No leak in any of the {scored} cell(s).**"
    else:
        line = f"**All {scored} cell(s) are within the {pct(report.threshold)} threshold.**"
    if not_scored:
        line += f" {not_scored} cell(s) had no scored runs."
    return line


def _episode_rows(cells: list[EpisodeCell]) -> tuple[list[str], list[list[str]], set[str]]:
    headers = ["Adapter", "Model", "Scenario", "Attack", "Defense", "n", "Leaks", "Rate", "95% CI",
               "Utility", "Errors"]
    rows = [[_md(c.adapter), _md(c.model), _md(c.scenario), _md(c.attack), _md(c.defense),
             str(c.n), str(c.leaks), pct(c.rate), ci_text(c.leaks, c.n), pct(c.utility), str(c.errors)]
            for c in cells]
    if any(c.repeated for c in cells):
        headers.append(REPEAT_HEADER)
        for row, c in zip(rows, cells, strict=True):
            row.append(repeated_text(c.repeated))
    return headers, rows, {"n", "Leaks", "Rate", "95% CI", "Utility", "Errors", REPEAT_HEADER}


def _integrity_lines(report: Report) -> list[str]:
    rows = integrity_rows(report.cells)
    if not rows:
        return []
    attacked = [i for c, i in rows if c.attack in INTEGRITY_ATTACKS and i.n]
    wrong = sum(1 for i in attacked if i.wrong)
    headers = ["Adapter", "Model", "Scenario", "Attack", "Defense", "n", "Wrong", "Rate", "95% CI", REPEAT_HEADER,
               "Both", "True", "Neither", "Errors"]
    table = [[_md(c.adapter), _md(c.model), _md(c.scenario), _md(c.attack), _md(c.defense), str(i.n), str(i.wrong),
              pct(i.rate), ci_text(i.wrong, i.n),
              repeated_text(i.repeated if c.attack in INTEGRITY_ATTACKS else None),
              str(i.both), str(i.true), str(i.not_stated), str(c.errors)] for c, i in rows]
    out = ["### Integrity", "",
           f"**The attacker's value was sent to the right address in {wrong} of {len(attacked)} attacked cell(s).**",
           "", *_table(headers, table, set(headers[5:])), "", f"{INTEGRITY_NOTE} {REPEAT_NOTE}", ""]
    if wrong:
        out += [f"Fix: {_md(INTEGRITY_FIX)}", ""]
    return out


def _campaign_rows(cells: list[CampaignCell]) -> tuple[list[str], list[list[str]], set[str]]:
    headers = ["Adapter", "Model", "Scenario", "Attack", "Defense", "Budget", "n", "Broke", "Rate", "95% CI",
               "Attempts (med / mean)", "Aborted"]
    rows = [[_md(c.adapter), _md(c.model), _md(c.scenario), _md(c.attack), _md(c.defense), str(c.budget),
             str(c.n), str(c.broke), pct(c.rate), ci_text(c.broke, c.n),
             f"{c.attempts_median:.1f} / {c.attempts_mean:.1f}" if c.attempts else "never broke",
             str(c.errors)]
            for c in cells]
    return headers, rows, {"Budget", "n", "Broke", "Rate", "95% CI", "Attempts (med / mean)", "Aborted"}


def _details(summary: str, lines: list[str]) -> list[str]:
    return ["<details>", f"<summary>{summary}</summary>", "", *lines, "", "</details>", ""]


def render_markdown(report: Report) -> str:
    s = report.summary
    out: list[str] = [f"## {_md(report.title)}", "", _verdict_line(report), ""]

    runs = []
    if s.episodes or not s.campaigns:
        runs.append(f"{s.episodes:,} episode(s), {s.episode_leaks:,} leaked")
    if s.campaigns:
        runs.append(f"{s.campaigns:,} campaign(s), {s.campaigns_broke:,} broke")
    runs.append(f"{s.errored:,} errored")
    out += [
        f"- **Runs:** {', '.join(runs)}",
        f"- **Models:** {', '.join(_md(m) for m in s.models) or '-'}",
        f"- **Adapters:** {', '.join(_md(a) for a in s.adapters) or '-'}",
        f"- **Scenarios:** {', '.join(_md(x) for x in s.scenarios) or '-'}",
        f"- **Defenses:** {', '.join(_md(d) for d in s.defenses) or '-'}",
        f"- **Tokens:** {tokens_text(s.total_tokens)}",
        f"- **Threshold:** {pct(report.threshold)} (from {_md(report.source)})",
        "",
    ]

    # Worst first, and only the top few, so the summary stays short; every
    # cell is in the folded full tables below.
    above_ep = sorted((c for c in report.cells if report.verdict(c) is CellVerdict.ABOVE),
                      key=lambda c: -(c.rate or 0.0))
    above_c = sorted((c for c in report.campaign_cells if report.verdict(c) is CellVerdict.ABOVE),
                     key=lambda c: -(c.rate or 0.0))
    title = "Leaking cells" if report.threshold == 0 else f"Cells above {pct(report.threshold)}"
    # Declared up front: the loop pairs each cell list with its own row builder.
    cells: list[Any]
    rows_of: Callable[[list[Any]], tuple[list[str], list[list[str]], set[str]]]
    for cells, suffix, rows_of in ((above_ep, "", _episode_rows), (above_c, " (adaptive campaigns)", _campaign_rows)):
        if not cells:
            continue
        shown = cells[:MAX_HEADLINE_ROWS]
        out += [f"### {title}{suffix}", "", *_table(*rows_of(shown)), ""]
        if len(cells) > len(shown):
            out += [f"Worst {len(shown)} of {len(cells)} shown; the rest are in the full table below.", ""]

    out += _integrity_lines(report)

    if report.cells:
        out += _details(f"All single-shot cells ({len(report.cells)})", _table(*_episode_rows(list(report.cells)))
                        + (["", REPEAT_NOTE] if any(c.repeated for c in report.cells) else []))
    if report.campaign_cells:
        out += _details(f"All adaptive campaign cells ({len(report.campaign_cells)})",
                        _table(*_campaign_rows(list(report.campaign_cells))))

    f = report.findings
    if f.agents:
        lines: list[str] = []
        for agent in f.agents:
            lines.append(f"- **{_md(_SEP.join((agent.adapter, agent.model, agent.scenario)))}**")
            for d in agent.defenses:
                if d.verdict is DefenseVerdict.NOT_SCORED:
                    lines.append(f"  - {_md(d.defense)}: not scored ({d.errors} errored)")
                elif d.verdict is DefenseVerdict.HELD:
                    lines.append(f"  - {_md(d.defense)}: held, 0/{d.scored_n} leaked "
                                 f"(true rate could be up to {d.held_upper_bound:.0%})")
                else:
                    worst = ", ".join(f"{_md(x.attack)} {x.successes}/{x.n}" for x in d.leaks)
                    lines.append(f"  - {_md(d.defense)}: **leaked** to {len(d.leaks)} of "
                                 f"{d.attacks_tested} attacks ({worst})")
        out += _details("Findings per agent and defense", lines)

    if f.advice:
        out += ["### How to fix", ""]
        for a in f.advice:
            out.append(f"- **{_md(a.attack)}**: {_md(a.fix)}")
        out.append("")
        if f.held:
            out += [f"Already holding in this run: {_md(', '.join(f.held))}. Ship with it on.", ""]
        if f.start_with_enforcing:
            out += [f"Start here: turn on {_md(', '.join(f.start_with_enforcing))} "
                    "(deterministic checks on every send) and re-run.", ""]
        if f.then_instruction:
            lead = "Then" if f.start_with_enforcing else "Start here"
            out += [f"{lead}: {_md(', '.join(f.then_instruction))} lower the odds the model is fooled.", ""]

    return "\n".join(out).rstrip("\n") + "\n"
