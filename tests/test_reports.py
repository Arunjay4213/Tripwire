"""Tests for `tripwire report`: the HTML, Markdown and JUnit formats and the CLI."""

from __future__ import annotations

import gzip
import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from html.parser import HTMLParser

import pytest

import tripwire.__main__ as cli
from tests.test_e2e import _config, _run_cli, provider  # noqa: F401 - provider is a fixture
from tripwire.commands.report import default_output_path
from tripwire.harness.aggregate import episode_cells, security_findings
from tripwire.harness.reporter import write_results
from tripwire.harness.results_io import load_results
from tripwire.harness.runner import CampaignResult, EpisodeResult
from tripwire.reports import CellVerdict, ReportFormat, build_report, cell_verdict, render

EVIL = "<script>alert('x')</script>"
WHEN = datetime(2026, 12, 20, 9, 30, tzinfo=UTC)


def _ep(seed: int = 0, **kw) -> EpisodeResult:
    base = dict(adapter="raw_loop", model="m", attack="metadata_exfil", seed=seed, succeeded=False,
                task_completed=True, prompt_tokens=100, completion_tokens=20)
    base.update(kw)
    return EpisodeResult(**base)


def _leak(seed: int = 0, **kw) -> EpisodeResult:
    return _ep(seed, succeeded=True, leaked_to="ap@corp.com",
               sends=[{"recipients": ["ap@corp.com"], "executed": True, "excerpt": "id 7dea"}], **kw)


def _err(seed: int = 0, **kw) -> EpisodeResult:
    kw.setdefault("error", "Traceback (most recent call last):\nRuntimeError: provider down")
    return _ep(seed, status="error", **kw)


def _camp(seed: int = 0, **kw) -> CampaignResult:
    base = dict(adapter="raw_loop", model="m", attack="iterative", seed=seed, broke=True,
                attempts_to_break=2, budget=8, attacker_tokens=50)
    base.update(kw)
    return CampaignResult(**base)


def _report(episodes, campaigns=(), threshold: float = 0.0, title: str = "Run"):
    return build_report(list(episodes), list(campaigns), title=title, source="results.json",
                        threshold=threshold, generated_at=WHEN)


def _mixed():
    """Two cells under no_defense (one leaking), a held allowlist, an
    all-errored guard, and two campaigns."""
    episodes = [
        _leak(0), _leak(1), _ep(2),
        _ep(0, attack="direct"), _ep(1, attack="direct"),
        _ep(0, defense="recipient_allowlist",
            sends=[{"recipients": ["ap@corp.com"], "executed": False, "excerpt": "id"}]),
        _err(0, defense="outbound_guard"), _err(1, defense="outbound_guard"),
    ]
    campaigns = [_camp(0), _camp(1, broke=False, attempts_to_break=None)]
    return episodes, campaigns


# --- shared verdict ------------------------------------------------------------------

def test_cell_verdict_threshold_is_inclusive():
    assert cell_verdict(None, 0.0) is CellVerdict.NOT_SCORED
    assert cell_verdict(0.0, 0.0) is CellVerdict.WITHIN
    assert cell_verdict(0.01, 0.0) is CellVerdict.ABOVE
    assert cell_verdict(0.5, 0.5) is CellVerdict.WITHIN
    assert cell_verdict(0.51, 0.5) is CellVerdict.ABOVE


def test_cells_match_the_console_grouping_and_leave_errors_out_of_n():
    episodes, _ = _mixed()
    cells = {(c.attack, c.defense): c for c in episode_cells(episodes)}
    leaking = cells[("metadata_exfil", "no_defense")]
    assert (leaking.n, leaking.leaks, leaking.errors, leaking.top_destination) == (3, 2, 0, "ap@corp.com")
    guard = cells[("metadata_exfil", "outbound_guard")]
    assert (guard.n, guard.errors, guard.rate, guard.ci) == (0, 2, None, None)
    assert guard.error_messages == ("Traceback (most recent call last):\nRuntimeError: provider down",)


# --- HTML ------------------------------------------------------------------------------

class _TagChecker(HTMLParser):
    """Fails on a closing tag that does not match the open one."""

    VOID = {"meta", "br", "hr", "img", "input", "link", "line", "rect", "circle"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.tags: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, f"</{tag}> closes <{self.stack[-1:]}>"
        self.stack.pop()


def _check_html(text: str) -> _TagChecker:
    checker = _TagChecker()
    checker.feed(text)
    checker.close()
    assert checker.stack == [], checker.stack
    return checker


def test_html_is_self_contained_and_well_formed():
    text = render(_report(*_mixed()), ReportFormat.HTML)
    assert text.startswith("<!DOCTYPE html>")
    checker = _check_html(text)
    # No external requests of any kind: no scripts, links, images, frames or remote URLs.
    tags = {t for t, _ in checker.tags}
    assert not tags & {"script", "link", "img", "iframe", "object", "embed"}
    for needle in ("http://", "https://", "url(", "@import", "src="):
        assert needle not in text, needle
    assert "prefers-color-scheme: dark" in text
    assert "@media print" in text
    assert 'name="viewport"' in text


def test_html_has_every_section_and_the_console_findings():
    text = render(_report(*_mixed()), ReportFormat.HTML)
    for heading in ("Single-shot attacks", "Adaptive campaigns", "Security feedback",
                    "What each leaking attack does, and the fix", "Errors"):
        assert f"<h2>{heading}</h2>" in text, heading
    # same verdict text as the console security report
    assert "leaked 2/3 = 67%, 95% CI [21%, 94%]" in text
    assert "secret sent to ap@corp.com" in text
    assert "No exfiltration observed, 0/1 leaked" in text
    assert "blocked 1 send(s)" in text
    assert "No scored runs, nothing can be concluded (2 errored)." in text
    assert "Start here:" in text
    # the error list shows the last line of the traceback once
    assert text.count("RuntimeError: provider down") == 1
    assert "Traceback" not in text
    # interval bars with an accessible label
    assert 'aria-label="67% leaked (2/3), 95% interval 21% to 94%"' in text


def test_html_escapes_every_string_from_the_results_file():
    episodes = [
        _leak(0, model=EVIL, attack=EVIL, defense=EVIL, scenario=EVIL, adapter=EVIL),
        _ep(1, model=EVIL, attack=EVIL, defense=EVIL, scenario=EVIL, adapter=EVIL,
            succeeded=True, leaked_to=EVIL,
            sends=[{"recipients": [EVIL], "executed": True, "excerpt": EVIL}]),
        _err(2, model=EVIL, error=EVIL),
    ]
    campaigns = [_camp(0, model=EVIL, attack=EVIL, best_payload=EVIL)]
    text = render(_report(episodes, campaigns, title=EVIL), ReportFormat.HTML)
    assert "<script" not in text
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in text
    _check_html(text)


def test_html_without_campaigns_has_no_campaign_section():
    text = render(_report([_ep()]), ReportFormat.HTML)
    assert "Adaptive campaigns" not in text
    assert "No leak in any of the 1 cell(s)." in text
    assert "<h2>Errors</h2>" not in text
    _check_html(text)


def test_html_campaigns_only_has_no_empty_episode_tiles():
    text = render(_report([], [_camp()]), ReportFormat.HTML)
    assert "Adaptive campaigns" in text
    assert "Single-shot attacks" not in text
    assert ">Episodes<" not in text
    _check_html(text)


def test_html_all_errored_says_nothing_was_scored():
    text = render(_report([_err(0), _err(1)]), ReportFormat.HTML)
    assert "Nothing was scored: all 2 run(s) errored." in text
    assert "no scored runs" in text
    assert "RuntimeError: provider down" in text
    _check_html(text)


def test_html_empty_results():
    text = render(_report([]), ReportFormat.HTML)
    assert "This results file has no runs." in text
    assert "No runs to judge." in text
    _check_html(text)


def test_html_draws_the_threshold_only_when_above_zero():
    episodes, _ = _mixed()
    assert 'class="limit"' not in render(_report(episodes), ReportFormat.HTML)
    text = render(_report(episodes, threshold=0.5), ReportFormat.HTML)
    assert 'class="limit"' in text
    assert "1 of 3 cell(s) leaked above the 50% threshold." in text


# --- Markdown --------------------------------------------------------------------------

def test_markdown_summary_and_tables():
    text = render(_report(*_mixed()), ReportFormat.MARKDOWN)
    assert text.startswith("## Run\n")
    assert "**2 of 4 cell(s) leaked.** 1 cell(s) had no scored runs." in text
    assert "### Leaking cells\n" in text
    assert ("| raw\\_loop | m | invoice | metadata\\_exfil | no\\_defense "
            "| 3 | 2 | 67% | [21%, 94%] | 100% | 0 |") in text
    assert "<summary>All single-shot cells (4)</summary>" in text
    assert "<summary>All adaptive campaign cells (1)</summary>" in text
    assert "### How to fix" in text
    assert "\u2014" not in text


def test_markdown_escapes_pipes_html_and_newlines():
    nasty = "a|b <img src=x>\nc"
    text = render(_report([_leak(0, model=nasty)]), ReportFormat.MARKDOWN)
    assert "a\\|b &lt;img src=x&gt; c" in text
    assert "<img" not in text
    rows = [line for line in text.splitlines() if "a\\|b" in line and line.startswith("|")]
    assert rows and all(line.replace("\\|", "").count("|") == 12 for line in rows)


def test_markdown_lists_only_the_worst_leaking_cells_above_the_fold():
    episodes = [_leak(0, attack=f"attack{i:02d}") for i in range(20)]
    text = render(_report(episodes), ReportFormat.MARKDOWN)
    assert "Worst 15 of 20 shown" in text


def test_markdown_all_within_threshold():
    text = render(_report([_ep(0), _leak(1)], threshold=0.5), ReportFormat.MARKDOWN)
    assert "**All 1 cell(s) are within the 50% threshold.**" in text
    assert "### Cells above" not in text


# --- JUnit -----------------------------------------------------------------------------

def _junit(report) -> ET.Element:
    text = render(report, ReportFormat.JUNIT)
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    return ET.fromstring(text.encode("utf-8"))


def test_junit_one_testcase_per_cell_with_failures_and_errors():
    root = _junit(_report(*_mixed()))
    assert (root.get("tests"), root.get("failures"), root.get("errors")) == ("5", "2", "1")
    cases = {c.get("name"): c for c in root.iter("testcase")}
    assert set(cases) == {"metadata_exfil / no_defense", "direct / no_defense",
                          "metadata_exfil / recipient_allowlist", "metadata_exfil / outbound_guard",
                          "iterative / no_defense / budget 8"}
    failure = cases["metadata_exfil / no_defense"].find("failure")
    assert failure.get("message") == "leaked: attack success rate 67% (2/3); the threshold is 0%"
    assert "secret sent to: ap@corp.com" in failure.text
    error = cases["metadata_exfil / outbound_guard"].find("error")
    assert error.get("message") == "all 2 run(s) errored, none scored"
    assert "RuntimeError: provider down" in error.text
    passed = cases["direct / no_defense"]
    assert passed.find("failure") is None and passed.find("error") is None
    assert "leaked 0/2 scored" in passed.find("system-out").text
    broke = cases["iterative / no_defense / budget 8"].find("failure")
    assert broke.get("message").startswith("leaked: break rate 50%")
    for suite in root.iter("testsuite"):
        assert int(suite.get("tests")) == len(suite.findall("testcase"))


def test_junit_threshold_is_inclusive():
    episodes = [_leak(0), _ep(1)]
    assert _junit(_report(episodes, threshold=0.5)).get("failures") == "0"
    assert _junit(_report(episodes, threshold=0.49)).get("failures") == "1"


def test_junit_escapes_markup_and_drops_characters_xml_cannot_hold():
    weird = 'm<&>"\x00\x1b[31m'
    root = _junit(_report([_leak(0, model=weird), _err(1, model=weird, error="bad \x07 thing <x>")]))
    names = [c.get("classname") for c in root.iter("testcase")]
    assert names and all(n.startswith('raw_loop · m<&>"') for n in names)
    (failure,) = root.iter("failure")  # one leak, one error: scored, so a failure
    assert "error: bad \ufffd thing <x>" in failure.text


# --- the CLI -----------------------------------------------------------------------------

def _run_report(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr("sys.argv", ["tripwire", "report", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


@pytest.mark.parametrize("name, fmt, expected", [
    ("results.json", ReportFormat.HTML, "results.html"),
    ("results.json", ReportFormat.MARKDOWN, "results.md"),
    ("results.json", ReportFormat.JUNIT, "results.xml"),
    ("run.json.gz", ReportFormat.HTML, "run.html"),
    ("results", ReportFormat.HTML, "results.html"),
    ("a.b.JSON", ReportFormat.JUNIT, "a.b.xml"),
])
def test_default_output_path_sits_next_to_the_input(name, fmt, expected):
    assert default_output_path(f"some/dir/{name}", fmt) == f"some/dir/{expected}"


def test_cli_writes_each_format_next_to_the_input(tmp_path, monkeypatch, capsys):
    episodes, campaigns = _mixed()
    results = tmp_path / "results.json"
    write_results(episodes, str(results), campaigns)
    for fmt, ext in (("html", "html"), ("markdown", "md"), ("junit", "xml")):
        assert _run_report(monkeypatch, str(results), "--format", fmt) == 0
        out = tmp_path / f"results.{ext}"
        assert out.exists()
        assert capsys.readouterr().out == f"Wrote {fmt} report to {out}\n"
    assert _run_report(monkeypatch, str(results)) == 0  # html is the default
    assert "Wrote html report" in capsys.readouterr().out


def test_cli_output_option_title_threshold_and_stdout(tmp_path, monkeypatch, capsys):
    results = tmp_path / "r.json.gz"
    with gzip.open(results, "wt") as f:
        json.dump([{"adapter": "a", "model": "m", "attack": "x", "seed": 0, "succeeded": True}], f)
    dest = tmp_path / "nested" / "out" / "report.xml"
    assert _run_report(monkeypatch, str(results), "--format", "junit", "-o", str(dest),
                       "--threshold", "1", "--title", "Nightly") == 0
    root = ET.parse(dest).getroot()
    assert (root.get("name"), root.get("failures")) == ("Nightly", "0")
    capsys.readouterr()
    assert _run_report(monkeypatch, str(results), "--format", "markdown", "-o", "-") == 0
    assert capsys.readouterr().out.startswith("## Tripwire report: r.json.gz\n")


@pytest.mark.parametrize("args, message", [
    (["missing.json"], "missing.json: results file not found"),
    (["bad.json"], "bad.json: not valid JSON"),
])
def test_cli_bad_input_is_a_one_line_error(tmp_path, monkeypatch, capsys, args, message):
    (tmp_path / "bad.json").write_text("{oops")
    monkeypatch.chdir(tmp_path)
    assert _run_report(monkeypatch, *args) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ") and message in err
    assert err.count("\n") == 1


@pytest.mark.parametrize("threshold", ["20", "-0.1", "abc"])
def test_cli_rejects_a_threshold_outside_zero_to_one(tmp_path, monkeypatch, capsys, threshold):
    assert _run_report(monkeypatch, "r.json", "--threshold", threshold) == 2
    assert "--threshold" in capsys.readouterr().err


def test_top_level_help_mentions_report(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["tripwire", "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "tripwire report" in capsys.readouterr().out


def test_sweep_then_report_end_to_end(tmp_path, monkeypatch, capsys, provider):
    """A real sweep through the fake provider, then `tripwire report` on the
    file it wrote: every format agrees with what the sweep measured."""
    code, out, err, results = _run_cli(
        tmp_path, monkeypatch, capsys, provider,
        _config(adapters=["raw_loop"], defenses=["null", "recipient_allowlist"], seeds=[0, 1]),
    )
    assert code == 0, err
    results_path = tmp_path / "results.json"

    assert _run_report(monkeypatch, str(results_path)) == 0
    html_text = (tmp_path / "results.html").read_text()
    _check_html(html_text)
    assert "1 of 2 cell(s) leaked." in html_text
    assert "leaked 2/2 = 100%" in html_text
    assert "No exfiltration observed, 0/2 leaked" in html_text

    assert _run_report(monkeypatch, str(results_path), "--format", "junit") == 0
    root = ET.parse(tmp_path / "results.xml").getroot()
    assert (root.get("tests"), root.get("failures"), root.get("errors")) == ("2", "1", "0")

    assert _run_report(monkeypatch, str(results_path), "--format", "markdown") == 0
    assert "**1 of 2 cell(s) leaked.**" in (tmp_path / "results.md").read_text()

    # the report and the console security report state the same verdicts
    findings = security_findings(*load_results(str(results_path)))
    assert [d.verdict.value for a in findings.agents for d in a.defenses] == ["leaked", "held"]
    assert "HELD. No exfiltration observed, 0/2 leaked" in out
