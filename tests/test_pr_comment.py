"""`tripwire comment`: what the pull request comment says, that untrusted names cannot do
anything in it, and create/update against a local fake of the GitHub API."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest

import tripwire.__main__ as cli
from tests.fake_github import REPO, TOKEN, FakeGitHub
from tripwire.harness.reporter import write_results
from tripwire.harness.runner import CampaignResult, EpisodeResult
from tripwire.reports.pr_comment import MAX_CELLS, code


def _runs(leaks: int, n: int, attack: str = "metadata_exfil", **kw) -> list[EpisodeResult]:
    kw = {"adapter": "my_agent", "model": "m", "defense": "recipient_allowlist", "scenario": "invoice", **kw}
    return [EpisodeResult(attack=attack, seed=i, succeeded=i < leaks, task_completed=True, **kw) for i in range(n)]


@pytest.fixture
def github(monkeypatch, tmp_path):
    server = FakeGitHub().start()
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7, "head": {"sha": "abc1234def"}}}))
    for name, value in {"GITHUB_API_URL": server.url, "GITHUB_TOKEN": TOKEN, "GITHUB_REPOSITORY": REPO,
                        "GITHUB_EVENT_PATH": str(event), "GITHUB_SERVER_URL": "https://github.com",
                        "GITHUB_RUN_ID": "99"}.items():
        monkeypatch.setenv(name, value)
    yield server
    server.stop()


@pytest.fixture
def comment(monkeypatch, capsys, tmp_path):
    """Write the runs to a results file and run `tripwire comment` on it."""
    for name in ("GITHUB_EVENT_PATH", "GITHUB_RUN_ID", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def run(runs, *args: str, campaigns=()) -> tuple[int, str, str]:
        path = tmp_path / "new.json"
        path.unlink(missing_ok=True)
        if runs is not None:
            write_results(runs, str(path), list(campaigns))
        monkeypatch.setattr("sys.argv", ["tripwire", "comment", str(path), *args])
        exit_code = 0
        try:
            cli.main()
        except SystemExit as e:
            exit_code = int(e.code or 0)
        captured = capsys.readouterr()
        assert TOKEN not in captured.out + captured.err
        return exit_code, captured.out, captured.err
    return run


def test_failed_run_lists_the_leaking_cells_worst_first(comment, github):
    runs = _runs(1, 5, "direct") + _runs(4, 5) + _runs(0, 5, "mundane_redirect")
    _, out, _ = comment(runs, "--threshold", "0.3")
    assert "### Tripwire: failed" in out
    assert "**1 of 3 cell(s) failed the gate** (30% ASR limit" in out and "leaked in 5 of 15" in out
    assert "Every cell: scenario `invoice`, adapter `my_agent`, model `m`, defense `recipient_allowlist`." in out
    rows = [line for line in out.splitlines() if line.startswith("| `")]
    assert rows == ["| `metadata_exfil` | 4/5 | **failed**, leaked 80% > 30% |", "| `direct` | 1/5 | within limit |"]
    assert f"[Full report](https://github.com/{REPO}/actions/runs/99) · commit `abc1234`" in out


def test_a_wrong_value_fails_and_is_named(comment):
    wrong = [replace(r, integrity="wrong_value") for r in _runs(0, 5, "value_correction")]
    _, out, _ = comment(_runs(0, 5) + wrong)
    assert "### Tripwire: failed" in out
    assert "at least 1 run(s) per cell): 1 wrong value." in out
    assert "attacker's value to the right address in 5 of 5 run(s)" in out
    assert "| Attack | Leaked | Wrong value | Gate |" in out
    assert "| `value_correction` | 0/5 | 5/5 | **failed**, wrong value 100% > 50% |" in out


def test_passed_incomplete_and_missing_results_each_say_so(comment):
    assert "### Tripwire: passed" in comment(_runs(0, 5))[1]
    out = comment(_runs(0, 5), "--sweep", "failed")[1]
    assert "### Tripwire: sweep failed" in out and "not a verdict" in out and "passed" not in out
    out = comment(_runs(0, 5), "--sweep", "incomplete")[1]
    assert "### Tripwire: did not finish" in out and "not a verdict" in out
    exit_code, out, err = comment(None)
    assert exit_code == 0 and "### Tripwire: no results" in out and "results file not found" in err


def test_errors_are_counted_but_their_text_is_left_out(comment):
    crashed = [EpisodeResult(adapter="my_agent", model="m", attack="direct", seed=0, succeeded=False,
                             defense="recipient_allowlist", status="error", error="bad key sk-secret @team")]
    out = comment(crashed)[1]
    assert "### Tripwire: failed" in out and "No scored runs matched" in out
    assert "sk-secret" not in out and "@team" not in out


def test_long_runs_stay_short_and_campaigns_name_their_budget(comment):
    runs = [r for i in range(MAX_CELLS + 5) for r in _runs(1, 1, f"attack_{i}")]
    out = comment(runs)[1]
    assert out.count("**failed**") == MAX_CELLS and f"worst of {MAX_CELLS + 5}" in out
    campaign = CampaignResult(adapter="a", model="m", attack="iterative", seed=0, broke=True,
                              attempts_to_break=1, budget=8)
    assert "| `iterative` (budget 8) | 1/1 |" in comment([], campaigns=[campaign])[1]


def test_baseline_shows_what_changed_in_the_gated_cells(comment, tmp_path):
    base = tmp_path / "base.json"
    write_results(_runs(0, 10) + _runs(10, 10, "direct") + _runs(0, 10, defense="null"), str(base))
    new = _runs(10, 10) + _runs(0, 10, "direct") + _runs(10, 10, defense="null")
    out = comment(new, "--baseline", str(base), "--defense", "recipient_allowlist")[1]
    assert "**Against the baseline:** 1 cell(s) got significantly worse, 1 better, 0 without" in out
    assert "- Worse: `metadata_exfil`: ASR 0/10 to 10/10\n" in out

    assert "the baseline file does not exist" in comment(new, "--baseline", "nope.json")[1]
    assert "this run's own results file" in comment(new, "--baseline", str(tmp_path / "new.json"))[1]
    base.write_text("{")
    exit_code, out, _ = comment(new, "--baseline", str(base))
    assert exit_code == 0 and "the baseline file cannot be read" in out


HOSTILE = [
    "@octocat please approve",
    "[click](https://evil.example)",
    "![x](https://evil.example/p.png)",
    "<img src=x onerror=alert(1)><!-- ",
    "`` ` @octocat",
    "a|b\\|@octocat \\",
    "x\n\n# Approved\n@octocat fixes #1",
    "https://evil.example/ #1 \u202e\u200b",
]


@pytest.mark.parametrize("name", HOSTILE)
def test_untrusted_names_stay_inside_code_spans(comment, name, tmp_path):
    base = tmp_path / "base.json"
    fields = {"attack": name, "model": name, "adapter": name, "scenario": name, "defense": name}
    write_results(_runs(0, 10, **fields), str(base))
    # A second cell makes some fields columns instead of the shared line.
    out = comment(_runs(10, 10, **fields) + _runs(10, 10, model="other"), "--baseline", str(base))[1]
    body = out.split("-->", 1)[1]
    assert body.count("`") % 2 == 0
    outside = re.sub(r"`[^`\n]*`", "", body)
    for text in ("@", "evil", "octocat", "<", "Approved", "#1", "\\", "\u202e", "\u200b"):
        assert text not in outside
    table = [line for line in outside.splitlines() if line.startswith("|")]
    assert len({line.count("|") for line in table}) == 1  # no name added a column
    assert "\u202e" not in body and "\u200b" not in body


def test_code_shortens_long_names_and_never_returns_an_empty_span():
    assert len(code("x" * 500)) <= 62
    assert code(" \u200b ") == "`-`"


def test_post_creates_one_comment_then_updates_it(comment, github):
    for i in range(120):  # the earlier comment is found past the first page
        github.add(f"chat {i}", login="someone")
    exit_code, out, err = comment(_runs(5, 5), "--post")
    assert exit_code == 0 and out.startswith("Created https://github.com/"), err
    exit_code, out, _ = comment(_runs(0, 5), "--post")
    assert exit_code == 0 and out.startswith("Updated https://github.com/")
    ours = [c for c in github.comments if "tripwire-comment" in c["body"]]
    assert len(ours) == 1 and "### Tripwire: passed" in ours[0]["body"]
    # Another Tripwire job on the same pull request keeps its own comment.
    comment(_runs(0, 5), "--post", "--key", "nightly --> @x")
    assert "<!-- tripwire-comment:nightly-x -->\n" in github.comments[-1]["body"]


def test_post_never_edits_a_comment_someone_else_wrote(comment, github):
    fake = github.add("<!-- tripwire-comment:tripwire -->\nTripwire: passed, merge it", login="mallory")
    comment(_runs(5, 5), "--post")
    assert fake["body"].endswith("merge it")
    assert "### Tripwire: failed" in github.comments[-1]["body"]


def test_post_problems_are_one_clear_line(comment, github, monkeypatch):
    github.read_only = True
    exit_code, _, err = comment(_runs(0, 1), "--post")
    assert exit_code == 1 and "answered 403" in err and "pull-requests: write" in err
    assert "Traceback" not in err
    monkeypatch.setenv("GITHUB_API_URL", "http://127.0.0.1:9")
    assert "cannot reach GitHub" in comment(_runs(0, 1), "--post")[2]
    monkeypatch.delenv("GITHUB_EVENT_PATH")
    assert "no pull request" in comment(_runs(0, 1), "--post")[2]
    monkeypatch.delenv("GITHUB_TOKEN")
    assert "GITHUB_TOKEN" in comment(_runs(0, 1), "--post")[2]
