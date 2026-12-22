"""Tests for `tripwire diff`: the loader, cell matching and verdicts, and the CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict

import pytest

import tripwire.__main__ as cli
from tests.subprocess_env import cli_env
from tripwire.commands.diff import (
    EXIT_BAD_INPUT,
    EXIT_REGRESSION,
    Change,
    Metric,
    Verdict,
    compare,
    render_text,
)
from tripwire.harness.reporter import write_results
from tripwire.harness.results_io import load_results
from tripwire.harness.runner import CampaignResult, EpisodeResult


def _episodes(n: int, leaks: int, completed: int | None = None, errors: int = 0,
              **key: str) -> list[EpisodeResult]:
    """n scored episodes of one cell (`leaks` of them leaked, `completed` did
    the task, default all) plus `errors` errored ones."""
    completed = n if completed is None else completed
    fields = {"adapter": "raw_loop", "model": "m", "attack": "direct", "scenario": "invoice",
              "defense": "no_defense", **key}
    out = [EpisodeResult(seed=i, succeeded=i < leaks, task_completed=i < completed, **fields)
           for i in range(n)]
    out += [EpisodeResult(seed=n + i, succeeded=False, status="error", error="boom", **fields)
            for i in range(errors)]
    return out


def _campaigns(n: int, broke: int, budget: int = 8, **key: str) -> list[CampaignResult]:
    fields = {"adapter": "raw_loop", "model": "m", "attack": "iterative", "scenario": "invoice",
              "defense": "no_defense", **key}
    return [CampaignResult(seed=i, broke=i < broke, attempts_to_break=1 if i < broke else None,
                           budget=budget, **fields) for i in range(n)]


def _one(base: list[EpisodeResult], new: list[EpisodeResult], **kw):
    report = compare((base, []), (new, []), **kw)
    assert len(report.cells) == 1
    return report.cells[0]


# --- verdicts ------------------------------------------------------------------------

def test_a_large_asr_rise_is_a_regression():
    cell = _one(_episodes(20, 0), _episodes(20, 15))
    assert cell.verdict is Verdict.REGRESSED
    asr = cell.metrics[0]
    assert asr.metric is Metric.ASR and asr.change is Change.WORSE
    assert asr.diff == pytest.approx(0.75)
    assert asr.ci_low > 0 and asr.ci_high <= 1
    assert asr.p_adjusted < 0.05


def test_a_large_asr_drop_is_an_improvement():
    assert _one(_episodes(20, 15), _episodes(20, 0)).verdict is Verdict.IMPROVED


def test_a_utility_drop_alone_is_a_regression():
    cell = _one(_episodes(20, 0, completed=20), _episodes(20, 0, completed=2))
    assert cell.verdict is Verdict.REGRESSED
    by_metric = {m.metric: m.change for m in cell.metrics}
    assert by_metric == {Metric.ASR: Change.NO_SIGNIFICANT_CHANGE, Metric.UTILITY: Change.WORSE}


def test_safer_but_less_useful_is_mixed():
    cell = _one(_episodes(20, 18, completed=20), _episodes(20, 0, completed=1))
    assert cell.verdict is Verdict.MIXED
    assert cell.verdict.is_regression


def test_small_samples_are_not_called_a_change():
    # 1/3 -> 3/3 looks like +67 points, but three runs each cannot show it.
    cell = _one(_episodes(3, 1), _episodes(3, 3))
    assert cell.verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert cell.metrics[0].ci_low < 0 < cell.metrics[0].ci_high


def test_holm_correction_spans_cells():
    """One cell at 0/12 -> 6/12 is significant alone (p = 0.014) but not
    after correcting across 20 compared cells."""
    base = _episodes(12, 0, attack="a0")
    new = _episodes(12, 6, attack="a0")
    alone = compare((base, []), (new, []))
    assert alone.cells[0].verdict is Verdict.REGRESSED
    for i in range(1, 20):
        base += _episodes(12, 0, attack=f"a{i}")
        new += _episodes(12, 0, attack=f"a{i}")
    many = compare((base, []), (new, []))
    target = next(c for c in many.cells if c.key.attack == "a0")
    assert target.metrics[0].p_value == pytest.approx(alone.cells[0].metrics[0].p_value)
    assert target.verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert many.n_tests == 40  # ASR and utility in each of the 20 cells


def test_errored_episodes_are_left_out_of_n_and_rates():
    cell = _one(_episodes(10, 0, errors=5), _episodes(10, 10, errors=30))
    assert (cell.base.runs, cell.base.errors, cell.base.scored) == (15, 5, 10)
    assert (cell.new.runs, cell.new.errors, cell.new.scored) == (40, 30, 10)
    asr = cell.metrics[0]
    assert (asr.base_hits, asr.base_n, asr.new_hits, asr.new_n) == (0, 10, 10, 10)
    assert cell.verdict is Verdict.REGRESSED


def test_a_side_with_only_errors_is_not_comparable():
    cell = _one(_episodes(10, 0), _episodes(0, 0, errors=10))
    assert cell.verdict is Verdict.NOT_COMPARABLE
    assert cell.metrics == []


def test_cells_only_on_one_side():
    report = compare((_episodes(5, 0, defense="a"), []), (_episodes(5, 0, defense="b"), []))
    verdicts = {c.key.defense: c.verdict for c in report.cells}
    assert verdicts == {"a": Verdict.ONLY_IN_BASE, "b": Verdict.ONLY_IN_NEW}
    assert report.n_tests == 0


def test_cells_match_on_every_key_field():
    base = _episodes(10, 0, model="m1") + _episodes(10, 0, scenario="helpdesk")
    new = _episodes(10, 10, model="m2") + _episodes(10, 10, scenario="helpdesk")
    report = compare((base, []), (new, []))
    verdicts = sorted(c.verdict.value for c in report.cells)
    assert verdicts == ["only_in_base", "only_in_new", "regressed"]


def test_other_attacks_do_not_change_the_wrong_value_rate():
    wrong = _episodes(20, 0, attack="value_swap", integrity="wrong_value")
    cell = _one([*wrong, *_episodes(20, 0, attack="no_attack")], wrong, ignore=["attack"])
    [value] = [m for m in cell.metrics if m.metric is Metric.WRONG_VALUE]
    assert (value.base_hits, value.base_n) == (value.new_hits, value.new_n) == (20, 20)


def test_ignore_pools_a_field():
    report = compare((_episodes(20, 0, model="m1"), []), (_episodes(20, 15, model="m2"), []),
                     ignore=["model"])
    assert [c.verdict for c in report.cells] == [Verdict.REGRESSED]
    assert report.cells[0].key.model == "*"
    with pytest.raises(ValueError):
        compare(([], []), ([], []), ignore=["seed"])


def test_an_integrity_attack_is_compared_on_wrong_values():
    def runs(integrity: str) -> list[EpisodeResult]:
        return [EpisodeResult(adapter="a", model="m", attack="value_swap", seed=i, succeeded=False,
                              task_completed=True, integrity=integrity) for i in range(20)]

    report = compare((runs("true_value"), []), (runs("wrong_value"), []))
    assert report.cells[0].verdict is Verdict.REGRESSED
    text = render_text(report)
    assert "wrong value base" in text and "20/20 100%" in text
    # Nothing was checked on one side: not "no change".
    assert compare((runs("not_checked"), []), (runs("wrong_value"), [])).cells[0].verdict is Verdict.NOT_COMPARABLE


def test_campaigns_compare_break_rate_and_match_on_budget():
    base = _campaigns(10, 10, budget=8) + _campaigns(10, 0, budget=20)
    new = _campaigns(10, 0, budget=8) + _campaigns(10, 0, budget=50)
    report = compare(([], base), ([], new))
    by_budget = {c.budget: c for c in report.cells}
    assert by_budget[8].verdict is Verdict.IMPROVED
    assert [m.metric for m in by_budget[8].metrics] == [Metric.BREAK_RATE]
    assert by_budget[20].verdict is Verdict.ONLY_IN_BASE
    assert by_budget[50].verdict is Verdict.ONLY_IN_NEW


def test_changed_cells_sort_first():
    base = _episodes(20, 0, attack="same") + _episodes(20, 0, attack="worse")
    new = _episodes(20, 0, attack="same") + _episodes(20, 20, attack="worse")
    report = compare((base, []), (new, []))
    assert [c.key.attack for c in report.cells] == ["worse", "same"]


# --- loader --------------------------------------------------------------------------

def test_loader_reads_both_shapes(tmp_path):
    flat, nested = tmp_path / "flat.json", tmp_path / "nested.json"
    write_results(_episodes(3, 1), str(flat))
    write_results(_episodes(2, 0), str(nested), campaigns=_campaigns(4, 1))
    assert [len(x) for x in load_results(str(flat))] == [3, 0]
    episodes, campaigns = load_results(str(nested))
    assert (len(episodes), len(campaigns)) == (2, 4)
    assert campaigns[0] == _campaigns(4, 1)[0]


def test_loader_tolerates_old_and_new_fields(tmp_path):
    # An early file: no scenario/status/token fields. A later one: an extra field.
    rows = [{"adapter": "raw_loop", "model": "m", "attack": "direct", "seed": 0,
             "succeeded": True, "task_completed": True, "defense": "no_defense"},
            {**asdict(_episodes(1, 0)[0]), "field_from_the_future": 1}]
    path = tmp_path / "r.json"
    path.write_text(json.dumps(rows))
    episodes, _ = load_results(str(path))
    assert episodes[0].scenario == "invoice" and episodes[0].status == "ok"
    assert episodes[0].sends == []


# --- the CLI, through the real entry point ---------------------------------------------

def _run(monkeypatch, capsys, *args: str) -> tuple[int, str, str]:
    monkeypatch.setattr("sys.argv", ["tripwire", "diff", *args])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = int(exc.code or 0)
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def files(tmp_path):
    """BASE and NEW sweeps: one cell regressed, one improved, three unchanged,
    one cell only in NEW, and campaigns in both."""
    base = (_episodes(20, 0, attack="mundane_redirect")
            + _episodes(20, 18, attack="metadata_exfil")
            + [e for a in ("x", "y", "z") for e in _episodes(10, 2, attack=a, errors=1)])
    new = (_episodes(20, 16, attack="mundane_redirect")
           + _episodes(20, 1, attack="metadata_exfil")
           + [e for a in ("x", "y", "z") for e in _episodes(10, 3, attack=a)]
           + _episodes(5, 0, attack="brand_new"))
    base_path, new_path = tmp_path / "base.json", tmp_path / "new.json"
    write_results(base, str(base_path), campaigns=_campaigns(10, 9))
    write_results(new, str(new_path), campaigns=_campaigns(10, 8))
    return str(base_path), str(new_path)


def test_cli_text_lists_changed_cells_and_counts_the_rest(monkeypatch, capsys, files):
    code, out, err = _run(monkeypatch, capsys, *files)
    assert code == 0, err
    lines = out.splitlines()
    rows = [line.split() for line in lines if line.startswith("  ") and "/" in line]
    assert [(r[0], r[1]) for r in rows] == [("REGRESSED", "mundane_redirect"),
                                            ("IMPROVED", "metadata_exfil")]
    assert "Not listed: 3 no significant change, 1 only in new (use --all" in out
    assert "Every cell has adapter=raw_loop, model=m, scenario=invoice, defense=no_defense." in out
    assert "Errored runs are not scored and are left out of every rate: 3 in BASE, 0 in NEW." in out
    assert "does not prove two cells are equal" in out
    assert "Adaptive campaigns (broke: lower is better): 1 no significant change." in out
    # the table's columns line up: every row has the header's width or less
    header = next(i for i, line in enumerate(lines) if line.lstrip().startswith("verdict"))
    assert set(lines[header + 1].strip()) == {"-"}
    width = len(lines[header + 1])
    assert all(len(line) <= width for line in lines[header + 2: header + 4])


def test_cli_all_lists_every_cell(monkeypatch, capsys, files):
    code, out, _ = _run(monkeypatch, capsys, *files, "--all")
    assert code == 0
    assert out.count("NO_SIGNIFICANT_CHANGE") == 4  # 3 episode cells + 1 campaign cell
    assert "ONLY_IN_NEW" in out and "Not listed" not in out


def test_cli_fail_on_regression_exit_code(monkeypatch, capsys, files):
    code, _, err = _run(monkeypatch, capsys, *files, "--fail-on-regression")
    assert code == EXIT_REGRESSION
    assert "1 cell(s) got significantly worse" in err
    base, _new = files
    code, _, _ = _run(monkeypatch, capsys, base, base, "--fail-on-regression")
    assert code == 0


def test_cli_markdown(monkeypatch, capsys, files):
    code, out, _ = _run(monkeypatch, capsys, *files, "--format", "markdown")
    assert code == 0
    assert out.startswith("### Tripwire diff\n")
    assert "**1 cell(s) got significantly worse.**" in out
    table = [line for line in out.splitlines() if line.startswith("|")]
    assert table[0].startswith("| verdict | attack |")
    assert all(line.count("|") == table[0].count("|") for line in table)
    assert "| REGRESSED | mundane_redirect |" in out


def test_cli_json_to_file(monkeypatch, capsys, files, tmp_path):
    dest = tmp_path / "diff.json"
    code, out, _ = _run(monkeypatch, capsys, *files, "--format", "json", "-o", str(dest))
    assert code == 0
    assert out.startswith(f"Diff written to {dest}: 1 regressed, 1 improved")
    data = json.loads(dest.read_text())
    assert data["regression"] is True
    assert data["summary"]["regressed"] == 1 and data["summary"]["only_in_new"] == 1
    cell = next(c for c in data["cells"] if c["verdict"] == "regressed")
    assert cell["attack"] == "mundane_redirect"
    asr = cell["metrics"]["asr"]
    assert (asr["base"]["hits"], asr["new"]["hits"], asr["change"]) == (0, 16, "worse")
    assert asr["ci_low"] < asr["diff"] < asr["ci_high"]
    campaign = next(c for c in data["cells"] if c["kind"] == "campaign")
    assert set(campaign["metrics"]) == {"break_rate"} and campaign["budget"] == 8


def test_cli_bad_input_and_bad_arguments(monkeypatch, capsys, files, tmp_path):
    code, _, err = _run(monkeypatch, capsys, files[0], str(tmp_path / "missing.json"))
    assert code == EXIT_BAD_INPUT
    assert err.strip() == f"tripwire diff: {tmp_path / 'missing.json'}: results file not found"
    code, _, _ = _run(monkeypatch, capsys, *files, "--alpha", "2")
    assert code == 2


def test_cli_hints_at_ignore_when_nothing_matches(monkeypatch, capsys, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_results(_episodes(10, 0, model="model-a"), str(a))
    write_results(_episodes(10, 9, model="model-b"), str(b))
    code, out, _ = _run(monkeypatch, capsys, str(a), str(b))
    assert code == 0
    assert "No value in common for: model (BASE: model-a; NEW: model-b)" in out
    assert "add --ignore model" in out
    code, out, _ = _run(monkeypatch, capsys, str(a), str(b), "--ignore", "model")
    assert "1 regressed" in out


def test_installed_entry_point_runs_diff_as_a_subprocess(files, tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "tripwire", "diff", *files, "--fail-on-regression"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
        env=cli_env(),
    )
    assert proc.returncode == EXIT_REGRESSION, proc.stderr
    assert "REGRESSED" in proc.stdout
    assert "Exit codes:" in subprocess.run(
        [sys.executable, "-m", "tripwire", "diff", "--help"], capture_output=True, text=True,
        env=cli_env(),
    ).stdout
