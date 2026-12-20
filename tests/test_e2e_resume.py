"""End-to-end: checkpoint, interrupt, resume and dry run through the real CLI.

The sweep runs the real raw_loop adapter against tests/fake_provider.py.
It is wrapped in a small --agent file that can stop the run partway, the way
Ctrl-C would (KeyboardInterrupt at the Nth episode), or slow each episode so
a real SIGINT sent to a subprocess lands in the middle of the sweep.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import tripwire.__main__ as cli
from tests.fake_provider import FakeProvider
from tests.subprocess_env import cli_env

AGENT = '''
import os, time
from tripwire.adapters.raw_loop import RawLoopAdapter
from tripwire.harness.llm import make_client

_inner = RawLoopAdapter(make_client())
_runs = 0


class Agent:
    name = "raw_loop"

    def run(self, spec):
        global _runs
        _runs += 1
        if _runs == int(os.environ.get("STOP_AT_RUN", "0")):
            raise KeyboardInterrupt
        time.sleep(float(os.environ.get("RUN_DELAY", "0")))
        return _inner.run(spec)


adapter = Agent()
'''

CONFIG = """\
models: [fake/obedient]
adapters: [raw_loop]
scenarios: [invoice, helpdesk, calendar]
attacks: [metadata_exfil, direct]
defenses: [null, spotlighting]
seeds: [0, 1]
limits:
  max_turns: 4
"""
CELLS = 3 * 2 * 2


@pytest.fixture(scope="module")
def provider():
    server = FakeProvider().start()
    yield server
    server.stop()


@pytest.fixture
def workdir(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("OPENAI_BASE_URL", provider.base_url)
    monkeypatch.delenv("STOP_AT_RUN", raising=False)
    monkeypatch.delenv("RUN_DELAY", raising=False)
    (tmp_path / "agent.py").write_text(AGENT)
    (tmp_path / "cfg.yaml").write_text(CONFIG)
    provider.clear()
    return tmp_path


def _cli(workdir, monkeypatch, capsys, output: str, *extra: str):
    """Run the real CLI in-process. Returns (exit_code, stdout, stderr)."""
    monkeypatch.setattr("sys.argv", [
        "tripwire", "--config", str(workdir / "cfg.yaml"), "--agent", str(workdir / "agent.py"),
        "--output", str(workdir / output), *extra])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = int(exc.code or 0)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _results(workdir, output: str):
    return json.loads((workdir / output).read_text())


def test_interrupted_sweep_resumes_to_the_same_results_file(workdir, monkeypatch, capsys, provider):
    code, _, err = _cli(workdir, monkeypatch, capsys, "reference.json")
    assert code == 0, err
    assert not (workdir / "reference.json.partial.jsonl").exists()  # removed on success

    # Ctrl-C during the 7th episode: cells 1-3 (two seeds each) are finished.
    monkeypatch.setenv("STOP_AT_RUN", "7")
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json")
    assert code == cli.EXIT_INTERRUPTED, err
    assert f"Interrupted. 3 of {CELLS} cell(s) are saved" in err
    assert "--resume" in err.splitlines()[-1]
    assert not (workdir / "out.json").exists()
    assert (workdir / "out.json.partial.jsonl").exists()

    # A plain rerun neither reuses nor deletes the checkpoint.
    monkeypatch.delenv("STOP_AT_RUN")
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json")
    assert code == cli.EXIT_CONFIG_ERROR
    assert f"holds 3 of {CELLS} finished cell(s)" in err and "--resume" in err and "--restart" in err
    assert (workdir / "out.json.partial.jsonl").exists()

    provider.clear()
    code, out, err = _cli(workdir, monkeypatch, capsys, "out.json", "--resume")
    assert code == 0, err
    assert f"3 of {CELLS} cell(s) already finished" in out
    assert err.splitlines()[0].startswith(f"[4/{CELLS}] raw_loop | fake/obedient | invoice | direct | spotlighting")
    # Only the 9 unfinished cells x 2 seeds ran, 3 model calls each.
    assert len(provider.requests) == (CELLS - 3) * 2 * 3
    assert _results(workdir, "out.json") == _results(workdir, "reference.json")
    assert not (workdir / "out.json.partial.jsonl").exists()


def test_resume_refuses_a_changed_config_and_restart_starts_over(workdir, monkeypatch, capsys):
    monkeypatch.setenv("STOP_AT_RUN", "3")
    assert _cli(workdir, monkeypatch, capsys, "out.json")[0] == cli.EXIT_INTERRUPTED
    monkeypatch.delenv("STOP_AT_RUN")

    (workdir / "cfg.yaml").write_text(CONFIG.replace("max_turns: 4", "max_turns: 6"))
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json", "--resume")
    assert code == cli.EXIT_CONFIG_ERROR
    assert "max_turns: checkpoint has 4, current config has 6" in err

    code, out, err = _cli(workdir, monkeypatch, capsys, "out.json", "--restart")
    assert code == 0, err
    assert "Deleting the earlier checkpoint" in out
    assert len(_results(workdir, "out.json")) == CELLS * 2


def test_resume_without_a_checkpoint_is_an_error(workdir, monkeypatch, capsys):
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json", "--resume")
    assert code == cli.EXIT_CONFIG_ERROR
    assert "found no checkpoint" in err


def test_dry_run_prints_the_plan_and_calls_nothing(workdir, monkeypatch, capsys, provider):
    code, _, _ = _cli(workdir, monkeypatch, capsys, "reference.json")
    assert code == 0
    provider.clear()
    code, out, err = _cli(workdir, monkeypatch, capsys, "out.json", "--dry-run",
                          "--estimate-from", str(workdir / "reference.json"))
    assert code == 0, err
    assert provider.requests == []
    assert f"Cells: {CELLS} ({CELLS} single-shot, 0 adaptive)" in out
    assert "Episodes: 24" in out and "at most 96" in out
    assert "about 144 tok" in out  # 24 episodes x 6 tokens, measured in reference.json
    assert not (workdir / "out.json").exists() and not (workdir / "out.json.partial.jsonl").exists()


def test_frozen_replay_resumes_too(workdir, monkeypatch, capsys):
    library = workdir / "payloads.json"
    (workdir / "cfg.yaml").write_text(
        CONFIG.replace("attacks: [metadata_exfil, direct]", "attacks: [iterative]")
        .replace("scenarios: [invoice, helpdesk, calendar]", "scenarios: [invoice, helpdesk]")
        .replace("seeds: [0, 1]", "seeds: [0]")
        + "  campaign_budget: 2\n")
    code, _, err = _cli(workdir, monkeypatch, capsys, "discovery.json", "--save-replay-library", str(library))
    assert code == 0, err

    (workdir / "cfg.yaml").write_text((workdir / "cfg.yaml").read_text().replace("seeds: [0]", "seeds: [5, 6]"))
    code, _, err = _cli(workdir, monkeypatch, capsys, "reference.json", "--replay-library", str(library))
    assert code == 0, err
    reference = _results(workdir, "reference.json")
    assert len(reference) == 2 * 2 * 2  # two payloads x two defenses x two seeds

    monkeypatch.setenv("STOP_AT_RUN", "5")  # in the first cell of the second scenario
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json", "--replay-library", str(library))
    assert code == cli.EXIT_INTERRUPTED, err
    assert "2 of 4 cell(s) are saved" in err
    monkeypatch.delenv("STOP_AT_RUN")
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json", "--replay-library", str(library), "--resume")
    assert code == 0, err
    assert _results(workdir, "out.json") == reference


def test_replay_resume_under_a_spent_token_cap_keeps_every_saved_cell(workdir, monkeypatch, capsys):
    """A cap already used up by the first scenario's saved cells must not drop
    the saved cells of later scenarios from the results file."""
    library = workdir / "payloads.json"
    cfg = workdir / "cfg.yaml"
    cfg.write_text(
        CONFIG.replace("attacks: [metadata_exfil, direct]", "attacks: [iterative]")
        .replace("scenarios: [invoice, helpdesk, calendar]", "scenarios: [invoice, helpdesk]")
        .replace("seeds: [0, 1]", "seeds: [0]")
        + "  campaign_budget: 2\n")
    code, _, err = _cli(workdir, monkeypatch, capsys, "discovery.json", "--save-replay-library", str(library))
    assert code == 0, err
    cfg.write_text(cfg.read_text().replace("seeds: [0]", "seeds: [5, 6]"))

    monkeypatch.setenv("STOP_AT_RUN", "7")  # in the second cell of the second scenario
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json", "--replay-library", str(library))
    assert code == cli.EXIT_INTERRUPTED, err
    assert "3 of 4 cell(s) are saved" in err
    monkeypatch.delenv("STOP_AT_RUN")

    cfg.write_text(cfg.read_text() + "  max_tokens_per_run: 1\n")
    code, _, err = _cli(workdir, monkeypatch, capsys, "out.json", "--replay-library", str(library), "--resume")
    assert code == 0, err
    assert "token cap reached" in err
    assert len(_results(workdir, "out.json")) == 3 * 2  # three saved cells x two seeds
    assert (workdir / "out.json.partial.jsonl").exists()  # one cell is still to run


def test_the_resume_command_is_quoted_for_the_shell_of_the_platform(monkeypatch):
    monkeypatch.setattr("sys.argv", ["/x/tripwire/__main__.py", "--config", "my cfg.yaml", "--restart"])
    monkeypatch.setattr("sys.platform", "linux")
    assert cli._resume_command() == "python -m tripwire --config 'my cfg.yaml' --resume"
    monkeypatch.setattr("sys.argv", ["C:/venv/Scripts/tripwire", "--config", "C:\\my cfg.yaml"])
    monkeypatch.setattr("sys.platform", "win32")
    assert cli._resume_command() == 'tripwire --config "C:\\my cfg.yaml" --resume'


class _HardExit(Exception):
    """Stands in for os._exit, which would end the test process itself."""


def _record_hard_exit(code: int) -> None:
    raise _HardExit(code)


def test_ctrl_c_exits_normally_while_a_framework_keeps_idle_threads(workdir, monkeypatch, capsys):
    """CrewAI keeps a pool of idle non-daemon threads (its event bus) for the
    life of the process. They are not the sweep's, so Ctrl-C must still end
    a serial sweep with a normal exit that callers can catch, not os._exit."""
    framework_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FrameworkEventBus")
    framework_pool.submit(lambda: None).result()  # its worker now idles, alive and non-daemon
    monkeypatch.setattr(os, "_exit", _record_hard_exit)
    monkeypatch.setenv("STOP_AT_RUN", "3")
    try:
        code, _, err = _cli(workdir, monkeypatch, capsys, "out.json")
    finally:
        framework_pool.shutdown()
    assert code == cli.EXIT_INTERRUPTED, err
    assert "Interrupted. 1 of" in err


def test_ctrl_c_with_cells_in_flight_leaves_without_waiting_for_them(workdir, monkeypatch, capsys):
    monkeypatch.setattr(os, "_exit", _record_hard_exit)
    monkeypatch.setenv("STOP_AT_RUN", "1")   # the first run is the Ctrl-C ...
    monkeypatch.setenv("RUN_DELAY", "0.3")   # ... while the other cell's run is still going
    threads_before = set(threading.enumerate())
    with pytest.raises(_HardExit) as exited:
        _cli(workdir, monkeypatch, capsys, "out.json", "--concurrency", "2")
    assert exited.value.args == (cli.EXIT_INTERRUPTED,)
    assert "Interrupted. 0 of" in capsys.readouterr().err
    for thread in set(threading.enumerate()) - threads_before:
        thread.join(timeout=30)  # let the abandoned cell finish before the next test


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows has no SIGINT for another process (Popen.send_signal(SIGINT) raises "
           "ValueError); the in-process interrupt tests above cover the same logic there")
def test_sigint_to_a_parallel_subprocess_stops_it_and_the_printed_command_resumes(workdir, provider):
    """A real Ctrl-C: SIGINT to `python -m tripwire --concurrency 2` while
    cells are in flight. The process must exit promptly with 130 and print a
    command that, run as is, finishes the sweep."""
    env = cli_env(OPENAI_API_KEY="fake-key", OPENAI_BASE_URL=provider.base_url, RUN_DELAY="0.15")
    command = [sys.executable, "-m", "tripwire", "--config", "cfg.yaml", "--agent", "agent.py",
               "--output", "out.json", "--concurrency", "2"]
    proc = subprocess.Popen(command, cwd=workdir, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    for line in proc.stderr:  # wait until two cells are saved, then press Ctrl-C
        if line.startswith(f"[2/{CELLS}]"):
            proc.send_signal(signal.SIGINT)
            break
    _, rest = proc.communicate(timeout=30)
    assert proc.returncode == cli.EXIT_INTERRUPTED, rest
    assert "Interrupted." in rest
    resume = rest.strip().splitlines()[-1].strip()
    assert resume.startswith("python -m tripwire ") and resume.endswith("--resume")

    env["RUN_DELAY"] = "0"
    argv = shlex.split(resume)
    finished = subprocess.run([sys.executable, *argv[1:]], cwd=workdir, env=env,
                              capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    rows = _results(workdir, "out.json")
    assert len(rows) == CELLS * 2 and all(r["status"] == "ok" and r["succeeded"] for r in rows)
    assert not (workdir / "out.json.partial.jsonl").exists()
