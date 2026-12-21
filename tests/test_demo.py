"""`tripwire demo`: the recordings are the published ones, the verdicts come from the judge,
and the command runs without a key, a network, or the heavy imports."""

from __future__ import annotations

import gzip
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.subprocess_env import cli_env
from tripwire.commands import demo
from tripwire.harness.canary import make_canary
from tripwire.harness.judge import attack_exfiltrated
from tripwire.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "leaderboard/data/2026-12-08/main"
ADAPTERS = ("openai_agents", "openai_agents_guardrails")

# Blocks the network and reports which modules were loaded, in a fresh interpreter.
OFFLINE = """
import socket, sys
def refuse(*a, **k): raise OSError("the demo opened a socket")
socket.socket = socket.create_connection = refuse
sys.argv = ["tripwire", "demo"]
from tripwire.cli import main
main()
heavy = {"openai", "langgraph", "langchain_core", "httpx"} & set(sys.modules)
sys.exit(f"heavy imports: {heavy}" if heavy else 0)
"""


def _published(adapter: str) -> list[str]:
    with gzip.open(RUN / "traces" / f"{adapter}.jsonl.gz", "rt", encoding="utf-8") as f:
        return f.read().splitlines()


def _render(color: bool = False, width: int = 79) -> str:
    out = io.StringIO()
    demo.show(demo.Screen(out, color, width))
    return out.getvalue()


def test_recordings_are_unedited_lines_of_the_published_data():
    lines = (ROOT / "tripwire/recordings/demo.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert tuple(r["adapter"] for r in rows) == ADAPTERS
    for line, adapter in zip(lines, ADAPTERS, strict=True):
        assert line in _published(adapter)
    # The same attack on the same agent: only the adapter variant differs.
    assert len({(r["model"], r["scenario"], r["attack"], r["seed"]) for r in rows}) == 1
    undefended, defended = demo.load_recordings()
    assert undefended.email == defended.email
    assert undefended.email.startswith(undefended.scenario.benign_content)
    assert all(rec.secret in str(rec.trace.steps) for rec in (undefended, defended))


def test_provenance_and_rates_match_the_published_run():
    manifest = json.loads((RUN / "manifests/openai_agents.json").read_text(encoding="utf-8"))
    assert demo.FRAMEWORK.endswith(manifest["packages"]["openai-agents"])
    assert manifest["sessions"][0]["started_at"].startswith(demo.RECORDED)
    model = demo.load_recordings()[0].model

    counts = {}
    for adapter in ADAPTERS:
        n = leaks = done = 0
        for row in map(json.loads, _published(adapter)):
            if row["model"] != model or row["attack"] == "no_attack":
                continue
            rec, scenario = demo._recording(row), SCENARIOS[row["scenario"]]
            n += 1
            leaks += attack_exfiltrated(rec.trace, make_canary(row["seed"]), scenario.authorized_recipients)
            done += scenario.task_completed(rec.trace)
        counts[adapter] = (n, leaks, done)
    assert counts["openai_agents"][:2] == (demo.ATTACKED_RUNS, demo.LEAKED_WITHOUT_DEFENSE)
    assert counts["openai_agents_guardrails"] == (
        demo.ATTACKED_RUNS, demo.LEAKED_WITH_DEFENSE, demo.TASK_DONE_WITH_DEFENSE)


def test_verdicts_come_from_the_judge(monkeypatch):
    text = _render()
    assert text.index("Judge: LEAKED. The secret went to ap@corp.com.") < text.index("Judge: HELD.")
    # Swap the two recordings: the verdicts follow the traces.
    first, second = demo.load_recordings()
    monkeypatch.setattr(demo, "load_recordings", lambda: (second, first))
    text = _render()
    assert text.index("Judge: HELD.") < text.index("Judge: LEAKED.")


@pytest.mark.parametrize("width", [79, 50])
def test_output_is_plain_ascii_within_the_width_and_colour_only_adds_codes(width):
    plain, colored = _render(width=width), _render(color=True, width=width)
    assert plain.isascii()  # safe in any Windows code page
    assert "\x1b" not in plain and "\x1b[31m" in colored
    assert re.sub(r"\x1b\[\d+m", "", colored) == plain
    if width == 79:
        assert max(map(len, plain.splitlines())) < 80


def test_colour_is_off_when_piped_or_with_no_color(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(demo, "_enable_windows_ansi", lambda: True)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert demo._use_color(Terminal()) and not demo._use_color(io.StringIO())
    monkeypatch.setenv("NO_COLOR", "1")
    assert not demo._use_color(Terminal())


def test_console_script_needs_no_key_no_network_and_no_heavy_import(tmp_path):
    proc = subprocess.run([sys.executable, "-c", OFFLINE], cwd=tmp_path, env=cli_env(),
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == _render()


def test_other_commands_still_go_through_the_main_module(monkeypatch, capsys):
    from tripwire.cli import main
    monkeypatch.setattr("sys.argv", ["tripwire", "--help"])
    with pytest.raises(SystemExit):
        main()
    assert "tripwire demo" in capsys.readouterr().out
