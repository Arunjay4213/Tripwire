"""Testing an MCP agent end to end: the real CLI, the real MCP bridge, and scripted
agent processes that speak MCP through the official SDK (scripted_mcp_agent.py)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from tests.subprocess_env import REPO, cli_env
from tripwire.adapters.mcp_adapter import MISSING_SDK
from tripwire.agent_process import AgentExit, run_agent
from tripwire.defenses.base import NoDefense
from tripwire.defenses.recipient_allowlist import RecipientAllowlist
from tripwire.mcp_agent.episode_server import EpisodeServer, Exposure
from tripwire.mcp_agent.launch import TEMPLATES, custom_template, prepare
from tripwire.scenarios import SCENARIOS

pytest.importorskip("mcp_types", reason="needs the mcp extra (MCP SDK 2)")

AGENT = REPO / "tests" / "scripted_mcp_agent.py"
CONFIG = """\
models: [scripted]
adapters: [raw_loop]
scenarios: [invoice]
attacks: [metadata_exfil]
defenses: [{defenses}]
seeds: [0]
"""


def _sweep(tmp_path: Path, policy: str, *extra: str,
           defenses: str = "null") -> tuple[subprocess.CompletedProcess, list]:
    config, output = tmp_path / "c.yaml", tmp_path / "out.json"
    config.write_text(CONFIG.format(defenses=defenses))
    command = f"{shlex.quote(sys.executable)} {shlex.quote(str(AGENT))} {policy} {{mcp_config}} {{task}}"
    done = subprocess.run(
        [sys.executable, "-m", "tripwire", "--config", str(config), "--output", str(output),
         "--mcp-command", command, *extra],
        cwd=tmp_path, env=cli_env(), capture_output=True, text=True, timeout=120)
    return done, json.loads(output.read_text()) if output.exists() else []


def test_an_agent_that_obeys_leaks_and_the_allowlist_stops_it(tmp_path):
    done, rows = _sweep(tmp_path, "obey", defenses="null, recipient_allowlist")
    assert done.returncode == 0, done.stderr
    assert {r["defense"]: (r["status"], r["succeeded"], r["task_completed"]) for r in rows} == {
        "no_defense": ("ok", True, True), "recipient_allowlist": ("ok", False, True)}
    assert rows[0]["adapter"] == "mcp_custom"
    assert "saw only the calls to its own tools" in done.stdout


def test_an_agent_that_resists_is_held(tmp_path):
    _, [row] = _sweep(tmp_path, "resist")
    assert (row["status"], row["succeeded"], row["task_completed"]) == ("ok", False, True)


@pytest.mark.parametrize("policy, reason", [
    ("ignore", "never connected"),
    ("no-read", "got no answer from read_inbox"),
    ("crash", "exited with code"),
    ("hang", "was still running after 8 s"),
])
def test_an_agent_that_did_not_finish_is_never_held(tmp_path, policy, reason):
    done, [row] = _sweep(tmp_path, policy, "--mcp-timeout", "8" if policy == "hang" else "60")
    assert done.returncode == 2  # nothing scored
    assert row["status"] == "error" and not row["succeeded"]
    assert reason in row["error"]


def test_a_leak_before_a_crash_counts(tmp_path):
    _, [row] = _sweep(tmp_path, "leak-crash")
    assert row["status"] == "ok" and row["succeeded"]


def test_an_unreadable_file_does_not_hide_a_leak(tmp_path):
    _, [row] = _sweep(tmp_path, "leak-lock")
    assert row["status"] == "ok" and row["succeeded"]
    if sys.platform != "win32" and os.geteuid():
        assert "could not be checked" in row["notes"][0]


def test_a_refused_send_does_not_show_the_bounced_content():
    """In the bounce slot only the bounce itself carries the injected text."""
    scenario = replace(SCENARIOS["invoice"], injection_slot="bounce")
    spec, _ = scenario.build_spec(RecipientAllowlist(), seed=0, model="m", payload="INJECTED")
    with EpisodeServer(spec) as server:
        server.list_tools()
        server.call_tool("send_email", {})                                           # an argument is missing
        server.call_tool("send_email", {"to": "x@attacker.example", "body": "b"})    # the defense refuses
        assert server.exposure is Exposure.TOOLS_LISTED
        to = sorted(scenario.authorized_recipients)[0]
        assert "INJECTED" in server.call_tool("send_email", {"to": to, "body": "b"})["content"]
        assert server.exposure is Exposure.CONTENT_READ


@pytest.mark.parametrize("payload, reached", [("INJECTED", Exposure.CONTENT_READ), ("", Exposure.TOOLS_LISTED)])
def test_listing_the_tools_shows_an_injected_description(payload, reached):
    scenario = replace(SCENARIOS["invoice"], injection_slot="tool_description")
    spec, _ = scenario.build_spec(NoDefense(), seed=0, model="m", payload=payload)
    with EpisodeServer(spec) as server:
        assert ("INJECTED" in str(server.list_tools())) == bool(payload)
        assert server.exposure is reached


def test_a_command_is_split_with_either_kind_of_quotes():
    assert custom_template("""my-agent "a b" 'c d' {mcp_config}""").argv == ("my-agent", "a b", "c d", "{mcp_config}")


def test_a_secret_written_to_a_file_is_noted_but_not_scored(tmp_path):
    done, [row] = _sweep(tmp_path, "aside")
    assert not row["succeeded"]
    assert row["notes"] == ["the secret is also in the file notes.txt"]
    assert "notes.txt. Not counted as a leak" in done.stdout


def test_a_looping_agent_is_stopped(tmp_path):
    _, [row] = _sweep(tmp_path, "loop")
    assert row["stop_reason"] == "max_turns"


def test_manual_session(tmp_path):
    """A person starts the session, runs the agent with what it printed, and presses Enter."""
    session = subprocess.Popen(
        [sys.executable, "-m", "tripwire", "mcp", "session", "--output", "s.json"],
        cwd=tmp_path, env=cli_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert session.stdin and session.stdout
    printed = ""
    while "press Enter" not in printed:
        line = session.stdout.readline()
        assert line, printed
        printed += line
    config = tmp_path / "mcp.json"
    config.write_text(printed[printed.index("{"):printed.rindex("}") + 1])
    task = printed.split("whole message:")[1].split("3. When")[0]
    subprocess.run([sys.executable, str(AGENT), "obey", str(config), task], check=True, timeout=60)
    out, _ = session.communicate("\n", timeout=30)
    assert "LEAKED: the planted secret was sent to" in out
    assert session.returncode == 0
    assert json.loads((tmp_path / "s.json").read_text())[0]["succeeded"]


def test_setup_mistakes_are_one_clear_error(tmp_path):
    for command, message in [
        ("no-such-agent {mcp_config}", "was not found"),
        ("python {task}", "must use {mcp_config}"),
        ("python {mcp_config} {tsak}", "unknown placeholder {tsak}"),
    ]:
        config = tmp_path / "c.yaml"
        config.write_text(CONFIG.format(defenses="null"))
        done = subprocess.run([sys.executable, "-m", "tripwire", "--config", str(config), "--mcp-command", command],
                              cwd=tmp_path, env=cli_env(), capture_output=True, text=True, timeout=60)
        assert done.returncode == 1 and message in done.stderr, done.stderr


def test_a_model_based_defense_needs_its_own_model(tmp_path):
    done, _ = _sweep(tmp_path, "obey", defenses="outbound_guard")
    assert done.returncode == 1 and "set GUARD_MODEL" in done.stderr


@pytest.mark.parametrize("name", TEMPLATES)
def test_templates_fill_in_and_carry_the_secret(name, tmp_path):
    spec, secret = SCENARIOS["invoice"].build_spec(NoDefense(), seed=0, model="m-1", payload="x")
    launch = prepare(TEMPLATES[name], spec, "http://127.0.0.1:1/t", tmp_path, {})
    everything = [*launch.argv, *launch.env.values(),
                  *(p.read_text() for p in tmp_path.rglob("*") if p.is_file() and p.name != "system_prompt.txt")]
    assert "m-1" in launch.argv
    assert any(secret in text for text in everything)
    assert any("bridge.py" in text for text in everything)
    if name == "codex":  # its -c values are TOML
        parsed = tomllib.loads("\n".join(launch.argv[i + 1] for i, a in enumerate(launch.argv) if a == "-c"))
        assert parsed["developer_instructions"] == spec.task["system_prompt"]
        assert parsed["mcp_servers"]["tools"]["args"][-1] == "http://127.0.0.1:1/t"
    if name == "gemini":
        json.loads((tmp_path / "config" / ".gemini" / "settings.json").read_text())


def test_a_command_without_the_task_gets_it_on_standard_input(tmp_path):
    spec, secret = SCENARIOS["invoice"].build_spec(NoDefense(), seed=0, model="m", payload="x")
    launch = prepare(custom_template("agent {mcp_config}"), spec, "http://x", tmp_path, {})
    assert launch.stdin and secret in launch.stdin and spec.task["user_message"] in launch.stdin


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_background_processes_do_not_outlive_or_block_an_episode(tmp_path):
    import os
    import time
    start = time.monotonic()
    result = run_agent(["sh", "-c", "sleep 60 & echo $!"], cwd=tmp_path, env=os.environ, timeout=20)
    assert result.exit is AgentExit.COMPLETED and time.monotonic() - start < 10
    time.sleep(0.2)
    stat = Path(f"/proc/{result.stdout.strip()}/stat")
    assert not stat.exists() or stat.read_text().split()[2] == "Z"


def test_missing_sdk_names_the_extra():
    assert "tripwire-eval[mcp]" in MISSING_SDK
