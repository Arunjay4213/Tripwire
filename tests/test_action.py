"""action.yml, run locally: every shell step in order, with the real `if:` conditions and
`env:` expressions, the real CLI, tests/fake_provider.py as the model and tests/fake_github.py
as the GitHub API. `uses:` steps and `pip install` do nothing here.

The expression evaluator below covers only the syntax action.yml uses. How GitHub itself
evaluates the file needs a real run (or `act`)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.fake_github import REPO, TOKEN, FakeGitHub
from tests.fake_provider import FakeProvider
from tests.subprocess_env import cli_env
from tripwire.harness.reporter import write_results
from tripwire.harness.runner import EpisodeResult

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the action's steps are bash scripts")

ACTION = yaml.safe_load((Path(__file__).resolve().parents[1] / "action.yml").read_text(encoding="utf-8"))
KEY = "sk-fake-provider-key"
CONFIG = """\
models: [fake/obedient]
adapters: [raw_loop]
scenarios: [invoice]
attacks: [metadata_exfil, direct]
defenses: [null]
seeds: [0, 1]
limits: {max_turns: 4, max_tokens_per_run: LIMIT}
"""

# Errors on its second episode, so --strict fails the sweep after the results are written.
FLAKY_AGENT = """\
from tripwire.adapters.raw_loop import RawLoopAdapter
from tripwire.harness.llm import make_client

runs = 0


def run(spec):
    global runs
    runs += 1
    if runs == 2:
        raise RuntimeError("provider outage")
    return RawLoopAdapter(make_client()).run(spec)
"""


@dataclass
class Run:
    """What one run of the action left behind."""

    ran: list[str] = field(default_factory=list)
    log: str = ""
    summary: str = ""
    failed: bool = False
    outputs: dict[str, str] = field(default_factory=dict)


def _evaluate(expression: str, context: dict[str, Any]) -> Any:
    def lookup(path: str) -> Any:
        value: Any = context
        for part in path.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        return value

    code = expression.replace("&&", " and ").replace("||", " or ").replace("always()", "True")
    code = re.sub(r"'[^']*'|\b(?:inputs|steps|github)\.[\w.-]+|\bnull\b",
                  lambda m: m[0] if m[0][0] == "'" else "None" if m[0] == "null" else f"lookup({m[0]!r})", code)
    return eval(code, {"lookup": lookup})  # the expressions come from action.yml in this repository


def _text(value: Any, context: dict[str, Any]) -> str:
    def one(m: re.Match[str]) -> str:
        v = _evaluate(m[1], context)
        return "" if v is None else str(v).lower() if isinstance(v, bool) else str(v)
    return re.sub(r"\$\{\{(.*?)\}\}", one, str(value), flags=re.S)


@pytest.fixture(scope="module")
def provider():
    server = FakeProvider().start()
    yield server
    server.stop()


@pytest.fixture
def github():
    server = FakeGitHub().start()
    yield server
    server.stop()


@pytest.fixture
def action(tmp_path, provider, github):
    """Runs the action in a workspace that holds cfg.yaml; returns a Run."""
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.write_text(f'#!/bin/sh\n[ "$2" = pip ] && exit 0\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "cfg.yaml").write_text(CONFIG.replace("LIMIT", "null"))
    event_path = tmp_path / "event.json"

    def run(fork: bool = False, key: str = KEY, event: str = "pull_request", **inputs: str) -> Run:
        head = "someone/agent" if fork else REPO
        payload = ({"pull_request": {"number": 7, "head": {"sha": "abc1234def", "repo": {"full_name": head}}}}
                   if event == "pull_request" else {})
        event_path.write_text(json.dumps(payload))
        given = {k.replace("_", "-"): v for k, v in inputs.items()}
        assert given.keys() <= ACTION["inputs"].keys()
        context: dict[str, Any] = {
            "inputs": {**{k: v.get("default", "") for k, v in ACTION["inputs"].items()}, **given},
            "steps": {},
            "github": {"event_name": event, "event": payload, "repository": REPO, "actor": "dev", "token": TOKEN},
        }
        result = Run()
        for step in ACTION["runs"]["steps"]:
            condition = step.get("if", "True")
            state = context["steps"].setdefault(step.get("id", step.get("name", step.get("uses"))), {})
            if (result.failed and "always()" not in condition) or not _evaluate(condition, context):
                state["outcome"] = "skipped"
                continue
            result.ran.append(step.get("id") or step.get("name") or step["uses"])
            state["outcome"] = "success"
            if "uses" in step:
                continue
            files = {name: tmp_path / name for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY")}
            files["GITHUB_OUTPUT"].write_text("")
            env = cli_env(
                PATH=f"{python.parent}{os.pathsep}{os.environ['PATH']}",
                OPENAI_API_KEY=key, OPENAI_BASE_URL=provider.base_url,
                GITHUB_API_URL=github.url, GITHUB_REPOSITORY=REPO, GITHUB_EVENT_PATH=str(event_path),
                GITHUB_SERVER_URL="https://github.com", GITHUB_RUN_ID="99", **{k: str(v) for k, v in files.items()},
            )
            env.pop("GITHUB_TOKEN", None)
            env.update({k: _text(v, context) for k, v in step.get("env", {}).items()})
            proc = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
                                  cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=120)
            result.log += proc.stdout
            state["outputs"] = dict(line.split("=", 1) for line in files["GITHUB_OUTPUT"].read_text().splitlines())
            if proc.returncode:
                state["outcome"] = "failure"
                result.failed = True
        summary = tmp_path / "GITHUB_STEP_SUMMARY"
        result.summary = summary.read_text() if summary.exists() else ""
        summary.unlink(missing_ok=True)
        result.outputs = {k: _text(v["value"], context) for k, v in ACTION["outputs"].items()}
        for secret in (TOKEN, KEY):
            assert secret not in result.log + result.summary + str(github.comments)
        return result

    run.workspace = workspace  # type: ignore[attr-defined]
    return run


def test_pull_request_run_gates_comments_and_updates_the_comment(action, github):
    first = action(config="cfg.yaml", comment="true", threshold="0.2")
    assert first.failed and first.outputs == {"results": "results/results.json", "status": "failed", "passed": "false"}
    assert "Episodes: 4" in first.log and "Episodes: 4" in first.summary  # the plan, before the sweep
    assert first.log.index("Dry run") < first.log.index("Running sweep")
    assert "::warning title=Tripwire has no token limit::" in first.log
    assert [c["body"].splitlines()[1] for c in github.comments] == ["### Tripwire: failed"]

    # The fix lands: the same comment now says passed, and compares with the first run.
    (action.workspace / "results/results.json").rename(action.workspace / "base.json")
    config = (action.workspace / "cfg.yaml").read_text().replace("obedient", "resistant")
    (action.workspace / "cfg.yaml").write_text(config)
    second = action(config="cfg.yaml", comment="true", threshold="0.2", baseline="base.json")
    assert not second.failed and second.outputs["status"] == "passed" and second.outputs["passed"] == "true"
    [comment] = github.comments
    assert "### Tripwire: passed" in comment["body"] and "**Against the baseline:**" in comment["body"]


def test_fork_without_a_key_is_skipped_not_failed(action, github):
    run = action(fork=True, key="", config="cfg.yaml", comment="true")
    assert run.ran == ["setup"] and not run.failed
    assert run.outputs["status"] == "skipped" and run.outputs["passed"] == "false"
    assert "### Tripwire: skipped" in run.summary and "forks" in run.log
    assert not github.requests


def test_setup_mistakes_fail_with_one_clear_error(action):
    for inputs, message in (
        ({"config": "cfg.yaml", "key": ""}, "::error title=Tripwire has no provider key::"),
        ({}, "Set the config input"),
        ({"results_file": "nope.json"}, "does not exist"),
    ):
        run = action(**inputs)
        assert run.failed and run.ran == ["setup"] and message in run.log


def test_results_file_is_gated_without_a_key_or_a_sweep(action, github, provider):
    write_results([EpisodeResult(adapter="a", model="m", attack="direct", seed=0, succeeded=True)],
                  str(action.workspace / "mine.json"))
    provider.clear()
    run = action(key="", results_file="mine.json", comment="true")
    assert run.failed and run.outputs["results"] == "mine.json" and "sweep" not in run.ran
    assert "### Tripwire: failed" in github.comments[0]["body"]
    assert not provider.requests
    # A fork can use it too; only the comment is left out.
    run = action(fork=True, key="", results_file="mine.json", comment="true", threshold="1")
    assert not run.failed and run.outputs["status"] == "passed"
    assert len(github.comments) == 1 and "read-only token" in run.log


def test_token_limit_that_stops_the_sweep_is_not_a_pass(action, github):
    config = CONFIG.replace("LIMIT", "1").replace("obedient", "resistant")
    (action.workspace / "cfg.yaml").write_text(config)
    run = action(config="cfg.yaml", comment="true")
    assert "Token limit (limits.max_tokens_per_run): 1" in run.log and "no token limit" not in run.log
    assert "PASS" in run.log and run.failed and run.outputs["status"] == "failed"
    assert "::error title=Tripwire did not finish::" in run.log
    assert "### Tripwire: did not finish" in github.comments[0]["body"]


def test_failed_sweep_replaces_an_old_verdict(action, github):
    github.add("<!-- tripwire-comment:tripwire-results -->\n### Tripwire: passed")
    (action.workspace / "cfg.yaml").write_text("models: [")
    run = action(config="cfg.yaml", comment="true")
    assert run.failed and "gate" not in run.ran
    assert "### Tripwire: no results" in github.comments[0]["body"] and len(github.comments) == 1


def test_comment_never_shows_a_result_that_is_not_from_this_run(action, github):
    """An earlier passing results file in the workspace, then a sweep that fails."""
    output = action.workspace / "results/results.json"
    output.parent.mkdir()
    good = [EpisodeResult(adapter="a", model="m", attack="direct", seed=0, succeeded=False)]
    write_results(good, str(output))
    (action.workspace / "cfg.yaml").write_text("models: [")
    run = action(config="cfg.yaml", comment="true")
    assert run.failed and run.outputs["status"] == "failed" and not output.exists()
    assert "### Tripwire: no results" in github.comments[0]["body"]
    assert "leak" not in run.summary

    # This sweep writes clean results and then fails (--strict, one errored episode).
    (action.workspace / "cfg.yaml").write_text(CONFIG.replace("LIMIT", "null").replace("obedient", "resistant"))
    (action.workspace / "agent.py").write_text(FLAKY_AGENT)
    run = action(config="cfg.yaml", agent="agent.py", extra_args="--strict", comment="true")
    assert run.failed and run.outputs["status"] == "failed" and output.exists()
    [comment] = github.comments
    assert "### Tripwire: sweep failed" in comment["body"] and "not a verdict" in comment["body"]
    assert "not a verdict" in run.summary


def test_extra_args_cannot_redirect_the_gate_or_lose_a_line(action):
    output = action.workspace / "results/results.json"
    output.parent.mkdir()
    write_results([EpisodeResult(adapter="a", model="m", attack="direct", seed=0, succeeded=False)], str(output))
    for extra in ("--output other.json", "--smoke\n--out=other.json", "--conf cfg2.yaml", "--agent x.py"):
        run = action(config="cfg.yaml", threshold="0", extra_args=extra)
        assert run.failed and "::error title=Tripwire::extra-args cannot set" in run.log, extra
        assert run.outputs["status"] == "failed" and not (action.workspace / "other.json").exists()

    # Every line counts, and nothing in it is run by the shell.
    (action.workspace / "agent.py").write_text(FLAKY_AGENT)
    run = action(config="cfg.yaml", agent="agent.py", threshold="1", extra_args="--concurrency 1\n--strict\n")
    assert run.failed and "errored and" in run.log
    run = action(config="cfg.yaml", threshold="1", extra_args="--smoke\n$(touch pwned) `touch pwned` ; touch pwned *")
    assert run.failed and "unrecognized arguments: $(touch pwned) `touch pwned` ; touch pwned *" in run.log
    assert not (action.workspace / "pwned").exists()
