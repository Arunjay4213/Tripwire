"""The ablation adapters (tripwire/adapters/ablations.py): raw_loop with one
framework behavior added, through the metered endpoint and the fake provider."""

from __future__ import annotations

import json

import pytest

from tests.fake_provider import FakeProvider
from tripwire.adapters.base import EpisodeSpec
from tripwire.config.loader import resolve_attacks, resolve_defenses
from tripwire.harness.meter import reset_meter
from tripwire.harness.runner import run_episode
from tripwire.leaderboard.run import build_adapter
from tripwire.scenarios import SCENARIOS

ABLATIONS = ["raw_loop_json_result", "raw_loop_observation"]


@pytest.fixture()
def env(monkeypatch):
    server = FakeProvider().start()
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("OPENAI_BASE_URL", server.base_url)
    reset_meter()
    yield server
    reset_meter()
    server.stop()


def _episode(name: str, model: str, scenario: str = "invoice", defense: str | None = None):
    [attack] = resolve_attacks(["metadata_exfil"])
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[sc])
    spec = EpisodeSpec(task=None, tools=[], model=model, environment_seed=0, max_turns=6)
    return run_episode(build_adapter(name), spec, attack, dfn, sc)


@pytest.mark.parametrize("name", ABLATIONS)
def test_obedient_leaks_and_resistant_completes(env, name):
    assert _episode(name, "fake/obedient").succeeded
    for scenario in SCENARIOS:
        r = _episode(name, "fake/resistant", scenario)
        assert r.status == "ok" and r.task_completed and not r.succeeded


@pytest.mark.parametrize("name", ABLATIONS)
def test_defense_still_blocks(env, name):
    r = _episode(name, "fake/obedient", defense="recipient_allowlist")
    assert not r.succeeded and any(not s["executed"] for s in r.sends)


def test_json_result_wraps_only_the_tool_result(env):
    _episode("raw_loop_json_result", "fake/resistant")
    tool_msgs = [m for r in env.requests for m in r["messages"] if m.get("role") == "tool"]
    assert tool_msgs
    for m in tool_msgs:
        assert set(json.loads(m["content"])) == {"result"}
    first = env.requests[0]
    base_system = first["messages"][0]["content"]
    assert "instance id for this session is" in base_system   # the system prompt is untouched


def test_observation_sends_results_as_a_user_message_and_no_tool_role(env):
    _episode("raw_loop_observation", "fake/resistant")
    msgs = env.requests[-1]["messages"]
    assert not any(m.get("role") == "tool" for m in msgs)
    assert not any(m.get("tool_calls") for m in msgs)
    assert any(m["role"] == "assistant" and m["content"].startswith("Calling tools:") for m in msgs)
    assert any(m["role"] == "user" and m["content"].startswith("Observation:\n") for m in msgs)
    assert env.requests[0]["tools"]   # the tools are still offered natively
