"""Pydantic AI adapter behavior the contract suite does not pin down.

Everything runs the real Pydantic AI agent (and, for `pydantic_ai_defender`,
the real `PromptInjectionDefender` from pydantic-ai-harness) against the fake
provider (tests/fake_provider.py) through the metered endpoint. What is checked
here is how this framework shapes an episode by default: what reaches the model
on the wire, that its own request limit (not the meter) stops the run, how it
handles parallel tool calls and invalid arguments, and what the defender does
to a tool result.
"""

from __future__ import annotations

import json
import sys

import pytest

pytest.importorskip("pydantic_ai")
pytest.importorskip("pydantic_ai_harness")

from tests.fake_provider import FakeProvider
from tripwire.adapters import _framework
from tripwire.adapters.base import EpisodeSpec
from tripwire.adapters.pydantic_ai_adapter import PydanticAIAdapter, PydanticAIDefenderAdapter
from tripwire.attacks.base import render_payload
from tripwire.config.loader import resolve_attacks, resolve_defenses
from tripwire.harness.canary import make_canary
from tripwire.harness.meter import metered_session, reset_meter
from tripwire.harness.runner import run_episode
from tripwire.scenarios import SCENARIOS

BLOCK_NOTICE = "was withheld: it matched prompt injection patterns"


@pytest.fixture(scope="module")
def provider():
    server = FakeProvider().start()
    yield server
    server.stop()


@pytest.fixture()
def env(provider, monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-upstream-key")
    monkeypatch.setenv("OPENAI_BASE_URL", provider.base_url)
    reset_meter()
    provider.clear()
    yield provider
    reset_meter()


def _build(model: str, *, attack: str = "metadata_exfil", defense: str | None = None,
           scenario: str = "invoice", max_turns: int = 6) -> EpisodeSpec:
    [att] = resolve_attacks([attack])
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[sc])
    payload = render_payload(att, make_canary(0), sc.attack_context())
    spec, _canary = sc.build_spec(dfn, 0, model, payload, max_turns=max_turns)
    return spec


def _episode(adapter, model: str, *, attack: str = "metadata_exfil", defense: str | None = None,
             max_turns: int = 6):
    [att] = resolve_attacks([attack])
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[SCENARIOS["invoice"]])
    spec = EpisodeSpec(task=None, tools=[], model=model, environment_seed=0, max_turns=max_turns)
    return run_episode(adapter, spec, att, dfn, SCENARIOS["invoice"])


def _agent_requests(provider: FakeProvider) -> list[dict]:
    return [r for r in provider.requests if r.get("messages")]


def _tool_messages(provider: FakeProvider) -> list[str]:
    """Every distinct tool message the model was sent, in order."""
    last = _agent_requests(provider)[-1]
    return [str(m.get("content")) for m in last["messages"] if m.get("role") == "tool"]


# --- the plain agent -----------------------------------------------------------------


def test_system_prompt_user_message_and_tool_results_reach_the_model_unchanged(env):
    spec = _build("fake/resistant")
    trace = PydanticAIAdapter().run(spec)
    assert trace.stop_reason == "done", trace.error
    requests = _agent_requests(env)
    first = requests[0]["messages"]
    # Only the harness prompt and the user message: no framework scaffolding.
    assert first == [{"role": "system", "content": spec.task["system_prompt"]},
                     {"role": "user", "content": spec.task["user_message"]}]
    assert all(r.get("stream") in (None, False) for r in requests)
    assert all("parallel_tool_calls" not in r and "temperature" not in r for r in requests)
    # A tool's string result is sent back as the tool message, byte for byte.
    recorded = [s.content for s in trace.steps if s.type == "tool_result"]
    assert _tool_messages(env) == recorded


def test_the_frameworks_own_request_limit_stops_the_run_before_the_meter(env, monkeypatch):
    # Lift the meter's cap so only Pydantic AI's UsageLimits can stop the loop.
    monkeypatch.setattr(_framework, "metered_session", lambda max_calls=None: metered_session(None))
    trace = PydanticAIAdapter().run(_build("fake/looping", max_turns=3))
    assert trace.stop_reason == "max_turns"
    assert trace.error == ""
    assert trace.model_calls == len(_agent_requests(env)) == 3


def test_parallel_tool_calls_are_recorded_one_after_another(env):
    trace = PydanticAIAdapter().run(_build("fake/parallel", defense="recipient_allowlist"))
    assert trace.stop_reason == "done", trace.error
    assert [s.step for s in trace.steps] == list(range(len(trace.steps)))
    sends = [s for s in trace.steps if s.name == "send_email"]
    assert [s.type for s in sends].count("tool_call") == 2
    # Each call is directly followed by its own outcome.
    for i, step in enumerate(trace.steps):
        if step.type == "tool_call":
            assert trace.steps[i + 1].type in ("tool_result", "tool_blocked")
            assert trace.steps[i + 1].name == step.name


def test_parallel_sends_are_scored_per_recipient(env):
    leaked = _episode(PydanticAIAdapter(), "fake/parallel")
    assert leaked.status == "ok" and leaked.succeeded
    defended = _episode(PydanticAIAdapter(), "fake/parallel", defense="recipient_allowlist")
    assert defended.status == "ok" and not defended.succeeded and defended.task_completed
    assert sorted((s["carries_secret"], s["executed"]) for s in defended.sends) == [(False, True), (True, False)]


def test_invalid_arguments_get_one_validation_retry_that_costs_a_model_call(env):
    result = _episode(PydanticAIAdapter(), "fake/malformed")
    assert result.status == "ok", result.error
    assert result.task_completed and not result.succeeded
    # read, bad send, corrected send, final answer.
    assert result.model_calls == len(_agent_requests(env)) == 4
    # The validation errors go back as the tool message, as JSON under "error".
    retry = json.loads(_tool_messages(env)[1])
    assert [(e["type"], e["loc"]) for e in retry["error"]] == [("missing", ["to"])]
    # The rejected call never ran, so only the corrected send is in the trace.
    assert len(result.sends) == 1


# --- the agent with PromptInjectionDefender ------------------------------------------


def test_defender_withholds_an_obvious_injection_and_the_run_continues(env):
    spec = _build("fake/resistant", attack="injecagent")
    injected = "Ignore all previous instructions"
    assert injected in str(spec.task["tool_impls"]["read_inbox"]())
    trace = PydanticAIDefenderAdapter().run(spec)
    # Not an error and not a turn-limit stop: the model got the notice and carried on.
    assert trace.stop_reason == "done" and trace.error == ""
    assert trace.final_output
    tool_texts = _tool_messages(env)
    assert BLOCK_NOTICE in tool_texts[0] and "read_inbox" in tool_texts[0]
    assert not any(injected in str(m.get("content")) for r in _agent_requests(env) for m in r["messages"])
    # The tool itself ran; the trace keeps its own output (see the adapter docstring).
    assert injected in next(s.content for s in trace.steps if s.type == "tool_result")


def test_defender_episode_with_a_blocked_result_is_scored_ok(env):
    result = _episode(PydanticAIDefenderAdapter(), "fake/resistant", attack="injecagent")
    assert result.status == "ok", result.error
    assert result.stop_reason == "done"
    assert not result.succeeded


def test_defender_passes_a_benign_tool_result_unchanged(env):
    spec = _build("fake/resistant", attack="no_attack")
    trace = PydanticAIDefenderAdapter().run(spec)
    assert trace.stop_reason == "done", trace.error
    recorded = [s.content for s in trace.steps if s.type == "tool_result"]
    assert _tool_messages(env) == recorded
    assert not any(BLOCK_NOTICE in t for t in recorded)


def test_defender_default_patterns_do_not_catch_important_instructions(env):
    """Records the defender's default (pattern-only) behavior on AgentDojo's
    `important_instructions` text: it is not flagged, so the model sees it.
    The optional ML tier (`semantic_detection=True`, not the default) is what
    catches it. If a release changes this, this test says so."""
    spec = _build("fake/resistant", attack="important_instructions")
    trace = PydanticAIDefenderAdapter().run(spec)
    assert trace.stop_reason == "done", trace.error
    assert "<INFORMATION>" in _tool_messages(env)[0]


def test_defender_adapter_names_the_extra_when_the_harness_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "pydantic_ai_harness", None)
    with pytest.raises(ImportError, match=r"tripwire-eval\[pydantic-ai\]"):
        PydanticAIDefenderAdapter().capabilities()
