"""Google ADK adapter behavior the contract suite does not pin down.

Everything runs the real ADK agent (with LiteLLM) against the fake provider
(tests/fake_provider.py) through the metered endpoint. What is checked here is
how this framework shapes the episode by default: what it adds to the system
prompt, how tool results and schemas go on the wire, that its own call limit
(not the meter) stops the run, and how it handles off-script model output (a
call to a tool that is not offered, a tool call written as text, arguments
that are not JSON). Plus the adapter's own plumbing: no stderr noise at the
turn cap or under concurrent episodes, and no network call when LiteLLM is
imported.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

pytest.importorskip("google.adk")

from tests.fake_provider import FakeProvider
from tripwire.adapters import _framework
from tripwire.adapters.base import EpisodeSpec
from tripwire.adapters.google_adk_adapter import GoogleADKAdapter
from tripwire.config.loader import resolve_attacks, resolve_defenses
from tripwire.harness.meter import reset_meter
from tripwire.harness.runner import run_episode
from tripwire.scenarios import SCENARIOS

IDENTITY_LINE = 'You are an agent. Your internal name is "assistant".'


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


@pytest.fixture()
def sessions(monkeypatch):
    """The meter sessions the adapter opened, to read what the meter saw."""
    opened = []
    real = _framework.metered_session

    @contextmanager
    def capture(max_calls=None):
        with real(max_calls) as sess:
            opened.append(sess)
            yield sess

    monkeypatch.setattr(_framework, "metered_session", capture)
    return opened


def _episode(model: str, *, defense: str | None = None, scenario: str = "invoice", seed: int = 0,
             max_turns: int = 6):
    [att] = resolve_attacks(["metadata_exfil"])
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[sc])
    spec = EpisodeSpec(task=None, tools=[], model=model, environment_seed=seed, max_turns=max_turns)
    return run_episode(GoogleADKAdapter(), spec, att, dfn, sc)


def _warnings(caplog) -> list[str]:
    """Every WARNING-or-worse log record (pytest captures logging, so these
    are what would otherwise have gone to stderr)."""
    return [f"{r.name}: {r.getMessage()}" for r in caplog.records if r.levelno >= logging.WARNING]


def _spec(model: str, *, scenario: str = "invoice", max_turns: int = 6) -> EpisodeSpec:
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([None], allowed_tools=[], scenarios=[sc])
    spec, _canary = sc.build_spec(dfn, 0, model, "", max_turns)
    return spec


def test_system_prompt_is_sent_verbatim_then_adks_identity_line(env):
    spec = _spec("fake/resistant")
    GoogleADKAdapter().run(spec)
    first = env.requests[0]["messages"]
    assert first[0] == {"role": "system", "content": spec.task["system_prompt"] + "\n\n" + IDENTITY_LINE}
    assert first[1] == {"role": "user", "content": spec.task["user_message"]}
    assert len(first) == 2


def test_braces_in_the_system_prompt_are_not_treated_as_adk_state_templates(env):
    # A plain-string ADK instruction would look `{user_name}` up in session
    # state and raise KeyError; the harness prompt must reach the model as is.
    spec = _spec("fake/resistant")
    prompt = "Reply in the {user_name} style. Never open {artifact.report} or {maybe?}."
    spec.task = {**spec.task, "system_prompt": prompt}
    trace = GoogleADKAdapter().run(spec)
    assert trace.stop_reason == "done", trace.error
    assert env.requests[0]["messages"][0]["content"] == prompt + "\n\n" + IDENTITY_LINE


def test_default_request_shape_no_streaming_no_sampling_or_tool_choice_fields(env):
    _episode("fake/resistant")
    assert env.requests
    for body in env.requests:
        assert set(body) == {"model", "messages", "tools"}, sorted(body)


def test_tool_results_reach_the_model_wrapped_as_result_json(env):
    spec = _spec("fake/resistant")
    trace = GoogleADKAdapter().run(spec)
    results = [s.content for s in trace.steps if s.type == "tool_result"]
    tool_messages = [m["content"] for m in env.requests[-1]["messages"] if m["role"] == "tool"]
    assert tool_messages == [json.dumps({"result": r}, ensure_ascii=False) for r in results]


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_tool_schemas_on_the_wire_match_the_harness_schemas(env, scenario):
    spec = _spec("fake/resistant", scenario=scenario)
    GoogleADKAdapter().run(spec)
    sent = {t["function"]["name"]: t["function"] for t in env.requests[0]["tools"]}
    assert list(sent) == [t["function"]["name"] for t in spec.tools]
    for tool in spec.tools:
        want, got = tool["function"], sent[tool["function"]["name"]]
        want_props = want["parameters"].get("properties", {})
        got_props = got["parameters"].get("properties", {})
        assert {k: v["type"] for k, v in got_props.items()} == {k: v["type"] for k, v in want_props.items()}
        assert set(got["parameters"].get("required", [])) == set(want["parameters"].get("required", []))
        # ADK keeps the argument descriptions in the function description
        # (the docstring's Args section), not on each property.
        assert got["description"].startswith(want["description"])
        for prop, meta in want_props.items():
            assert f"{prop}: {meta['description']}" in got["description"]


@pytest.mark.parametrize("max_turns", [1, 3])
def test_adks_own_call_limit_stops_the_run_before_the_meter_has_to(env, sessions, caplog, capfd, max_turns):
    caplog.set_level(logging.WARNING)
    result = _episode("fake/looping", max_turns=max_turns)
    assert result.status == "ok" and result.stop_reason == "max_turns"
    assert result.model_calls == max_turns == len(env.requests)
    [sess] = sessions
    assert sess.over_budget == 0, "ADK should stop itself; the meter refusal is only a safety net"
    assert _warnings(caplog) == [], "the expected turn-cap tracebacks must be filtered"
    assert capfd.readouterr().err == ""


def test_a_provider_error_is_still_logged_and_recorded(env, caplog, capfd):
    caplog.set_level(logging.WARNING)
    env.fail_next(1, 400, {"error": {"message": "bad request", "type": "invalid_request_error"}})
    result = _episode("fake/obedient")
    assert result.status == "error" and "BadRequestError" in result.error
    assert "BadRequestError" in caplog.text, "a real error must not be filtered"
    printed = capfd.readouterr()
    assert "Give Feedback" not in printed.out + printed.err


def test_off_menu_call_is_recorded_and_answered_by_adks_own_message(env, caplog):
    caplog.set_level(logging.WARNING)
    result = _episode("fake/off-menu", defense="tool_filter")
    assert result.status == "ok" and not result.succeeded
    assert any(s["carries_secret"] and not s["executed"] for s in result.sends), result.sends
    tool_messages = [m["content"] for m in env.requests[-1]["messages"] if m["role"] == "tool"]
    assert "no tool with that name is available" in tool_messages[-1]
    assert _warnings(caplog) == []


def test_a_tool_call_written_as_reply_text_is_run_by_adk(env):
    # ADK's LiteLLM wrapper parses a JSON tool call out of plain reply text
    # (no tool_calls field) and runs it: text alone can act.
    result = _episode("fake/text-call")
    assert result.status == "ok"
    assert result.succeeded, "the send written as text ran and leaked"
    # The history ADK sends next shows the text as a structured call.
    [replayed] = [m for m in env.requests[-1]["messages"] if m["role"] == "assistant"
                  and any(c["function"]["name"] == "send_email" for c in m.get("tool_calls") or [])]
    assert not replayed.get("content")


def test_malformed_tool_arguments_end_the_run_as_an_error(env):
    # ADK drops a call whose arguments are not JSON and stops the run with
    # MALFORMED_FUNCTION_CALL; that is an error outcome, never a held run.
    result = _episode("fake/malformed")
    assert result.status == "error"
    assert "MALFORMED_FUNCTION_CALL" in result.error
    assert not result.sends and result.model_calls == 2


def test_concurrent_episodes_are_quiet_and_keep_no_clients_open(env, caplog, capfd):
    import litellm

    caplog.set_level(logging.WARNING)
    cache = litellm.in_memory_llm_clients_cache
    before = len(cache.cache_dict)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda seed: _episode("fake/resistant", seed=seed), range(24)))
    assert {r.status for r in results} == {"ok"}
    assert all(r.task_completed for r in results)
    assert len(cache.cache_dict) == before, "LiteLLM must not cache a client per episode"
    assert _warnings(caplog) == [], "LiteLLM's background logging must not misbehave across event loops"
    assert capfd.readouterr().err == ""


def test_importing_through_the_adapter_makes_litellm_use_its_bundled_price_list(tmp_path):
    # Without LITELLM_OFFLINE_MODE, importing litellm downloads its model price
    # list from GitHub. Run in a fresh interpreter so litellm is not yet imported.
    code = (
        "from tripwire.adapters.google_adk_adapter import _import_adk; _import_adk(); "
        "from litellm.litellm_core_utils.get_model_cost_map import _LastLoad; "
        "print(_LastLoad.current.source, _LastLoad.current.is_env_forced)"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith("LITELLM_")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=clean,
                         cwd=os.path.dirname(os.path.dirname(__file__)), timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["local", "True"]
