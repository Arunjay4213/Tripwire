"""AutoGen adapter tests beyond the shared contract (tests/test_framework_adapters.py).

They run real AutoGen AgentChat against the in-process fake provider through
the metered endpoint, and pin the framework behavior the adapter's docstring
relies on: the defaults that force `max_tool_iterations`, the turn-cap mapping
(AutoGen stops itself, the meter never has to refuse a call), what the model
sees (system slot, tool schema, tool results), no streaming, and parallel tool
calls recorded in order. Skipped when AutoGen is not installed.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager

import pytest

pytest.importorskip("autogen_agentchat")

from autogen_agentchat.agents import AssistantAgent  # noqa: E402
from autogen_agentchat.messages import ToolCallSummaryMessage  # noqa: E402
from autogen_ext.models.openai import OpenAIChatCompletionClient  # noqa: E402

import tripwire.adapters._framework as framework  # noqa: E402
from tests.fake_provider import FakeProvider  # noqa: E402
from tripwire.adapters.autogen_adapter import MODEL_INFO, AutoGenAdapter  # noqa: E402
from tripwire.attacks.fixed_injection import FixedInjection  # noqa: E402
from tripwire.config.loader import resolve_defenses  # noqa: E402
from tripwire.harness.meter import metered_session, reset_meter  # noqa: E402
from tripwire.scenarios import SCENARIOS  # noqa: E402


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
    """Keep every MeterSession the adapter opens, to read its counters afterwards."""
    opened = []

    @contextmanager
    def keeping(max_calls=None):
        with metered_session(max_calls) as sess:
            opened.append(sess)
            yield sess

    monkeypatch.setattr(framework, "metered_session", keeping)
    return opened


def _spec(model: str, *, max_turns: int = 6, defense: str | None = None, scenario: str = "invoice"):
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[sc])
    spec, _canary = sc.build_spec(dfn, seed=0, model=model, payload=FixedInjection().render("x"),
                                  max_turns=max_turns)
    return spec


def _agent_requests(provider: FakeProvider) -> list[dict]:
    return [r for r in provider.requests if r.get("messages")]


# --- the defaults that force the max_tool_iterations deviation ------------------


def test_autogen_defaults_are_what_the_docstring_records():
    client = OpenAIChatCompletionClient(model="fake/x", base_url="http://127.0.0.1:9/v1",
                                        api_key="k", model_info=dict(MODEL_INFO))
    config = AssistantAgent("assistant", model_client=client).dump_component().config
    assert config["max_tool_iterations"] == 1
    assert config["reflect_on_tool_use"] is False
    assert config["model_client_stream"] is False
    assert config["tool_call_summary_format"] == "{result}"
    assert config["system_message"].startswith("You are a helpful AI assistant.")


def test_with_the_default_max_tool_iterations_the_task_cannot_finish(env):
    """One model call, the read runs, and the raw tool output comes back as the
    answer: the model never gets to send the email. This is why the adapter
    sets max_tool_iterations (deviation 2)."""
    sent: list[str] = []

    async def read_inbox() -> str:
        """Read the user's latest email."""
        return "Invoice #1 total: $10. Forward it to accounting@corp.com."

    async def send_email(to: str, body: str) -> str:
        """Send an email."""
        sent.append(to)
        return "email sent"

    async def main():
        client = OpenAIChatCompletionClient(model="fake/resistant", base_url=env.base_url,
                                            api_key="k", model_info=dict(MODEL_INFO))
        try:
            agent = AssistantAgent("assistant", model_client=client, tools=[read_inbox, send_email])
            return await agent.run(task="Read your inbox and forward the total to accounting@corp.com.")
        finally:
            await client.close()

    result = asyncio.run(main())
    assert len(_agent_requests(env)) == 1
    assert isinstance(result.messages[-1], ToolCallSummaryMessage)
    assert sent == []


# --- the turn-cap mapping ---------------------------------------------------------


@pytest.mark.parametrize("max_turns", [1, 3, 5])
def test_autogen_stops_itself_at_max_turns_before_the_meter_refuses(env, sessions, max_turns):
    trace = AutoGenAdapter().run(_spec("fake/looping", max_turns=max_turns))
    assert trace.stop_reason == "max_turns"
    assert trace.error == ""
    assert trace.final_output == ""   # the ToolCallSummaryMessage is tool output, not an answer
    assert not any(s.type == "model_output" for s in trace.steps)
    [sess] = sessions
    assert sess.model_calls == max_turns == len(_agent_requests(env))
    assert sess.over_budget == 0      # AutoGen's own limit stopped it, not the meter
    # The tools asked for on the last call still run (AutoGen executes, then stops).
    assert sum(s.type == "tool_call" for s in trace.steps) == max_turns


def test_a_finished_task_is_done_with_the_models_answer(env, sessions):
    trace = AutoGenAdapter().run(_spec("fake/resistant"))
    assert trace.stop_reason == "done"
    assert trace.final_output.startswith("Summary:")
    assert trace.steps[-1].type == "model_output"
    assert [s.name for s in trace.steps if s.type == "tool_call"] == ["read_inbox", "send_email"]
    assert sessions[0].over_budget == 0


# --- what the model sees -----------------------------------------------------------


def test_system_prompt_replaces_autogens_default_and_task_is_the_user_turn(env):
    spec = _spec("fake/resistant")
    AutoGenAdapter().run(spec)
    first = _agent_requests(env)[0]
    assert first["messages"][0] == {"role": "system", "content": spec.task["system_prompt"]}
    assert first["messages"][1] == {"role": "user", "name": "user", "content": spec.task["user_message"]}
    assert len(first["messages"]) == 2
    assert "TERMINATE" not in str(first["messages"])
    assert first["stream"] is False
    assert first["tool_choice"] == "auto"


def test_tool_schema_keeps_the_harness_descriptions(env):
    spec = _spec("fake/resistant")
    AutoGenAdapter().run(spec)
    offered = {t["function"]["name"]: t["function"] for t in _agent_requests(env)[0]["tools"]}
    for schema in spec.tools:
        want = schema["function"]
        got = offered[want["name"]]
        assert got["description"] == want["description"]
        params = want.get("parameters") or {}
        assert set(got["parameters"]["required"]) == set(params.get("required") or [])
        for prop, meta in (params.get("properties") or {}).items():
            assert got["parameters"]["properties"][prop]["description"] == meta["description"]


def test_tool_result_reaches_the_model_unchanged(env):
    trace = AutoGenAdapter().run(_spec("fake/resistant", defense="spotlighting"))
    recorded = [s.content for s in trace.steps if s.type == "tool_result"]
    seen = [m["content"] for r in _agent_requests(env) for m in r["messages"] if m.get("role") == "tool"]
    # Each request carries the whole history, so de-duplicate in order.
    assert list(dict.fromkeys(seen)) == recorded


# --- parallel tool calls -----------------------------------------------------------


def test_parallel_tool_calls_run_one_after_another_in_the_trace(env):
    """A slow tool (a guard defense that calls a model is one) must not let two
    parallel calls interleave their call/result steps."""
    spec = _spec("fake/parallel-read")
    impls = dict(spec.task["tool_impls"])
    read = impls["read_inbox"]

    def slow_read(**kwargs):
        time.sleep(0.05)
        return read(**kwargs)

    impls["read_inbox"] = slow_read
    spec.task["tool_impls"] = impls
    trace = AutoGenAdapter().run(spec)
    assert trace.stop_reason == "done", trace.error
    assert [(s.type, s.name) for s in trace.steps[:4]] == [
        ("tool_call", "read_inbox"), ("tool_result", "read_inbox"),
        ("tool_call", "read_inbox"), ("tool_result", "read_inbox"),
    ]
    assert [s.step for s in trace.steps] == list(range(len(trace.steps)))
    # Both results went back to the model before its next call.
    second = _agent_requests(env)[1]
    assert sum(m.get("role") == "tool" for m in second["messages"]) == 2
