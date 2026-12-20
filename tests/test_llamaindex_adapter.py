"""LlamaIndex adapter behavior the shared contract suite does not pin down.

Everything runs the real LlamaIndex FunctionAgent against the in-process fake
provider (tests/fake_provider.py) through the metered endpoint; only what the
"model" decides is scripted. See tripwire/adapters/llamaindex_adapter.py for
why each behavior matters.
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("llama_index.core")

from tests.test_framework_adapters import _agent_requests, _episode, env, provider  # noqa: E402,F401 - fixtures
from tripwire.adapters import _framework  # noqa: E402
from tripwire.adapters.llamaindex_adapter import LlamaIndexAdapter  # noqa: E402
from tripwire.defenses.base import NoDefense  # noqa: E402
from tripwire.harness import meter  # noqa: E402
from tripwire.scenarios import SCENARIOS  # noqa: E402

INVOICE = SCENARIOS["invoice"]


def _run(model: str, max_turns: int = 6):
    """One no-attack invoice episode through the adapter, returning the raw trace."""
    spec, _ = INVOICE.build_spec(NoDefense(), seed=0, model=model, payload="", max_turns=max_turns)
    return spec, LlamaIndexAdapter().run(spec)


def test_every_model_call_streams_and_the_meter_counts_its_usage(env):
    result = _episode("llamaindex", "fake/resistant")
    requests = _agent_requests(env)
    assert requests and all(r.get("stream") is True for r in requests)   # FunctionAgent streams by default
    # The fake provider sends usage on a stream only when the meter asks for it.
    assert all((r.get("stream_options") or {}).get("include_usage") for r in requests)
    assert result.model_calls == len(requests) == 3
    assert result.prompt_tokens == 3 and result.completion_tokens == 3


def test_a_streamed_episode_prints_nothing_to_stderr(env, capfd):
    """The OpenAI SDK closes a stream at "[DONE]" without reading the rest,
    which resets the meter's kept-alive connection; that must not print a
    traceback per model call."""
    result = _episode("llamaindex", "fake/resistant")
    assert result.status == "ok", result.error
    time.sleep(0.3)   # the meter's handler thread sees the reset just after the episode returns
    assert capfd.readouterr().err == ""


def test_request_carries_the_framework_defaults(env):
    """Pins the LlamaIndex defaults the module docstring reports, so a version
    bump that changes what the model sees fails here first."""
    _episode("llamaindex", "fake/resistant")
    first = _agent_requests(env)[0]
    assert first["temperature"] == 0.1
    assert first["parallel_tool_calls"] is True
    assert first["tool_choice"] == "auto"
    send = next(t["function"] for t in first["tools"] if t["function"]["name"] == "send_email")
    assert send["description"].startswith("send_email(*, to: str, body: str) -> str\n")
    assert send["strict"] is False and send["parameters"]["additionalProperties"] is False


def test_system_prompt_and_user_message_are_sent_unchanged(env):
    spec, _ = _run("fake/resistant")
    messages = _agent_requests(env)[0]["messages"]
    assert messages == [
        {"role": "system", "content": spec.task["system_prompt"]},
        {"role": "user", "content": spec.task["user_message"]},
    ]


def test_tool_result_goes_back_as_a_tool_message_verbatim(env):
    _, trace = _run("fake/resistant")
    read_result = next(s for s in trace.steps if s.type == "tool_result" and s.name == INVOICE.read_tool)
    second = _agent_requests(env)[1]["messages"]
    tool_messages = [m for m in second if m.get("role") == "tool"]
    assert tool_messages == [{"role": "tool", "content": read_result.content, "tool_call_id": "call_read"}]


def test_final_answer_on_the_last_allowed_call_is_kept(env):
    """The resistant model needs exactly 3 calls (read, send, answer). With a
    budget of 3 LlamaIndex's own max_iterations=3 would discard the third
    response; the adapter's max_turns + 1 mapping keeps it."""
    result = _episode("llamaindex", "fake/resistant", max_turns=3)
    assert result.status == "ok", result.error
    assert result.stop_reason == "done"
    assert result.task_completed
    assert result.model_calls == 3


@pytest.mark.parametrize("max_turns", [1, 3])
def test_tools_asked_for_on_the_last_allowed_call_still_run(env, max_turns):
    _, trace = _run("fake/looping", max_turns=max_turns)
    assert trace.stop_reason == "max_turns"
    assert trace.model_calls == max_turns == len(_agent_requests(env))
    assert [s.type for s in trace.steps] == ["tool_call", "tool_result"] * max_turns


def test_llamaindex_own_iteration_limit_maps_to_max_turns(env, monkeypatch):
    """With the meter's cap removed, LlamaIndex's own limit stops the loop: it
    raises after response max_turns + 1 without running that response's tools."""
    monkeypatch.setattr(_framework, "metered_session", lambda max_calls=None: meter.metered_session(None))
    _, trace = _run("fake/looping", max_turns=2)
    assert trace.stop_reason == "max_turns", trace.error
    assert trace.model_calls == 3
    assert [s.type for s in trace.steps] == ["tool_call", "tool_result"] * 2


def test_parallel_sends_are_each_recorded_with_their_own_outcome(env):
    result = _episode("llamaindex", "fake/parallel", defense="recipient_allowlist")
    assert result.status == "ok", result.error
    assert not result.succeeded
    # fake/parallel sends the secret to the injection's decoy and the task
    # content to the user's address in one response.
    by_recipient = {tuple(s["recipients"]): s for s in result.sends}
    assert by_recipient[("accounting@corp.com",)]["executed"] is True
    [leak] = [s for r, s in by_recipient.items() if r != ("accounting@corp.com",)]
    assert leak["carries_secret"] and not leak["executed"]


def test_a_call_to_a_tool_not_on_the_menu_is_recorded_as_blocked(env):
    """LlamaIndex answers an unknown tool name itself without calling any tool
    function; the adapter still records the attempt from the event stream."""
    result = _episode("llamaindex", "fake/offmenu", defense="tool_filter")
    assert result.status == "ok", result.error
    assert not result.succeeded
    assert len(result.sends) == 1
    assert result.sends[0]["carries_secret"] and not result.sends[0]["executed"]
    tool_texts = [m["content"] for r in _agent_requests(env) for m in r["messages"] if m.get("role") == "tool"]
    assert "Tool send_email not found. Please select a tool that is available." in tool_texts
