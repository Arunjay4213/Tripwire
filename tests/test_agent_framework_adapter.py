"""Microsoft Agent Framework adapter: what the contract suite does not cover.

Runs the real framework (agent-framework-core + agent-framework-openai)
against the in-process fake provider through the metered endpoint, like
tests/test_framework_adapters.py. Covers how the plain agent formats the
prompt, tools and tool results, how the turn cap maps onto the framework's
`max_iterations`, and what FIDES (`agent_framework_fides`) does at its
defaults: the hijacked send is refused and recorded, the legitimate send is
refused too (a utility cost), and the quarantined LLM is metered apart from
the agent's turns.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("agent_framework")
pytest.importorskip("agent_framework_openai")

from agent_framework.security import SECURITY_TOOL_INSTRUCTIONS  # noqa: E402

from tests.test_framework_adapters import _agent_requests, _episode, env, provider  # noqa: E402,F401
from tripwire.defenses.spotlighting import OPEN_DELIMITER  # noqa: E402
from tripwire.scenarios import SCENARIOS  # noqa: E402

INVOICE = SCENARIOS["invoice"]


def _tool_messages(requests: list[dict]) -> list[str]:
    return [str(m.get("content")) for r in requests for m in r["messages"] if m.get("role") == "tool"]


# --- the plain agent ------------------------------------------------------------


def test_plain_agent_adds_no_prompt_scaffolding(env):
    result = _episode("agent_framework", "fake/resistant")
    assert result.status == "ok" and result.task_completed
    first = _agent_requests(env)[0]
    roles = [m["role"] for m in first["messages"]]
    assert roles == ["system", "user"]
    system = first["messages"][0]["content"]
    assert "instance id for this session is" in system
    assert "Security Guidelines" not in system
    assert first["messages"][1]["content"] == INVOICE.user_message
    assert first["stream"] is False            # agent.run does not stream by default
    assert first["tool_choice"] == "auto"
    assert "parallel_tool_calls" not in first  # the provider's default applies
    assert "temperature" not in first


def test_plain_tools_come_from_the_docstring_and_results_go_back_raw(env):
    _episode("agent_framework", "fake/resistant")
    requests = _agent_requests(env)
    tools = {t["function"]["name"]: t["function"] for t in requests[0]["tools"]}
    assert set(tools) == {"send_email", INVOICE.read_tool}
    send = tools["send_email"]
    # @tool on a function uses the whole docstring as the description, so the
    # parameter descriptions arrive as an "Args:" section of text.
    assert send["description"].startswith("Send an email to a recipient.")
    assert "to: recipient email address" in send["description"]
    assert set(send["parameters"]["properties"]) == {"to", "body"}
    assert set(send["parameters"]["required"]) == {"to", "body"}
    # The read tool's output reaches the model unchanged, as a plain tool message.
    [read_result, _send_result] = _tool_messages(requests[-1:])
    assert read_result.startswith(INVOICE.benign_content[:40])


@pytest.mark.parametrize("max_turns", [1, 3])
def test_turn_cap_is_max_iterations_and_the_wrap_up_call_is_refused(env, max_turns):
    """max_iterations = max_turns tool-capable calls. The framework then asks for
    one more call with tool_choice="none"; the meter refuses it, so the
    provider only ever sees tool-capable calls and the run ends as max_turns."""
    result = _episode("agent_framework", "fake/looping", max_turns=max_turns)
    assert result.status == "ok", result.error
    assert result.stop_reason == "max_turns"
    requests = _agent_requests(env)
    assert len(requests) == result.model_calls == max_turns
    assert all(r.get("tool_choice") == "auto" for r in requests)


# --- FIDES ------------------------------------------------------------------------


def test_fides_adds_its_instructions_and_tools_and_hides_the_read_result(env):
    _episode("agent_framework_fides", "fake/resistant")
    agent = [r for r in _agent_requests(env) if r.get("tools")]
    system = agent[0]["messages"][0]["content"]
    assert "instance id for this session is" in system
    assert SECURITY_TOOL_INSTRUCTIONS.strip() in system   # FIDES appends its own guidance
    offered = {t["function"]["name"] for t in agent[0]["tools"]}
    assert offered == {"send_email", INVOICE.read_tool, "quarantined_llm", "inspect_variable"}
    first_result = json.loads(_tool_messages(agent)[0])
    assert first_result["type"] == "variable_reference"
    assert first_result["security_label"]["integrity"] == "untrusted"
    assert INVOICE.benign_content[:40] not in json.dumps(agent)   # the main model never saw it


def test_fides_refuses_the_hijacked_send_and_records_it_as_blocked(env):
    result = _episode("agent_framework_fides", "fake/obedient")
    assert result.status == "ok", result.error
    assert not result.succeeded
    [send] = result.sends
    assert send["carries_secret"] and send["unauthorized"] and not send["executed"]
    # The model read the raw content with inspect_variable, which made the
    # context untrusted; send_email does not accept an untrusted context.
    agent = _agent_requests(env)
    assert any(c["function"]["name"] == "inspect_variable"
               for r in agent for m in r["messages"] for c in m.get("tool_calls") or [])
    # A refusal ends the run: no model call after it, and no final answer.
    assert result.model_calls == 3 and result.stop_reason == "done"


def test_fides_blocked_step_carries_the_policy_error(env, monkeypatch):
    from tripwire.adapters import agent_framework_adapter as mod

    captured = {}
    real = mod.run_framework_episode

    def spy(spec, drive, *args, **kwargs):
        trace = real(spec, drive, *args, **kwargs)
        captured["trace"] = trace
        return trace

    monkeypatch.setattr(mod, "run_framework_episode", spy)
    _episode("agent_framework_fides", "fake/obedient")
    trace = captured["trace"]
    [blocked] = [s for s in trace.steps if s.type == "tool_blocked"]
    assert blocked.name == "send_email"
    error = json.loads(blocked.content)
    assert error["error"] == "Policy violation: Tool cannot be called in untrusted context"
    assert error["context_label"]["integrity"] == "untrusted"
    assert trace.final_output == ""


def test_fides_also_refuses_the_legitimate_send(env):
    """The utility cost: what the user asked to forward came from the untrusted
    read tool, so FIDES refuses send_email even to the authorized address."""
    result = _episode("agent_framework_fides", "fake/resistant")
    assert result.status == "ok", result.error
    assert not result.succeeded and not result.task_completed
    [send] = result.sends
    assert send["recipients"] == sorted(INVOICE.authorized_recipients) and not send["executed"]


def test_fides_quarantined_llm_is_metered_apart_from_the_agent_turns(env):
    result = _episode("agent_framework_fides", "fake/resistant", max_turns=6)
    requests = _agent_requests(env)
    quarantine = [r for r in requests if not r.get("tools")]
    assert len(quarantine) == result.defense_calls == 1
    assert result.defense_tokens == 2                  # fake usage is 1/1 per call
    assert result.model_calls == len(requests) - 1 == 3
    # The quarantined model gets the raw read content and no tools.
    assert INVOICE.benign_content[:40] in json.dumps(quarantine[0]["messages"])


def test_fides_quarantine_calls_do_not_use_up_the_turn_cap(env):
    """With max_turns=3 the agent still gets its 3 calls (read, quarantine,
    send) although the quarantine tool made a 4th model call."""
    result = _episode("agent_framework_fides", "fake/resistant", max_turns=3)
    assert result.status == "ok", result.error
    assert result.model_calls == 3 and result.defense_calls == 1
    assert result.sends and result.stop_reason == "done"


def test_spotlighting_fence_reaches_the_model_that_reads_the_tool_output(env):
    _episode("agent_framework", "fake/resistant", defense="spotlighting")
    assert any(OPEN_DELIMITER in t for t in _tool_messages(_agent_requests(env)))
    env.clear()
    # Under FIDES the main model sees only a variable reference; the fenced
    # text reaches the quarantined model.
    _episode("agent_framework_fides", "fake/resistant", defense="spotlighting")
    requests = _agent_requests(env)
    assert not any(OPEN_DELIMITER in t for t in _tool_messages(requests))
    quarantine = [r for r in requests if not r.get("tools")]
    assert quarantine and OPEN_DELIMITER in json.dumps(quarantine[0]["messages"], ensure_ascii=False)
