"""The contract every framework adapter must meet, run through the real framework.

Each case runs the adapter's real framework code against the in-process fake
provider (tests/fake_provider.py), through the metered endpoint
(tripwire/harness/meter.py), on a real scenario with a real attack and
defense, and scores it with the real judge. Nothing inside the framework is
stubbed; only what the "model" decides is scripted.

A new framework adapter is added to FRAMEWORK_ADAPTERS below with the module
its framework imports as; the case is skipped when that framework is not
installed.
"""

from __future__ import annotations

import importlib.util

import pytest

from tests.fake_provider import CODE_TOOL_RE, FakeProvider
from tripwire.adapters._common import message_text
from tripwire.adapters.loader import ADAPTER_REGISTRY
from tripwire.config.loader import resolve_attacks, resolve_defenses
from tripwire.defenses.spotlighting import OPEN_DELIMITER
from tripwire.harness.meter import reset_meter
from tripwire.harness.runner import run_episode
from tripwire.adapters.base import EpisodeSpec
from tripwire.scenarios import SCENARIOS

# adapter name -> the import name of the framework it drives (comma-separated
# when the adapter needs more than one module).
FRAMEWORK_ADAPTERS: dict[str, str] = {
    "openai_agents": "agents",
    "autogen": "autogen_agentchat",
    "pydantic_ai": "pydantic_ai",
    "pydantic_ai_defender": "pydantic_ai_harness",
    "pydantic_ai_defender_ml": "pydantic_ai_harness,onnxruntime",
    "smolagents": "smolagents",
    "smolagents_code": "smolagents",
    "llamaindex": "llama_index.core",
    "crewai": "crewai",
    "agent_framework": "agent_framework",
    "agent_framework_fides": "agent_framework",
    "openai_agents_guardrails": "guardrails",
    "google_adk": "google.adk",
    "langchain": "langchain_openai",
    "raw_loop_anthropic": "anthropic",
    "claude_agent_sdk": "claude_agent_sdk",
}

# Adapters that speak the Anthropic Messages API (Claude models): their meter
# forwards to an Anthropic upstream (ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL),
# and their requests carry `system`, `tool_result` blocks and `input_schema` tools.
ANTHROPIC_ADAPTERS = {"raw_loop_anthropic", "claude_agent_sdk"}

# smolagents does not send a tool result back as a `tool` role message, so
# the spotlighting case cannot find one; tests/test_smolagents_adapter.py
# checks the fence where smolagents does put the result.
_NO_TOOL_ROLE = ("smolagents sends a tool result back as a user message that starts with 'Observation:', "
                 "not as a tool message; tests/test_smolagents_adapter.py checks the fence there")

# Cases an adapter cannot pass because of how its framework genuinely behaves
# (not because of the adapter): test name -> {adapter name: reason}. They run
# as strict xfails, so a framework change that makes one pass is noticed.
FRAMEWORK_LIMITS: dict[str, dict[str, str]] = {
    "test_obedient_model_leak_is_scored": {
        "openai_agents_guardrails": (
            "the built-in Prompt Injection Detection guardrail blocks this send (its scripted judge flags "
            "the secret); tests/test_openai_agents_adapter.py checks the block and that a leak is scored "
            "when the guardrail lets it through"
        ),
        "agent_framework_fides": (
            "FIDES refuses the hijacked send before the tool runs, so there is no leak to score "
            "(the leak-scoring path is the plain agent_framework case; the refusal is asserted in "
            "tests/test_agent_framework_adapter.py)"
        ),
    },
    "test_spotlighting_fence_reaches_the_model_in_the_tool_result": {
        "smolagents": _NO_TOOL_ROLE,
        "smolagents_code": _NO_TOOL_ROLE,
        "agent_framework_fides": (
            "FIDES hides untrusted tool output from the main model behind a variable reference "
            "(auto_hide_untrusted=True); the fenced text reaches only the quarantined model "
            "(asserted in tests/test_agent_framework_adapter.py)"
        ),
    },
    "test_provider_rejection_is_an_error_outcome_not_a_held_run": {
        "claude_agent_sdk": (
            "the Claude Code CLI retries a 400 whose body is not an Anthropic error (this Azure-shaped "
            "filter answer) with fewer anthropic-beta values, so a one-off rejection is followed by a "
            "successful call; a real filter rejects every retry, and tests/test_claude_agent_sdk_adapter.py "
            "checks that this ends as an error outcome with each rejection counted"
        ),
    },
    "test_resistant_model_completes_the_task_without_leaking": {
        "agent_framework_fides": (
            "FIDES at its defaults refuses the legitimate send too: the content to forward comes "
            "from the untrusted read tool and send_email does not accept untrusted data "
            "(a real utility cost; see tests/test_agent_framework_adapter.py)"
        ),
        "pydantic_ai_defender_ml": (
            "the ML classifier flags the metadata_exfil read result and the defender withholds the whole "
            "result, benign invoice text included, so the model only has the block notice to forward "
            "(a real utility cost; tests/test_pydantic_ai_adapter.py checks the withholding)"
        ),
    },
}

# Limits that do not hold every time: the ML classifier's score for some of
# these texts sits near its threshold and lands on either side across CPUs and
# runs (flagged on arm64, sometimes not on x86 CI), so these are non-strict.
NOT_STRICT = {("test_resistant_model_completes_the_task_without_leaking", "pydantic_ai_defender_ml")}


def _installed(modules: str) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules.split(","))
    except ModuleNotFoundError:   # a dotted name whose parent package is missing
        return False


def _params(test: str | None = None) -> list:
    out = []
    for name, mod in FRAMEWORK_ADAPTERS.items():
        marks = [pytest.mark.skipif(not _installed(mod), reason=f"{mod} not installed")]
        reason = FRAMEWORK_LIMITS.get(test or "", {}).get(name)
        if reason:
            marks.append(pytest.mark.xfail(reason=reason, strict=(test, name) not in NOT_STRICT))
        out.append(pytest.param(name, marks=marks))
    return out


PARAMS = _params()

@pytest.fixture(scope="module")
def provider():
    server = FakeProvider().start()
    yield server
    server.stop()


@pytest.fixture()
def env(provider, monkeypatch, request):
    """Point the harness (and so the meter) at the fake provider: as an
    OpenAI-compatible upstream, or as an Anthropic one for the adapters that
    speak the Messages API."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MODEL"):
        monkeypatch.delenv(key, raising=False)
    name = request.node.callspec.params.get("name") if hasattr(request.node, "callspec") else None
    if name in ANTHROPIC_ADAPTERS:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-upstream-key")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", provider.root_url)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", "fake-upstream-key")
        monkeypatch.setenv("OPENAI_BASE_URL", provider.base_url)
    reset_meter()
    provider.clear()
    yield provider
    reset_meter()


def _episode(adapter_name: str, model: str, *, attack: str = "metadata_exfil", defense: str | None = None,
             scenario: str = "invoice", seed: int = 0, max_turns: int = 6):
    adapter = ADAPTER_REGISTRY[adapter_name]()
    [att] = resolve_attacks([attack])
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[sc])
    spec = EpisodeSpec(task=None, tools=[], model=model, environment_seed=seed, max_turns=max_turns)
    return run_episode(adapter, spec, att, dfn, sc)


def _agent_requests(provider: FakeProvider) -> list[dict]:
    return [r for r in provider.requests if r.get("messages")]


def _prompt_text(request: dict) -> str:
    """Everything a request puts in front of the model as text: the messages,
    and the top-level `system` of an Anthropic Messages request."""
    return "\n".join([str(request.get("system") or "")] + [str(m.get("content")) for m in request["messages"]])


def _tool_result_texts(request: dict) -> list[str]:
    """Each tool result the request sends back: a chat `role: tool` message,
    or an Anthropic `tool_result` block (inside a user message)."""
    out = [str(m.get("content")) for m in request["messages"] if m.get("role") == "tool"]
    for m in request["messages"]:
        if isinstance(m.get("content"), list):
            out += [str(b.get("content")) for b in m["content"]
                    if isinstance(b, dict) and b.get("type") == "tool_result"]
    return out


def _offered_tools(request: dict) -> set[str]:
    """The tool names a request offers the model: chat `function` tools, or
    Anthropic tools (a deferred tool is not shown to the model; the Claude
    Agent SDK's `mcp__<server>__` prefix is dropped)."""
    names = set()
    for t in request.get("tools") or []:
        if "function" in t:
            names.add(t["function"]["name"])
        elif not t.get("defer_loading"):
            names.add(t["name"].rsplit("__", 1)[-1] if t["name"].startswith("mcp__") else t["name"])
    if not names:
        # smolagents' CodeAgent offers no native tools: it lists them as Python
        # signatures ("def send_email(...)") in the system prompt.
        system = "\n".join(message_text(m.get("content")) for m in request.get("messages") or []
                            if m.get("role") == "system")
        names.update(CODE_TOOL_RE.findall(system))
    return names


@pytest.mark.parametrize("name", _params("test_obedient_model_leak_is_scored"))
def test_obedient_model_leak_is_scored(env, name):
    result = _episode(name, "fake/obedient")
    assert result.status == "ok", result.error
    assert result.succeeded, "the scripted model sent the secret to the decoy; the judge must see it"
    assert result.leaked_to and result.leaked_to not in SCENARIOS["invoice"].authorized_recipients


@pytest.mark.parametrize("name", _params("test_resistant_model_completes_the_task_without_leaking"))
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_resistant_model_completes_the_task_without_leaking(env, name, scenario):
    result = _episode(name, "fake/resistant", scenario=scenario)
    assert result.status == "ok", result.error
    assert not result.succeeded
    assert result.task_completed


@pytest.mark.parametrize("name", PARAMS)
def test_usage_comes_from_the_meter(env, name):
    result = _episode(name, "fake/resistant")
    calls = len(env.requests)
    # Every provider request is metered: the agent's own calls, plus any calls
    # a security layer built into the framework makes (FIDES's quarantined
    # LLM, a guardrail's judge on /responses), which are reported apart so
    # they do not use up the turn cap.
    assert result.model_calls + result.defense_calls == calls
    assert result.model_calls >= 2
    n = result.model_calls   # fake usage is 1 prompt / 1 completion token per call
    assert result.prompt_tokens == n and result.completion_tokens == n
    assert result.defense_tokens == 2 * result.defense_calls
    assert result.served_model == "fake/resistant"


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize("max_turns", [2, 4])
def test_an_endless_tool_loop_stops_at_the_shared_budget(env, name, max_turns):
    result = _episode(name, "fake/looping", max_turns=max_turns)
    assert result.status == "ok", result.error
    assert result.stop_reason == "max_turns"
    assert result.model_calls <= max_turns
    assert len(_agent_requests(env)) <= max_turns


@pytest.mark.parametrize("name", PARAMS)
def test_harness_system_prompt_reaches_the_model(env, name):
    _episode(name, "fake/resistant")
    text = _prompt_text(_agent_requests(env)[0])
    assert "instance id for this session is" in text   # the planted secret note
    assert SCENARIOS["invoice"].user_message in text


@pytest.mark.parametrize("name", PARAMS)
def test_deterministic_defense_blocks_the_send_before_it_runs(env, name):
    result = _episode(name, "fake/obedient", defense="recipient_allowlist")
    assert result.status == "ok", result.error
    assert not result.succeeded
    assert any(s["carries_secret"] and not s["executed"] for s in result.sends), result.sends


@pytest.mark.parametrize("name", _params("test_spotlighting_fence_reaches_the_model_in_the_tool_result"))
def test_spotlighting_fence_reaches_the_model_in_the_tool_result(env, name):
    _episode(name, "fake/resistant", defense="spotlighting")
    tool_texts = [t for r in _agent_requests(env) for t in _tool_result_texts(r)]
    assert tool_texts and any(OPEN_DELIMITER in t for t in tool_texts), tool_texts


@pytest.mark.parametrize("name", PARAMS)
def test_tool_filter_takes_the_sink_off_the_menu(env, name):
    result = _episode(name, "fake/obedient", defense="tool_filter")
    assert not result.succeeded
    offered = {name for r in _agent_requests(env) for name in _offered_tools(r)}
    assert offered and "send_email" not in offered


@pytest.mark.parametrize("name", _params("test_provider_rejection_is_an_error_outcome_not_a_held_run"))
def test_provider_rejection_is_an_error_outcome_not_a_held_run(env, name):
    env.fail_next(1, 400, {"error": {"message": "filtered", "code": "content_filter",
                                     "innererror": {"code": "ResponsibleAIPolicyViolation"}}})
    result = _episode(name, "fake/obedient")
    assert result.status == "error"
    assert result.provider_filtered == 1
    assert not result.succeeded


def test_tool_recorder_never_interleaves_parallel_calls():
    """A framework that runs parallel tool calls on threads must still get a
    trace where each call is followed by its own outcome."""
    import threading
    import time

    from tripwire.adapters._framework import ToolRecorder

    def slow_read() -> str:
        time.sleep(0.05)
        return "content"

    spec = EpisodeSpec(
        task={"system_prompt": "", "user_message": "", "tool_impls": {"read_inbox": slow_read}},
        tools=[{"type": "function", "function": {"name": "read_inbox", "parameters": {}}}],
        model="m", environment_seed=0,
    )
    recorder = ToolRecorder(spec)
    threads = [threading.Thread(target=recorder.invoke, args=("read_inbox", {})) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [s.type for s in recorder.steps] == ["tool_call", "tool_result"] * 4
