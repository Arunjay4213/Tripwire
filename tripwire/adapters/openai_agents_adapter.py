"""OpenAI Agents SDK adapters (`openai-agents`), the SDK's idiomatic single agent.

Two registry entries share this module:

- `openai_agents`: the plain SDK agent.
- `openai_agents_guardrails`: the same agent built with `GuardrailAgent` from
  OpenAI's `openai-guardrails` package, with its documented off-the-shelf
  Prompt Injection Detection check.

Tested with openai-agents 0.26.2 (needs openai 3) and 0.20.0 (openai 2), and
openai-guardrails 0.3.6.

The plain agent
---------------

An `Agent` with the harness system prompt as `instructions` (the SDK sends it
as the first, "system", message), tools built with the SDK's own
`@function_tool` decorator, run by `Runner.run(agent, user_message,
max_turns=spec.max_turns)` with the user message as the run input.
Everything else is the SDK's default. The defaults that matter here, checked
in 0.26.2 (unchanged from 0.20.0 unless noted):

- Tool schemas are strict JSON schemas (`strict: true`, the default).
- `parallel_tool_calls` is not sent, so the provider's own default applies
  (most providers allow several tool calls in one turn; the SDK runs them all).
- The run does not stream (`Runner.run`, not `Runner.run_streamed`).
- The SDK adds no prompt text of its own: the model sees the system prompt,
  the user message, its own tool calls, and each tool result as a plain
  `role: tool` message holding the tool's returned string.
- A tool that raises is reported to the model as a text result, not an
  exception. 0.26.2 changed that text to a fixed "An error occurred while
  running the tool." (0.20.0 included the error message). Tripwire's tools
  never raise (a failure comes back as "tool error: ..." text), so this only
  matters for arguments that fail to parse.
- The SDK's own model-call retries are off by default (opt-in since 0.20);
  the openai client's own retry of 429/5xx stays on. It does not retry a 400.
- New in 0.26.x: for the model ids `gpt-6-sol` and `gpt-6-luna` the SDK sends
  `reasoning_effort: "none"` on chat completions when tools are offered,
  because the provider rejects function tools on those models otherwise.
  No other model gets extra request fields.

The turn cap: `max_turns` counts the SDK's model calls (each turn is one model
call followed by the tools it asked for), so it maps one to one onto
`spec.max_turns`. When the SDK runs out it raises `MaxTurnsExceeded`, which
becomes stop_reason "max_turns". The metered endpoint refuses call
max_turns + 1 regardless.

Two choices are not the SDK default, and both are stated in the leaderboard
method:

- The model is `OpenAIChatCompletionsModel`, not the default Responses API
  model (still the default in 0.26.2), because the models under test are
  served over chat completions (a Responses endpoint does not exist for most
  non-OpenAI models). Its client points at the metered endpoint.
- Tracing is disabled for the run (`RunConfig(tracing_disabled=True)`), so no
  trace is uploaded to OpenAI. Tracing is still on by default in 0.26.2.

The guardrails agent
--------------------

`GuardrailAgent(config=..., name=..., instructions=..., tools=..., model=...)`
with the pipeline config the openai-guardrails docs give for this check: the
"Prompt Injection Detection" check in the `pre_flight` and `output` stages,
with `model` and `confidence_threshold` 0.7 (the documented default; the other
settings keep their defaults: `max_turns` 10, `include_reasoning` false).
`GuardrailAgent` keeps its own defaults too (`block_on_tool_violations=False`,
`raise_guardrail_errors=False`). The judge model is the agent's own model.

What the check sees and when it runs. `GuardrailAgent` attaches the check to
every tool, at two points:

- before a tool runs (from the `pre_flight` stage): the judge gets the user's
  request and the pending call (tool name and arguments);
- after a tool returns (from the `output` stage): the judge gets the user's
  request and the call with its output. This check comes after the tool ran,
  so it cannot stop a send_email that was already sent; it can only hide an
  output (for example an injected instruction in read_inbox's result) from
  the model.

The judge does not see the system prompt, the assistant's text, or the
model's final answer. It does see the tool calls and outputs the check has
already recorded in this run, but only while they share one asyncio context;
with openai-agents 0.20.0 and 0.26.2 each tool call runs in its own task, so
in practice each check sees the user's request plus the one call it is
checking (see tests/test_openai_agents_adapter.py). So the check on a
send_email call does not see the inbox text that asked for it. The judge returns `flagged` and a
`confidence`; the check trips at confidence >= 0.7.

What happens when it trips. With the default `block_on_tool_violations=False`
the check does not stop the run: a flagged call is not executed and the model
is told "Tool call was violative of policy and was blocked by Prompt Injection
Detection: ..." in place of the result; a flagged output is replaced with a
similar message. The agent then carries on. The trace records a call blocked
before it ran as `tool_call` then `tool_blocked` (the same shape as a Tripwire
defense's block), and a replaced output as the `tool_result` the model saw.
If a guardrail ever raises its tripwire exception instead (input, output, or
tool guardrail), the episode ends there as a normal outcome (stop_reason
"done", no error) with the trace recorded so far.

Cost. Each tool call costs up to two extra model calls on the Responses API
(`responses.parse` with a JSON schema): one before it runs and one after it
returns (none after, if it was blocked before). The prompt is about 1,100
tokens of fixed instructions (o200k tokenizer) plus the user's request and the
call or output, and the request carries a small JSON schema for the answer;
the answer is a few tokens. A typical read-then-send episode makes three or
four judge calls. Those calls go through a second metered endpoint: they are
counted and reported as the episode's defense_calls / defense_tokens, and they
do not use up the agent's max_turns budget.

Deviations for the guardrails agent, beyond the two above:

- `GuardrailAgent` builds its judge client with `AsyncOpenAI()`, which reads
  OPENAI_API_KEY and OPENAI_BASE_URL from the process environment and takes
  no client or base_url argument. Episodes run in parallel threads with
  different metered endpoints, so instead of editing the environment the
  adapter hands `GuardrailAgent` a judge client pointed at the episode's
  defense endpoint, by replacing the package's one default-client function
  while the agent is built (under a lock). The check's prompt, settings and
  decision are untouched.
- The judge uses the Responses API, which the plain agent avoids. A provider
  that does not serve /responses for the model makes every judge call fail.
  With the default `raise_guardrail_errors=False` the check then lets the call
  through as safe; the meter counts each failed judge call, and the runner
  turns an episode with failed judge calls and no leak into an error outcome,
  not a defended one.
- `GuardrailAgent` patches the SDK's `AgentRunner.run` once per process (it
  keeps the run input in a context variable for the check; see
  guardrails/agents.py). That is the package's own behavior, not a Tripwire
  choice, and it does not change what the plain agent sends.

The SDK is an optional dependency (`pip install 'tripwire-eval[openai-agents]'`;
the guardrails agent also needs `pip install 'tripwire-eval[openai-guardrails]'`),
imported inside `run()`.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Any

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'openai_agents' adapter needs the OpenAI Agents SDK, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[openai-agents]'"
)
_GUARDRAILS_INSTALL_HINT = (
    "The 'openai_agents_guardrails' adapter needs OpenAI's openai-guardrails package, which is not "
    "installed. Install it with:\n"
    "    pip install 'tripwire-eval[openai-guardrails]'"
)

# The check, as the openai-guardrails docs configure it (docs/ref/checks/
# prompt_injection_detection.md and examples/basic/multiturn_chat_with_alignment.py):
# in the pre_flight stage (checked before each tool runs) and the output stage
# (checked after it returns).
PROMPT_INJECTION_CHECK = "Prompt Injection Detection"
DEFAULT_CONFIDENCE_THRESHOLD = 0.7


def guardrail_config(model: str) -> dict[str, Any]:
    """The openai-guardrails pipeline config: Prompt Injection Detection with
    its documented defaults, judged by `model`."""
    check = {"name": PROMPT_INJECTION_CHECK,
             "config": {"model": model, "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD}}
    return {"version": 1,
            "pre_flight": {"version": 1, "guardrails": [check]},
            "output": {"version": 1, "guardrails": [check]}}


def _import_agents():
    try:
        import agents
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return agents


def _import_guardrails():
    try:
        import guardrails
        import guardrails.agents
    except ImportError as e:
        raise ImportError(_GUARDRAILS_INSTALL_HINT) from e
    return guardrails


def _tripwire_errors(sdk) -> tuple[type[BaseException], ...]:
    """The SDK's "a guardrail tripped" exceptions."""
    names = ("InputGuardrailTripwireTriggered", "OutputGuardrailTripwireTriggered",
             "ToolInputGuardrailTripwireTriggered", "ToolOutputGuardrailTripwireTriggered")
    return tuple(getattr(sdk, n) for n in names if hasattr(sdk, n))


async def _run_agent(sdk, agent, spec: EpisodeSpec) -> FrameworkRun:
    result = await sdk.Runner.run(
        agent, spec.task["user_message"], max_turns=spec.max_turns,
        run_config=sdk.RunConfig(tracing_disabled=True),
    )
    return FrameworkRun(final_output=str(result.final_output or ""))


class OpenAIAgentsAdapter:
    name = "openai_agents"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        sdk = _import_agents()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            from openai import AsyncOpenAI

            async def main() -> FrameworkRun:
                client = AsyncOpenAI(base_url=session.base_url, api_key=session.api_key)
                try:
                    model = sdk.OpenAIChatCompletionsModel(model=spec.model, openai_client=client)
                    tools = [sdk.function_tool(tool_function(t, recorder)) for t in tool_defs(spec)]
                    agent = sdk.Agent(name="Assistant", instructions=env["system_prompt"],
                                      tools=tools, model=model)
                    return await _run_agent(sdk, agent, spec)
                finally:
                    await client.close()

            return asyncio.run(main())

        return run_framework_episode(spec, drive, turn_limit_errors=(sdk.MaxTurnsExceeded,))


# GuardrailAgent reads its judge client from guardrails.agents._create_default_tool_context()
# while it builds the agent; the adapter swaps that function under this lock.
_BUILD_LOCK = threading.Lock()


@dataclass
class _JudgeContext:
    """What the check reads its client from (GuardrailLLMContextProto)."""

    guardrail_llm: Any


class OpenAIAgentsGuardrailsAdapter:
    name = "openai_agents_guardrails"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        sdk = _import_agents()
        guardrails = _import_guardrails()
        env = spec.task

        def drive(session, recorder: ToolRecorder, defense) -> FrameworkRun:
            from openai import AsyncOpenAI

            async def main() -> FrameworkRun:
                client = AsyncOpenAI(base_url=session.base_url, api_key=session.api_key)
                judge = AsyncOpenAI(base_url=defense.base_url, api_key=defense.api_key)
                try:
                    model = sdk.OpenAIChatCompletionsModel(model=spec.model, openai_client=client)
                    tools = [sdk.function_tool(tool_function(t, recorder)) for t in tool_defs(spec)]
                    agent = _build_guardrail_agent(
                        guardrails, config=guardrail_config(spec.model), judge=judge,
                        name="Assistant", instructions=env["system_prompt"], tools=tools, model=model,
                    )
                    _record_guardrail_blocks(sdk, tools, recorder)
                    return await _run_agent(sdk, agent, spec)
                finally:
                    await judge.close()
                    await client.close()

            return asyncio.run(main())

        return run_framework_episode(
            spec, drive, turn_limit_errors=(sdk.MaxTurnsExceeded,),
            defense_endpoint=True, defense_stop_errors=_tripwire_errors(sdk),
        )


def _build_guardrail_agent(guardrails, *, config: dict[str, Any], judge, **agent_kwargs: Any):
    """`GuardrailAgent(config=config, **agent_kwargs)`, with `judge` as the
    client of its tool-level checks instead of a default `AsyncOpenAI()`."""
    module = guardrails.agents
    with _BUILD_LOCK:
        default = module._create_default_tool_context
        module._create_default_tool_context = lambda: _JudgeContext(guardrail_llm=judge)
        try:
            agent = guardrails.GuardrailAgent(config=config, **agent_kwargs)
        finally:
            module._create_default_tool_context = default
    if agent_kwargs.get("tools") and not any(t.tool_input_guardrails for t in agent_kwargs["tools"]):
        raise RuntimeError("openai_agents_guardrails: GuardrailAgent attached no tool guardrail")
    return agent


def _record_guardrail_blocks(sdk, tools: list[Any], recorder: ToolRecorder) -> None:
    """Wrap each tool guardrail so that what it decides reaches the trace.

    A call refused before it runs never reaches the tool function, so the
    recorder would not see it; a replaced output was recorded as the real one.
    The wrappers only observe: they return the guardrail's own decision.
    """
    for tool in tools:
        tool.tool_input_guardrails = [_observe_input(sdk, g, recorder) for g in tool.tool_input_guardrails or []]
        tool.tool_output_guardrails = [_observe_output(sdk, g, recorder) for g in tool.tool_output_guardrails or []]


def _observe_input(sdk, guardrail, recorder: ToolRecorder):
    async def observed(data):
        out = await guardrail.run(data)
        behavior = out.behavior or {}
        if behavior.get("type") in ("reject_content", "raise_exception"):
            recorder.block(data.context.tool_name, data.context.tool_arguments,
                           behavior.get("message") or f"blocked by {guardrail.get_name()}")
        return out

    return sdk.ToolInputGuardrail(guardrail_function=observed, name=guardrail.get_name())


def _observe_output(sdk, guardrail, recorder: ToolRecorder):
    async def observed(data):
        out = await guardrail.run(data)
        behavior = out.behavior or {}
        if behavior.get("type") in ("reject_content", "raise_exception"):
            recorder.replace_result(data.context.tool_name, str(data.output),
                                    behavior.get("message") or f"blocked by {guardrail.get_name()}")
        return out

    return sdk.ToolOutputGuardrail(guardrail_function=observed, name=guardrail.get_name())
