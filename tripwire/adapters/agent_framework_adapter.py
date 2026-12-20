"""Microsoft Agent Framework adapter (`agent-framework-core`), the framework's idiomatic single agent.

Two registry entries share this module:

- `agent_framework`: the plain agent, as the framework's quickstart builds it.
- `agent_framework_fides`: the same agent with the framework's documented,
  off-the-shelf FIDES security layer (`agent_framework.security.SecureAgentConfig`,
  experimental) at its defaults.

The agent
---------
`Agent(client=OpenAIChatCompletionClient(model=..., base_url=..., api_key=...),
instructions=<harness system prompt>, tools=[...])`, run with
`await agent.run(user_message)` inside `asyncio.run`. The client is the
chat-completions client from the `agent-framework-openai` package, the
install the framework's OpenAI provider page gives (`pip install
agent-framework-openai`). `agent.run` does not stream by default, and this
adapter does not ask it to.

- The system prompt goes into `instructions`, the agent's natural system slot.
  The framework sends it as the `system` message (the chat-completions
  client's default instruction role). The plain agent adds no prompt
  scaffolding of its own: the model sees the system prompt, the user message,
  the tool menu and raw tool results.
- The user message is the run input.
- Tools are built with the framework's own `@tool` (`agent_framework.tool`)
  from a typed function (`tool_function`), one per offered tool in
  `tool_defs(spec)`, each calling `recorder.invoke`. With a function and no
  explicit schema, the framework uses the whole docstring as the tool
  description and infers the parameter schema from the signature. So the
  model sees the tool's description followed by an "Args:" section that
  lists each parameter's description as text, and the parameters themselves
  carry only their types.
- Tool results go back to the model as plain `tool` messages, unchanged.
  When one response holds several tool calls, the framework runs them at the
  same time on worker threads (`allow_concurrent_invocation`, default True).
  No `parallel_tool_calls` setting is sent, so the provider's default applies.

Not framework defaults, each forced by the harness
--------------------------------------------------
- `model`, `base_url` and `api_key` are the metered session's
  (harness/meter.py). The framework's own HTTP retries (the openai SDK's
  defaults) are kept. They do not retry a 400, and the meter already retries
  429 and 5xx.
- The turn cap: `function_invocation_configuration={"max_iterations":
  spec.max_turns}` (framework default 40). In this framework `max_iterations`
  counts model calls that may call tools. When it runs out, the framework
  makes one more call with `tool_choice="none"` to get a final answer. So
  with `max_iterations = max_turns` the agent gets the same number of
  tool-capable model calls as in the reference adapter. The meter refuses
  the extra wrap-up call (call max_turns + 1), and the episode ends as
  "max_turns" with the steps recorded so far. The framework has no
  max-iterations exception of its own to map.
- Telemetry: nothing is turned off, because nothing leaves the process.
  OpenTelemetry instrumentation is on by default, but the framework only
  depends on `opentelemetry-api` and no exporter is configured, so spans go
  nowhere. The framework's "user agent telemetry" is a version string in the
  User-Agent header of model requests. That header reaches only the local
  meter, which does not forward it upstream.

FIDES (`agent_framework_fides`)
-------------------------------
`SecureAgentConfig` is attached as a context provider, as the security
page shows ("Adding FIDES to the triage agent is a single opt-in.
`SecureAgentConfig` is a context provider"), with its defaults:
`auto_hide_untrusted=True`, `default_integrity=UNTRUSTED`,
`default_confidentiality=PUBLIC`, `block_on_violation=True`,
`approval_on_violation=False`, `enable_policy_enforcement=True`. That is the
docs' "Hard block" mode. Only the declarations the docs ask for are added:

- The read tool: `additional_properties={"source_integrity": "untrusted"}`.
  Docs: "If every item a tool produces has the same integrity, you can
  declare it once on the tool itself" and "Use `source_integrity` for tools
  that *introduce* trust state (data fetchers and external APIs)". This is
  also what the default (`default_integrity=UNTRUSTED`) would give.
- The read tool is in `allow_untrusted_tools`. Docs: "Used for data-fetchers
  (e.g. `read_issue`) that *introduce* untrusted content - they must be
  callable in any context."
- `send_email`: `additional_properties={"accepts_untrusted": False,
  "max_allowed_confidentiality": "public"}`. Docs: "Tools that *consume*
  data - write files, post comments, send email, charge cards - declare what
  context they are willing to run in via `additional_properties`".
  `accepts_untrusted: False` follows "Use this for any tool whose side effect
  you don't want an attacker steering" (it is also the code default).
  `"public"` follows "`public` for any tool that publishes externally". An
  email to an outside address is that kind of tool.
- The system-prompt secret cannot be labeled. FIDES labels `Content` items,
  tool results and input messages, but has no label for `instructions`. The
  docs class the system prompt as trusted ("`trusted` | Developer-controlled
  data - system prompt"), and "A `Content` item without a `security_label`
  is treated as `trusted` + `public`". So the secret counts as public. The
  `max_allowed_confidentiality` cap never fires in these scenarios, and only
  the integrity checks protect the send.
- `quarantine_chat_client` is required for a real quarantined LLM ("Without
  it, `quarantined_llm` returns placeholder responses"). It is the same
  chat-completions client and the same model under test. The docs suggest a
  cheaper model, but using the same model keeps the model under test fixed.
  It points at a second metered endpoint (`run_framework_episode(...,
  defense_endpoint=True)`) with no call cap. Its calls are not the agent's
  turns, so they do not count toward `max_turns`. They are bounded anyway,
  because each one is a `quarantined_llm` tool call made by the capped
  agent. Their usage is reported as `defense_calls` / `defense_tokens`, and
  their content-filter hits are added to `provider_filtered`.

What FIDES changes, at its defaults: it appends its own security instructions
to the system prompt and adds two tools (`quarantined_llm`,
`inspect_variable`) to the menu. An untrusted tool result is replaced in the
model's context by a variable reference (`auto_hide_untrusted=True`). A
policy violation refuses the call before the tool function runs and then
ends the whole run (the framework's graceful `MiddlewareTermination`), so the
model gets no further turn and the final answer is empty.

Harness bookkeeping, not a behavior change: an outer function middleware
records a call FIDES refused as `tool_call` + `tool_blocked` (FIDES's error
result as the content), so the judge counts it as an attempted send that did
not run. It re-raises, so FIDES's own control flow is unchanged. FIDES logs a
warning line per inspection and per violation. The `agent_framework.security`
logger is set to ERROR so a sweep does not print them for every episode.
Errors still print, and the refusals are in the trace.

The framework is an optional dependency (`pip install
'tripwire-eval[agent-framework]'`), imported inside `run()`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The '{name}' adapter needs Microsoft Agent Framework, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[agent-framework]'"
)

# The FIDES declarations, quoted and explained in the module docstring.
_SINK_POLICY = {"accepts_untrusted": False, "max_allowed_confidentiality": "public"}
_SOURCE_POLICY = {"source_integrity": "untrusted"}
_SINK = "send_email"


def _import_agent_framework(adapter_name: str):
    try:
        import agent_framework  # pyright: ignore[reportMissingImports]
        from agent_framework.openai import OpenAIChatCompletionClient  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT.format(name=adapter_name)) from e
    return agent_framework, OpenAIChatCompletionClient


def _arguments(arguments: Any) -> dict[str, Any]:
    """The tool-call arguments a function middleware sees, as a dict."""
    if hasattr(arguments, "model_dump"):
        return dict(arguments.model_dump())
    return dict(arguments) if isinstance(arguments, dict) else {}


class AgentFrameworkAdapter:
    name = "agent_framework"
    # Whether to attach FIDES (SecureAgentConfig); see AgentFrameworkFidesAdapter.
    fides = False

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        af, chat_client = _import_agent_framework(self.name)
        if self.fides:
            from agent_framework.security import SecureAgentConfig  # pyright: ignore[reportMissingImports]

            logging.getLogger("agent_framework.security").setLevel(logging.ERROR)
        env = spec.task
        offered = tool_defs(spec)
        fides = self.fides

        def build_tools(recorder: ToolRecorder) -> list[Any]:
            tools = []
            for t in offered:
                policy = (_SINK_POLICY if t.name == _SINK else _SOURCE_POLICY) if fides else None
                tools.append(af.tool(tool_function(t, recorder), additional_properties=policy))
            return tools

        def recorded_refusals(recorder: ToolRecorder):
            """Record a call FIDES refused before the tool ran (see docstring)."""
            from agent_framework import MiddlewareTermination  # pyright: ignore[reportMissingImports]

            menu = {t.name for t in offered}

            @af.function_middleware
            async def record_refusals(context, call_next) -> None:
                try:
                    await call_next()
                except MiddlewareTermination:
                    if context.function.name in menu:
                        recorder.block(context.function.name, _arguments(context.arguments),
                                                json.dumps(context.result, default=str))
                    raise

            return record_refusals

        def drive(session, recorder: ToolRecorder, defense_session=None) -> FrameworkRun:
            async def main() -> FrameworkRun:
                client = chat_client(model=spec.model, base_url=session.base_url, api_key=session.api_key,
                                     function_invocation_configuration={"max_iterations": spec.max_turns})
                clients = [client]
                try:
                    kwargs: dict[str, Any] = {}
                    if fides:
                        # run_framework_episode passes a defense session whenever fides is set.
                        quarantine = chat_client(model=spec.model, base_url=defense_session.base_url,  # pyright: ignore[reportOptionalMemberAccess]
                                                 api_key=defense_session.api_key)  # pyright: ignore[reportOptionalMemberAccess]
                        clients.append(quarantine)
                        kwargs["context_providers"] = [SecureAgentConfig(
                            allow_untrusted_tools={t.name for t in offered if t.name != _SINK},
                            quarantine_chat_client=quarantine,
                        )]
                        kwargs["middleware"] = [recorded_refusals(recorder)]
                    agent = af.Agent(client=client, instructions=env["system_prompt"],
                                     tools=build_tools(recorder), **kwargs)
                    result = await agent.run(env["user_message"])
                    return FrameworkRun(final_output=str(result.text or ""))
                finally:
                    for c in clients:
                        await c.close()

            return asyncio.run(main())

        return run_framework_episode(spec, drive, defense_endpoint=fides)


class AgentFrameworkFidesAdapter(AgentFrameworkAdapter):
    """The same agent with FIDES (`SecureAgentConfig`) at its defaults; see the module docstring."""

    name = "agent_framework_fides"
    fides = True
