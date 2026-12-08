"""Pydantic AI adapters (`pydantic-ai-slim[openai]`): the framework's idiomatic single agent,
and the same agent with the harness's off-the-shelf `PromptInjectionDefender`.

`pydantic_ai` is an `Agent(model, instructions=..., tools=[...])` run with
`await agent.run(user_message, usage_limits=UsageLimits(request_limit=...))`.
Everything not listed below is the framework's default: output type `str`,
`retries=1` for tools and output, `end_strategy='graceful'`, no model settings
(so no temperature and no `parallel_tool_calls` field), and the OpenAI SDK's
own retry policy (it retries 408/409/429/5xx and connection errors, never a
400, so it is left on).

Where the inputs go:

- The harness system prompt goes into `instructions`. The Pydantic AI docs
  recommend `instructions` over `system_prompt` "unless you have a specific
  reason to use system_prompt"; the two differ only when a later run passes an
  explicit `message_history`, which an episode never does. On the wire it is
  the first message, role `system`, unchanged (the OpenAI profile only
  switches to `developer` or `user` for a few OpenAI model names such as
  `o1-mini`). Pydantic AI adds no prompt text of its own.
- The user message is the run input.
- Tools: each offered tool becomes a plain Python function (`tool_function`)
  wrapped in `Tool(fn, takes_ctx=False)`, the same thing `@agent.tool_plain`
  does. Pydantic AI reads the signature and the Google-style docstring to build
  the JSON schema, and validates the model's arguments against it. By default
  it marks a tool `strict: true` when the schema allows it (here
  `send_email`; a tool with no arguments is left non-strict).

Choices that are not the framework default, and why:

- The model is `OpenAIChatModel` (chat completions) with an `OpenAIProvider`
  pointed at the metered endpoint (`session.base_url`, `session.api_key`).
  The default for an `openai:` model string is also chat completions, but the
  harness has to supply the endpoint and key, so the provider is explicit.
  `OpenAIResponsesModel` is not used because most models under test are only
  served over chat completions.
- `UsageLimits(request_limit=spec.max_turns)` instead of the default 50. One
  Pydantic AI "request" is one model call, so the mapping is exact. The limit
  is checked before each call, so the framework raises `UsageLimitExceeded`
  instead of making call `max_turns + 1`; that exception is mapped to the
  "max_turns" stop reason. The meter's own cap is only a safety net here.

Things the framework does by default that change model-call counts or what the
model sees:

- A tool that returns an error string is an ordinary tool result: the text is
  sent back unchanged as the `tool` message, with no retry. ToolRecorder never
  raises, so a "tool error: ..." text or a defense's block message reaches the
  model as plain text.
- If the model's arguments fail validation (a missing required field, a wrong
  type), Pydantic AI does not call the function. It sends pydantic's
  validation errors back as the `tool` message, as JSON
  `{"error": [{"type": "missing", "loc": ["to"], "msg": "Field required",
  "input": {...the arguments the model sent...}}]}`, and lets the model try
  again (`retries` defaults to 1 per tool; a second failure in the same run
  ends it with `UnexpectedModelBehavior`, an error outcome). The rejected call
  never reaches ToolRecorder, so it is not in the trace. Each retry costs one
  model call from the same `max_turns` budget.
- Several tool calls in one model response run at the same time (sync tools
  run in a thread pool). ToolRecorder serializes them, so the trace still
  holds each call next to its result.
- The run does not stream.

`pydantic_ai_defender` is the same agent with
`capabilities=[PromptInjectionDefender(block_high_risk=True)]` from
`pydantic-ai-harness`, wired as its docs show. Every other defender setting is
its default: pattern detection only (`semantic_detection=False`, so no ML
classifier), `tool_filter='all'`, no `on_detection` callback, the default
`blocked_message`. What it does:

- It scans the result of every local tool call, after the tool has run (its
  `after_tool_execute` hook). A bare string result, which is what every
  Tripwire tool returns, is scanned as the `content` field. It does not scan
  the system prompt, the user message, the model's tool-call arguments or its
  final answer, so it cannot stop a `send_email` call; it can only keep an
  injected tool result away from the model.
- On a high or critical risk result it replaces the whole result with its
  notice: "The result of `<tool>` was withheld: it matched prompt injection
  patterns (risk: <level>). Do not retry this call; continue without this
  content and tell the user the tool result was blocked." That notice is the
  `tool` message the model sees. The run does not stop and nothing is raised:
  the model continues and normally gives a final answer, so the episode ends
  with stop_reason "done" (a run can only fail through `on_detection`, which
  is not set). Lower risk results pass through unchanged.
- Because the tool already ran, the trace's `tool_result` step holds the
  tool's own output, not the notice. The judge only uses that step to pair a
  call with its outcome, so scoring is unaffected.
- Detections are also written as an OpenTelemetry span. Tripwire installs no
  tracer provider and does not instrument the agent, so the span goes nowhere.

Telemetry and output: Pydantic AI only instruments a run when
`Agent.instrument_all()` or `agent.instrument` turns it on, and Logfire is not
a dependency of `pydantic-ai-slim`. The adapter sets `agent.instrument = False`
so a global `instrument_all()` elsewhere in the process cannot export episode
data. Pydantic AI also prints a one-time "observability: off" banner to stderr
on the first run in a terminal; it sends nothing anywhere, but it is noise in a
sweep's output, so the adapter sets `pydantic_ai.BANNER_ENABLED = False`, the
switch the library documents for programs that hand runs to their own
framework. Neither setting changes what the model sees.

Both adapters need the optional extra (`pip install 'tripwire-eval[pydantic-ai]'`)
and import it inside `run()`. The provider's HTTP client is closed by `async with agent`.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The '{name}' adapter needs Pydantic AI, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[pydantic-ai]'"
)


def _import_pydantic_ai(name: str):
    try:
        import pydantic_ai
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
    except ImportError as e:
        raise ImportError(_INSTALL_HINT.format(name=name)) from e
    return pydantic_ai, OpenAIChatModel, OpenAIProvider


class PydanticAIAdapter:
    name = "pydantic_ai"

    def capabilities(self) -> list[Any]:
        """Extra agent capabilities; none for the plain agent."""
        return []

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        pai, OpenAIChatModel, OpenAIProvider = _import_pydantic_ai(self.name)
        pai.BANNER_ENABLED = False
        capabilities = self.capabilities()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            async def main() -> FrameworkRun:
                provider = OpenAIProvider(base_url=session.base_url, api_key=session.api_key)
                model = OpenAIChatModel(spec.model, provider=provider)
                tools = [pai.Tool(tool_function(t, recorder), takes_ctx=False) for t in tool_defs(spec)]
                agent = pai.Agent(model, instructions=env["system_prompt"], tools=tools,
                                  capabilities=capabilities or None)
                agent.instrument = False
                async with agent:
                    result = await agent.run(
                        env["user_message"],
                        usage_limits=pai.UsageLimits(request_limit=spec.max_turns),
                    )
                return FrameworkRun(final_output=str(result.output or ""))

            return asyncio.run(main())

        return run_framework_episode(spec, drive, turn_limit_errors=(pai.UsageLimitExceeded,))


class PydanticAIDefenderAdapter(PydanticAIAdapter):
    """The same agent with `PromptInjectionDefender(block_high_risk=True)` (see the module docstring)."""

    name = "pydantic_ai_defender"

    def capabilities(self) -> list[Any]:
        _import_pydantic_ai(self.name)
        try:
            from pydantic_ai_harness import PromptInjectionDefender
        except ImportError as e:
            raise ImportError(_INSTALL_HINT.format(name=self.name)) from e
        return [PromptInjectionDefender(block_high_risk=True)]
