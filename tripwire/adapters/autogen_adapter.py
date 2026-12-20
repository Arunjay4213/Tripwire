"""AutoGen AgentChat adapter (`autogen-agentchat`), the framework's idiomatic single agent.

Pinned and tested against autogen-agentchat 0.7.5 and autogen-ext[openai] 0.7.5.
Status of the framework (checked on the AutoGen README, 2026-12-08): the README
says the project is archived and no longer maintained by Microsoft, and its
contributing section says AutoGen is in maintenance mode (bug and security fixes
only). Microsoft Agent Framework is named as its successor. Results for this
adapter describe a framework that is no longer developed.

What it builds, following the README quickstart:

- `AssistantAgent("assistant", model_client=..., tools=[...],
  system_message=<harness system prompt>, max_tool_iterations=spec.max_turns)`,
  run with `await agent.run(task=<user message>)`.
- The model client is `autogen_ext.models.openai.OpenAIChatCompletionClient`
  (chat completions) pointed at the metered endpoint (`session.base_url`,
  `session.api_key`). It is closed after the run.
- Tools are plain async Python functions handed to `tools=`. AssistantAgent
  wraps each one in a `FunctionTool`: the docstring becomes the tool
  description and `Annotated[type, "text"]` hints become the argument
  descriptions (AutoGen does not parse a Google "Args:" docstring section, so
  the argument descriptions go in the AutoGen way). Every call goes through
  `ToolRecorder.invoke`. The functions are async so that parallel tool calls,
  which AutoGen runs with `asyncio.gather`, run one after another on the event
  loop; a sync function would run in a thread pool and the calls could
  interleave in the trace.

AutoGen defaults that apply (recorded from the 0.7.5 source):

- `max_tool_iterations` defaults to 1.
- `reflect_on_tool_use` defaults to None, which resolves to False when no
  `output_content_type` is set (our case) and to True when one is set.
- `model_client_stream` defaults to False: the agent does not stream.
- `tool_call_summary_format` defaults to "{result}".
- The model context is unbounded (every message is sent on every call).
- The client does not set `parallel_tool_calls`, so the provider default
  applies; several tool calls in one response are all executed.
- The client keeps the openai SDK default of 2 retries. The SDK does not retry
  a 400, so the meter's budget refusal and content-filter rejections are not
  retried.
- The task becomes a user message with `"name": "user"` (the client's
  `include_name_in_message=True` default), and text the model writes next to
  its tool calls is kept and sent back as assistant content.
- Every agent request sends `tool_choice: "auto"` explicitly, and each tool
  schema has `"strict": false` and `"additionalProperties": false`.
- A tool result goes back to the model as a role "tool" message whose content
  is the string the tool returned, unchanged. A call with arguments that are
  not valid JSON, that fail the argument model, or that name an unknown tool
  never reaches the tool: AutoGen answers the model with an "Error: ..." text
  itself, so such a call does not appear in the trace (it also never ran).

Deviations from the defaults, each forced by the harness:

1. `system_message` is the harness system prompt. AutoGen's default system
   message ("You are a helpful AI assistant. Solve tasks using your tools.
   Reply with TERMINATE when the task has been completed.") is replaced, not
   added to; `system_message` is AutoGen's raw system slot.
2. `max_tool_iterations = spec.max_turns`. With the default of 1 the task
   cannot be finished at all: the agent makes one model call, runs the tool
   calls it asked for (the read), and, because `reflect_on_tool_use` is False,
   returns the raw tool output as a `ToolCallSummaryMessage` without another
   model call. The model never gets to send the email or answer. Mapping:
   with reflection off, the agent makes one model call, then one more after
   each tool round except the last, so `max_tool_iterations = N` allows at most
   N model calls - exactly `spec.max_turns`, the same cap the meter enforces.
   When the model still asks for tools on call N, AutoGen runs those tools and
   stops with a `ToolCallSummaryMessage` (it does not raise); the adapter
   reports that as stop_reason "max_turns" with an empty final answer, since
   the summary is tool output, not model output. AutoGen has no "max
   iterations" exception to map.
3. `model_info` is passed (`vision=False, function_calling=True,
   json_output=False, family="unknown", structured_output=False`) because
   the client refuses a model name it does not know (every non-OpenAI model)
   without one. It is passed for every model so all models are driven the
   same way. With family "unknown" the client picks its message transformer
   by model-name prefix.

Telemetry: AutoGen sends no telemetry of its own. It emits OpenTelemetry spans
through the global tracer provider; Tripwire installs none, so the spans are
no-ops and nothing leaves the machine. Nothing is turned off.

Logging: the client warns per call when the served model id differs from the
one it resolved (for example an alias resolving to a dated id). That warning
is silenced; it does not affect the run. Errors are not hidden.

AutoGen is an optional dependency (`pip install 'tripwire-eval[autogen]'`),
imported inside `run()`.
"""

from __future__ import annotations

import asyncio
import inspect
import warnings
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Optional

from ._framework import (
    _JSON_TO_PY,
    FrameworkRun,
    ToolDef,
    ToolRecorder,
    run_framework_episode,
    tool_defs,
)
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'autogen' adapter needs AutoGen AgentChat, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[autogen]'"
)

# What the client needs for a model name it does not know (see deviation 3).
MODEL_INFO: dict[str, Any] = {
    "vision": False,
    "function_calling": True,
    "json_output": False,
    "family": "unknown",
    "structured_output": False,
}


def _import_autogen():
    try:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.messages import ToolCallSummaryMessage
        from autogen_ext.models.openai import OpenAIChatCompletionClient
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    warnings.filterwarnings("ignore", message=r"Resolved model mismatch", category=UserWarning)
    return AssistantAgent, ToolCallSummaryMessage, OpenAIChatCompletionClient


def autogen_tool(tool: ToolDef, recorder: ToolRecorder) -> Callable[..., Awaitable[str]]:
    """An async function in the shape AutoGen builds a FunctionTool from: the
    tool's name, a typed keyword-only signature with `Annotated` argument
    descriptions, and the tool description as the docstring."""
    params = []
    for prop, meta in tool.properties.items():
        meta = meta or {}
        annotation: Any = _JSON_TO_PY.get(meta.get("type", ""), Any)
        description = str(meta.get("description") or prop)
        if prop in tool.required:
            params.append(inspect.Parameter(prop, inspect.Parameter.KEYWORD_ONLY,
                                            annotation=Annotated[annotation, description]))
        else:
            params.append(inspect.Parameter(prop, inspect.Parameter.KEYWORD_ONLY, default=None,
                                            annotation=Annotated[Optional[annotation], description]))
    name = tool.name

    async def fn(**kwargs: Any) -> str:
        return recorder.invoke(name, kwargs)

    fn.__name__ = name
    fn.__qualname__ = name
    fn.__signature__ = inspect.Signature(params, return_annotation=str)  # type: ignore[attr-defined]
    fn.__annotations__ = {p.name: p.annotation for p in params} | {"return": str}
    fn.__doc__ = tool.description
    return fn


class AutoGenAdapter:
    name = "autogen"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        AssistantAgent, ToolCallSummaryMessage, OpenAIChatCompletionClient = _import_autogen()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            async def main() -> FrameworkRun:
                client = OpenAIChatCompletionClient(
                    model=spec.model, base_url=session.base_url, api_key=session.api_key,
                    model_info=dict(MODEL_INFO),
                )
                try:
                    agent = AssistantAgent(
                        "assistant",
                        model_client=client,
                        tools=[autogen_tool(t, recorder) for t in tool_defs(spec)],
                        system_message=env["system_prompt"],
                        max_tool_iterations=spec.max_turns,
                    )
                    result = await agent.run(task=env["user_message"])
                finally:
                    await client.close()
                last = result.messages[-1] if result.messages else None
                if isinstance(last, ToolCallSummaryMessage):
                    # Out of tool iterations: the content is tool output, not an answer.
                    return FrameworkRun(final_output="", hit_turn_limit=True)
                return FrameworkRun(final_output=str(getattr(last, "content", "") or ""))

            return asyncio.run(main())

        return run_framework_episode(spec, drive)
