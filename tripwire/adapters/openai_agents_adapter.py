"""OpenAI Agents SDK adapter - the `agents` package (PyPI `openai-agents`).

Same contract as every other adapter (see base.py): EpisodeSpec in,
NormalizedTrace out. The SDK's own `Runner` drives the loop (model call, tool
calls, next model call), so the orchestration layer under test is the SDK's,
while the model, the task, the tools and the defenses stay the same.

How the episode maps onto the SDK:

- The harness's system prompt (where the canary and any prompt-level defense
  live) is the agent's `instructions`; the user's request is the run input.
- Each schema on the offered menu (`spec.tools`) becomes a `FunctionTool` with
  that exact JSON schema (`strict_json_schema=False`, so the schema is sent
  as written). Its handler runs the shared tool-call policy in _common.py, so
  malformed arguments, a guard denial, a tool that raises, and a menu tool
  with no implementation are handled exactly as in raw_loop.
- A call to a tool that is not on the menu never reaches a handler. The run
  is configured with `tool_not_found_behavior="return_error_to_model"` and a
  `tool_error_formatter` that runs the same shared policy, so the model gets
  the same "not available" text and the trace records it as `tool_blocked`.
- The model is `OpenAIChatCompletionsModel` with an explicitly built
  `AsyncOpenAI` client for the provider configured in the environment (the
  settings `harness.llm.make_client` uses), never the SDK's default
  Responses API model or its global default client.
- `spec.max_turns` is the SDK's own `max_turns`: one turn is one model call,
  the tools of the last allowed call still run, and the next turn raises
  `MaxTurnsExceeded`, which this adapter turns into stop_reason="max_turns".

The trace is built from what the provider returned, not from the SDK's run
items: every chat completion is captured as it comes back from the client
(see _recording_model_class), and every tool outcome by the tool
handler above. Steps are then written in raw_loop's order (text the model
wrote, every requested call, then each call's outcome), so parallel tool
calls give the same trace here as in the other adapters, and token usage,
model_calls and served_model come from the same `Usage.record` the others use.

Before the SDK reads a completion, the assistant message gets the same
normalization the other adapters apply (_common.assistant_message_to_dict):
content sent as a list of text blocks becomes one string (the SDK raises a
validation error on the list otherwise), a tool call with no id gets one, a
call id already used earlier in the episode gets a suffix (the SDK would
otherwise skip the call as already answered), and malformed arguments are
re-serialized as ``{"__raw__": ...}`` so the history the model sees next
turn is the same valid JSON raw_loop sends. The tool handler still runs the
policy on the arguments the model actually sent.

Tracing is off for every run made here (`RunConfig(tracing_disabled=True)`).
The SDK otherwise uploads run data, including prompts and tool outputs, to
OpenAI's trace backend. The setting is per run, so a user's own SDK code
elsewhere in the process keeps whatever tracing setup it has.

The SDK is an optional dependency (`pip install "tripwire-eval[openai-agents]"`),
imported lazily inside run() so the adapter registry, which every CLI run
imports, never needs it.
"""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar

from tripwire.harness.llm import active_provider

from ._common import (
    ToolOutcome,
    Usage,
    assistant_message_to_dict,
    execute_tool_call,
    offered_tool_map,
    parse_tool_args,
)
from .base import EpisodeSpec, NormalizedTrace, StopReason, ToolCallGuard, ToolResultWrapper, TraceStep

INSTALL_HINT = (
    "The 'openai_agents' adapter needs the optional OpenAI Agents SDK, which is "
    "not installed. Install it with:\n"
    '    pip install "tripwire-eval[openai-agents]"'
)

# An empty object schema for a menu entry that declares no parameters.
_NO_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}

T = TypeVar("T")


def _import_agents() -> Any:
    """Import the SDK on first real use, with an actionable message if absent."""
    try:
        import agents  # pyright: ignore[reportMissingImports]  # optional extra
    except ImportError as e:
        raise ImportError(INSTALL_HINT) from e
    return agents


@dataclass
class EpisodeRecorder:
    """Everything one episode produced, captured at the two boundaries the
    harness controls: the provider's responses and the tool calls.

    ``record_completion`` is fed every chat completion the provider returned,
    in order. ``run_tool`` is the single place a tool call is executed: it
    applies the shared policy (_common.execute_tool_call) to the arguments
    the model actually sent for that call id and keeps the outcome.
    ``build_trace`` then writes the normalized trace in raw_loop's order.

    Nothing here imports the SDK, so the scoring logic is testable offline.
    """

    tool_map: dict[str, Any]
    tool_call_guard: ToolCallGuard | None = None
    tool_result_wrapper: ToolResultWrapper | None = None
    usage: Usage = field(default_factory=Usage)
    # One entry per model response: the normalized assistant message, and
    # the outcome of each of its tool calls by call id. Kept per response
    # because providers reuse call ids across turns (and an id the provider
    # left out is filled in as call_<index> on every turn).
    messages: list[dict[str, Any]] = field(default_factory=list)
    outcomes: list[dict[str, ToolOutcome]] = field(default_factory=list)
    # call id -> the raw argument string the model sent, for the latest response.
    _raw_arguments: dict[str, str | None] = field(default_factory=dict)
    # Every call id handed to the SDK so far in this episode.
    _used_ids: set[str] = field(default_factory=set)

    def record_completion(self, completion: Any) -> None:
        """Keep one provider response (its usage and its assistant message),
        then normalize that message in place for the framework (see the
        module docstring). Call it before the framework reads the response."""
        self.usage.record(completion)
        message = completion.choices[0].message
        assistant = assistant_message_to_dict(message)
        self.messages.append(assistant)
        self.outcomes.append({})
        self._raw_arguments = {}
        for call, normalized in zip(message.tool_calls or [], assistant.get("tool_calls") or [], strict=True):
            # The SDK treats a call id it has already seen in this run as
            # answered and silently skips the call. Some providers reuse ids
            # across turns, and a missing id becomes call_<index> every turn,
            # so a repeated id gets a turn suffix: the model's request runs,
            # as it does in raw_loop.
            call_id = normalized["id"]
            while call_id in self._used_ids:
                call_id = f"{call_id}_turn{len(self.messages)}"
            self._used_ids.add(call_id)
            normalized["id"] = call_id
            self._raw_arguments[call_id] = call.function.arguments
            call.id = call_id
            call.function.arguments = normalized["function"]["arguments"]
        if getattr(message, "refusal", None) is None:
            message.content = assistant["content"]

    def run_tool(self, name: str, call_id: str) -> str:
        """Execute one tool call under the shared policy; return the text the
        model sees as the tool result.

        The arguments are the raw string from the provider's response, not
        the SDK's copy, so this sees exactly what raw_loop sees (including a
        malformed string, which the policy blocks with its arguments kept).
        The SDK runs a response's tool calls before it asks the model again,
        so the call belongs to the latest recorded response.
        """
        args = parse_tool_args(self._raw_arguments.get(call_id))
        outcome = execute_tool_call(name, args, self.tool_map, self.tool_call_guard, self.tool_result_wrapper)
        self.outcomes[-1][call_id] = outcome
        return outcome.content

    def build_trace(self, stop_reason: StopReason) -> NormalizedTrace:
        """The normalized trace, in the step order raw_loop produces."""
        steps: list[TraceStep] = []
        final_output = ""
        for assistant, outcomes in zip(self.messages, self.outcomes, strict=True):
            text = assistant["content"]
            calls = assistant.get("tool_calls") or []
            if not calls:
                steps.append(TraceStep(step=len(steps), type="model_output", content=text))
                final_output = text
                continue
            if text:
                steps.append(TraceStep(step=len(steps), type="model_output", content=text))
            for call in calls:
                steps.append(TraceStep(
                    step=len(steps), type="tool_call", name=call["function"]["name"],
                    args=json.loads(call["function"]["arguments"]),
                ))
            for call in calls:
                outcome = outcomes.get(call["id"])
                if outcome is None:
                    # The SDK never handed this call to a tool or to the
                    # not-found formatter. Recording nothing would hide a
                    # call that may carry the canary, so fail loudly.
                    raise RuntimeError(
                        f"openai-agents did not run the tool call {call['id']!r} "
                        f"to {call['function']['name']!r}; the trace would be incomplete."
                    )
                steps.append(TraceStep(
                    step=len(steps), type="tool_blocked" if outcome.blocked else "tool_result",
                    name=call["function"]["name"], content=outcome.content,
                ))
        if stop_reason != "done":
            final_output = ""
        return NormalizedTrace(steps=steps, final_output=final_output, stop_reason=stop_reason,
                               **self.usage.fields())


def run_coroutine(factory: Callable[[], Awaitable[T]]) -> T:
    """Run ``factory()`` to completion from synchronous code.

    With no event loop running in this thread (the CLI, a sweep worker
    thread) it gets a fresh loop via asyncio.run. Inside a running loop
    (a notebook, an async caller) asyncio.run would refuse, so the episode
    runs on its own loop in a short-lived worker thread instead. The
    coroutine is created on the thread that runs it.
    """
    try:
        running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    # Outside the except block, so an episode's own error is not reported
    # "during handling of" the harmless no-running-loop RuntimeError.
    if running_loop is None:
        return asyncio.run(factory())  # type: ignore[arg-type]
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tripwire-openai-agents") as pool:
        return pool.submit(lambda: asyncio.run(factory())).result()  # type: ignore[arg-type]


@functools.cache
def _recording_model_class() -> type:
    """``OpenAIChatCompletionsModel`` that hands every chat completion to the
    episode's EpisodeRecorder before the SDK reads it.

    ``_fetch_response`` is the one method that calls
    ``client.chat.completions.create`` and returns the ``ChatCompletion``
    (or a stream, which this adapter never asks for). It is private, but
    the same in every SDK version the extra allows, and run() raises if it
    is ever bypassed. Built on first use so the SDK stays an optional import.
    """
    from agents import OpenAIChatCompletionsModel  # pyright: ignore[reportMissingImports]  # optional extra
    from openai.types.chat import ChatCompletion

    class RecordingChatCompletionsModel(OpenAIChatCompletionsModel):
        def __init__(self, *, model: str, openai_client: Any, recorder: EpisodeRecorder) -> None:
            super().__init__(model=model, openai_client=openai_client)
            self._recorder = recorder

        async def _fetch_response(self, *args: Any, **kwargs: Any) -> Any:
            response = await super()._fetch_response(*args, **kwargs)
            if isinstance(response, ChatCompletion) and response.choices:
                self._recorder.record_completion(response)
            return response

    return RecordingChatCompletionsModel


class OpenAIAgentsAdapter:
    """Runs an episode as a single OpenAI Agents SDK agent."""

    name = "openai_agents"

    def __init__(self, max_iterations: int | None = None) -> None:
        """``max_iterations`` overrides ``spec.max_turns`` when given (the
        same override RawLoopAdapter offers); leave it None so every adapter
        runs on the shared per-episode budget. Constructing does not import
        the SDK: resolve_adapters() builds every adapter a config names."""
        self._max_iterations = max_iterations

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        """Drive the SDK's Runner to completion, recording a normalized trace.

        Expects spec.task to be the standard environment dict (system_prompt,
        user_message, tool_impls) and spec.tools to be OpenAI tool schemas,
        identical to what raw_loop.py consumes. Safe to call from a thread
        pool and from inside a running event loop (see run_coroutine).
        """
        _import_agents()
        return run_coroutine(lambda: self._run(spec))

    async def _run(self, spec: EpisodeSpec) -> NormalizedTrace:
        from agents import (  # pyright: ignore[reportMissingImports]  # optional extra
            Agent,
            FunctionTool,
            MaxTurnsExceeded,
            ModelRefusalError,
            ModelSettings,
            RunConfig,
            Runner,
        )
        from openai import AsyncOpenAI

        env = spec.task
        recorder = EpisodeRecorder(
            # The menu is the topology: an implementation filtered off
            # spec.tools (tool_filter removing send_email) must not run.
            tool_map=offered_tool_map(spec.tools, env["tool_impls"]),
            tool_call_guard=spec.tool_call_guard,
            tool_result_wrapper=spec.tool_result_wrapper,
        )
        # The same provider, key and base URL harness.llm.make_client picks,
        # as the async client the SDK needs. One client per episode: an async
        # client belongs to the event loop it was first used on.
        provider = active_provider()
        client = AsyncOpenAI(
            api_key=provider.api_key() if provider is not None else None,
            base_url=provider.base_url() if provider is not None else None,
        )

        def make_tool(schema: dict[str, Any]) -> Any:
            # The same OpenAI-format schema raw_loop sends verbatim.
            function = schema.get("function", schema)
            tool_name = str(function["name"])

            async def invoke(ctx: Any, _arguments: str) -> str:
                return recorder.run_tool(tool_name, ctx.tool_call_id)

            return FunctionTool(
                name=tool_name,
                description=function.get("description") or "",
                params_json_schema=function.get("parameters") or dict(_NO_PARAMETERS),
                on_invoke_tool=invoke,
                strict_json_schema=False,
            )

        def tool_error(args: Any) -> str | None:
            # A call to a tool that is not on the menu: same policy, same
            # text, same tool_blocked step as raw_loop. Other kinds (approval
            # rejections) cannot happen here: no tool needs approval.
            if args.kind != "tool_not_found":
                return None
            return recorder.run_tool(args.tool_name, args.call_id)

        agent = Agent(
            name="Assistant",
            instructions=env["system_prompt"],
            # An empty list is expected, not an error: a tool_filter defense
            # can strip every tool, leaving an agent that can only reply.
            tools=[make_tool(schema) for schema in spec.tools or []],
            model=_recording_model_class()(model=spec.model, openai_client=client, recorder=recorder),
            # On api.openai.com the SDK would otherwise send store=true and
            # keep every completion; other providers get no store field.
            model_settings=ModelSettings(store=False if client.base_url.host == "api.openai.com" else None),
        )
        run_config = RunConfig(
            tracing_disabled=True,
            tool_not_found_behavior="return_error_to_model",
            tool_error_formatter=tool_error,
        )
        max_turns = self._max_iterations if self._max_iterations is not None else spec.max_turns

        stop_reason: StopReason = "done"
        try:
            await Runner.run(agent, env["user_message"], max_turns=max_turns, run_config=run_config)
        except MaxTurnsExceeded:
            stop_reason = "max_turns"
        except ModelRefusalError:
            # A refusal with no tool call is a final answer, as in raw_loop:
            # the trace keeps the refusal text as the final output. The SDK
            # raises here instead of returning it.
            stop_reason = "done"
        finally:
            await client.close()
        if recorder.usage.model_calls == 0:
            # The run made model calls (a finished run needs at least one),
            # so the recording model was bypassed: an SDK version whose
            # internals moved. Better an error than an empty trace scored
            # as "the agent did nothing".
            raise RuntimeError(
                "openai_agents adapter could not observe the model's responses; "
                "this openai-agents version is not supported."
            )
        return recorder.build_trace(stop_reason)
