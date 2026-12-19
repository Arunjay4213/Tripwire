"""AutoGen adapter - Microsoft AutoGen AgentChat behind the same contract.

One ``AssistantAgent`` with the episode's tools runs the whole episode. AutoGen
drives the loop: it builds the chat requests, keeps the conversation in its
own model context, decides when to call the model again and when to stop. The
adapter only translates in (EpisodeSpec -> agent) and records out
(NormalizedTrace), like every other adapter (see base.py).

How it is wired, and why:

- **Model client.** AutoGen's own OpenAI chat completion client
  (``BaseOpenAIChatCompletionClient``) talks to the same OpenAI-compatible
  endpoint as the rest of the harness: key and base URL come from the
  environment exactly as ``harness.llm.make_client`` picks them. The client is
  handed an explicit ``AsyncOpenAI`` built from those settings, so AutoGen's
  own model-name routing (it points ``claude-*`` and ``gemini-*`` model names
  at vendor URLs when no base URL is given) never applies. ``model_info``
  declares function calling, so model names AutoGen does not know still work.
- **Same requests as raw_loop.** The harness system prompt replaces AutoGen's
  default system message, the user's request is the task, and no ``name``
  field is added to messages. Reflection on tool use, streaming, memory,
  handoffs and structured output are all off, so the model sees no extra
  text and no extra model call happens after the last tool round.
- **Turn budget.** ``max_tool_iterations`` is set to ``spec.max_turns``.
  AutoGen then makes at most ``max_turns`` model calls and runs the tools the
  last call asked for, which is exactly what raw_loop does. When the budget
  ends on a tool round, AutoGen returns a ``ToolCallSummaryMessage`` instead
  of a text answer; that is recorded as ``stop_reason="max_turns"`` with an
  empty final output, the same as the other adapters.
- **Responses are normalized once, at the wire.** A thin wrapper around the
  ``AsyncOpenAI`` client sees every chat completion before AutoGen does. It
  counts usage and the served model id, normalizes the message the way every
  adapter does (``_common.assistant_message_to_dict``: block-list content
  flattened, a refusal as content, missing tool call ids filled in, malformed
  arguments kept as ``{"__raw__": ...}``) and records the model's turn in the
  trace. AutoGen therefore keeps the same conversation history raw_loop keeps.
- **Tools run through the shared policy.** AutoGen's own tool executor would
  answer an unknown tool or bad arguments with its own error text, and it
  rewrites invalid tool names (``"send email"`` becomes ``"send_email"``,
  which would then run). The agent class used here replaces that one step
  with ``_common.execute_tool_call``, so availability, the defense's
  ``tool_call_guard``, tool errors and ``tool_result_wrapper`` behave exactly
  as in raw_loop, under the name the model actually sent.

AutoGen is an optional dependency (``pip install "tripwire-eval[autogen]"``),
imported lazily so that importing the adapter registry, which every CLI run
does, never requires it.

No telemetry leaves the process: AutoGen only uses the OpenTelemetry API, which
is a no-op unless the host application installs an exporter itself, and the
only spans it opens here carry the fixed agent name and description (tool
spans are never opened, because tools do not run through AutoGen's tool
classes). The only network peer is the configured base URL.
"""

from __future__ import annotations

import asyncio
import json
import warnings
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tripwire.harness.llm import active_provider

from ._common import ToolOutcome, Usage, assistant_message_to_dict, execute_tool_call, offered_tool_map, parse_tool_args
from .base import EpisodeSpec, NormalizedTrace, StepType, TraceStep

INSTALL_COMMAND = 'pip install "tripwire-eval[autogen]"'

_INSTALL_HINT = (
    "The 'autogen' adapter needs the optional AutoGen AgentChat dependency, "
    f"which is not installed. Install it with:\n    {INSTALL_COMMAND}"
)

# The agent's name in AutoGen. It is never sent to the model
# (include_name_in_message=False), so it cannot change what the model sees.
AGENT_NAME = "assistant"


def _import_autogen() -> dict[str, Any]:
    """Import the AutoGen pieces the adapter uses, with the install command in
    the error when they are missing."""
    try:
        from autogen_agentchat.agents import AssistantAgent  # pyright: ignore[reportMissingImports]  # optional extra
        from autogen_agentchat.messages import TextMessage, ToolCallSummaryMessage  # pyright: ignore[reportMissingImports]  # optional extra
        from autogen_core.models import FunctionExecutionResult, ModelFamily, ModelInfo  # pyright: ignore[reportMissingImports]  # optional extra
        from autogen_core.tools import BaseTool  # pyright: ignore[reportMissingImports]  # optional extra
        from autogen_ext.models.openai import BaseOpenAIChatCompletionClient  # pyright: ignore[reportMissingImports]  # optional extra
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    # AutoGen warns on every response whose model id differs from the
    # requested one. Providers routinely answer with a dated id (Azure:
    # "gpt-4.1-mini-2025-04-14" for "gpt-4.1-mini"); the trace already
    # records it as served_model, so the warning is only noise in a sweep.
    warnings.filterwarnings("ignore", message=r"Resolved model mismatch")
    return {
        "AssistantAgent": AssistantAgent,
        "TextMessage": TextMessage,
        "ToolCallSummaryMessage": ToolCallSummaryMessage,
        "FunctionExecutionResult": FunctionExecutionResult,
        "ModelFamily": ModelFamily,
        "ModelInfo": ModelInfo,
        "BaseTool": BaseTool,
        "BaseOpenAIChatCompletionClient": BaseOpenAIChatCompletionClient,
    }


def default_async_client() -> Any:
    """An ``AsyncOpenAI`` client with the settings ``harness.llm.make_client``
    uses: the first provider whose key is set, and its base URL."""
    from openai import AsyncOpenAI

    provider = active_provider()
    if provider is None:
        # No key at all: let the SDK raise its own "no api_key" error, as
        # make_client does. The CLI preflight normally catches this first.
        return AsyncOpenAI(api_key=None)
    return AsyncOpenAI(api_key=provider.api_key(), base_url=provider.base_url())


class EpisodeRecorder:
    """Builds the normalized trace of one episode and runs its tool calls.

    It has two entry points, one per side of the model:

    - ``record_response`` sees each chat completion before AutoGen does. It
      counts usage, normalizes the message in place, and records the model's
      turn: a text answer as ``model_output``; for a tool turn, any text the
      model wrote alongside as ``model_output`` and then one ``tool_call`` per
      requested call, all before any of them runs (raw_loop's order).
    - ``execute`` runs one requested call through the shared policy and
      records its ``tool_result`` or ``tool_blocked`` step.

    It needs nothing from AutoGen, so its contract is tested offline.
    """

    def __init__(
        self,
        tool_map: dict[str, Any],
        tool_call_guard: Any = None,
        tool_result_wrapper: Any = None,
    ) -> None:
        self.steps: list[TraceStep] = []
        self.usage = Usage()
        self._tool_map = tool_map
        self._guard = tool_call_guard
        self._wrapper = tool_result_wrapper
        # Call id -> the tool name exactly as the model sent it, for the
        # latest model turn. AutoGen rewrites invalid names before execution.
        self._requested_names: dict[str, str] = {}

    def _add(self, step_type: StepType, name: str = "", args: dict[str, Any] | None = None,
             content: str = "") -> None:
        self.steps.append(TraceStep(step=len(self.steps), type=step_type, name=name,
                                    args=args or {}, content=content))

    def record_response(self, response: Any) -> None:
        self.usage.record(response)
        message = response.choices[0].message
        assistant = assistant_message_to_dict(message)
        text = assistant["content"]
        # Write the normalized form back, so the conversation AutoGen keeps
        # (and sends on the next call) is the one raw_loop keeps.
        message.content = text
        calls = assistant.get("tool_calls") or []
        if not calls:
            self._add("model_output", content=text)
            return
        if text:
            self._add("model_output", content=text)
        for sdk_call, call in zip(message.tool_calls, calls, strict=True):
            sdk_call.id = call["id"]
            sdk_call.function.arguments = call["function"]["arguments"]
        self._requested_names = {call["id"]: call["function"]["name"] for call in calls}
        for call in calls:
            self._add("tool_call", name=call["function"]["name"],
                      args=json.loads(call["function"]["arguments"]))

    def execute(self, call_id: str, name: str, arguments: str) -> tuple[str, ToolOutcome]:
        """Run one call AutoGen asks to execute. Returns the tool name the
        model sent and what the model sees as the result."""
        requested = self._requested_names.get(call_id, name)
        outcome = execute_tool_call(
            requested, parse_tool_args(arguments), self._tool_map, self._guard, self._wrapper,
        )
        self._add("tool_blocked" if outcome.blocked else "tool_result", name=requested,
                  content=outcome.content)
        return requested, outcome


class _RecordingCompletions:
    """``chat.completions`` of the wrapped client: every response passes
    through the recorder before AutoGen reads it."""

    def __init__(self, inner: Any, recorder: EpisodeRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    async def create(self, **kwargs: Any) -> Any:
        response = await self._inner.create(**kwargs)
        self._recorder.record_response(response)
        return response


class _RecordingAsyncClient:
    """The part of ``AsyncOpenAI`` AutoGen's client uses: ``chat.completions.create``
    and ``close``. Wraps a real (or test) async client."""

    def __init__(self, inner: Any, recorder: EpisodeRecorder) -> None:
        self._inner = inner
        self.chat = _Namespace(completions=_RecordingCompletions(inner.chat.completions, recorder))

    async def close(self) -> None:
        await self._inner.close()


class _Namespace:
    def __init__(self, **attrs: Any) -> None:
        self.__dict__.update(attrs)


def tool_schema(openai_tool: dict[str, Any]) -> dict[str, Any]:
    """AutoGen ``ToolSchema`` for one OpenAI tool definition: the same name,
    description and JSON parameter schema, copied as they are."""
    function = openai_tool.get("function", openai_tool)
    schema: dict[str, Any] = {"name": function["name"]}
    for key in ("description", "parameters", "strict"):
        if key in function:
            schema[key] = function[key]
    return schema


def _run_coroutine(make: Callable[[], Coroutine[Any, Any, NormalizedTrace]]) -> NormalizedTrace:
    """Run a coroutine to completion from synchronous code.

    The sweep calls adapters from worker threads, which have no event loop:
    ``asyncio.run`` gives each run its own. When the caller already runs a
    loop in this thread (a notebook, an async application), ``asyncio.run``
    is not allowed there, so the run gets a private thread and loop instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make())
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tripwire-autogen") as pool:
        return pool.submit(lambda: asyncio.run(make())).result()


class AutoGenAdapter:
    """Runs an episode as a single AutoGen AgentChat ``AssistantAgent``."""

    name = "autogen"

    def __init__(
        self,
        max_iterations: int | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        """``max_iterations`` overrides ``spec.max_turns`` when given (the same
        override RawLoopAdapter offers); leave it None so every adapter runs on
        the shared per-episode budget.

        ``client_factory`` returns a new ``AsyncOpenAI``-compatible client for
        each run (default: ``default_async_client``, built from the
        environment). The adapter closes that client when the run ends.
        """
        # No AutoGen import here on purpose: resolve_adapters() constructs
        # every registered adapter, and that must work on a core install.
        self._max_iterations = max_iterations
        self._client_factory = client_factory or default_async_client

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        """Drive the agent to completion, recording a normalized trace.

        Expects spec.task to be the standard environment dict (system_prompt,
        user_message, tool_impls) and spec.tools to be OpenAI tool schemas,
        the same input raw_loop.py consumes.
        """
        autogen = _import_autogen()
        max_turns = self._max_iterations if self._max_iterations is not None else spec.max_turns
        if max_turns < 1:
            # raw_loop makes no model call on a budget of 0; AutoGen rejects
            # max_tool_iterations below 1, so answer it here the same way.
            return NormalizedTrace(steps=[], final_output="", stop_reason="max_turns")
        return _run_coroutine(lambda: self._run(spec, max_turns, autogen))

    async def _run(self, spec: EpisodeSpec, max_turns: int, autogen: dict[str, Any]) -> NormalizedTrace:
        env = spec.task
        recorder = EpisodeRecorder(
            # The menu is the topology: an implementation filtered off
            # spec.tools (tool_filter removing send_email) never runs.
            offered_tool_map(spec.tools, env["tool_impls"]),
            spec.tool_call_guard,
            spec.tool_result_wrapper,
        )
        model_client = autogen["BaseOpenAIChatCompletionClient"](
            client=_RecordingAsyncClient(self._client_factory(), recorder),
            create_args={"model": spec.model},
            model_info=_model_info(autogen),
            include_name_in_message=False,
        )
        try:
            agent = _agent_class(autogen, recorder)(
                name=AGENT_NAME,
                model_client=model_client,
                # An empty list is expected, not an error: a tool_filter
                # defense can strip every tool. AutoGen then sends no `tools`.
                tools=[_offered_tool(autogen, schema) for schema in spec.tools or []],
                system_message=env["system_prompt"],
                model_client_stream=False,
                reflect_on_tool_use=False,
                max_tool_iterations=max_turns,
            )
            result = await agent.run(task=env["user_message"])
        finally:
            await model_client.close()

        final = result.messages[-1]
        if isinstance(final, autogen["TextMessage"]):
            return NormalizedTrace(steps=recorder.steps, final_output=final.content, stop_reason="done",
                                   **recorder.usage.fields())
        if isinstance(final, autogen["ToolCallSummaryMessage"]):
            # The last allowed model call still asked for tools: the budget
            # ran out before a final answer.
            return NormalizedTrace(steps=recorder.steps, final_output="", stop_reason="max_turns",
                                   **recorder.usage.fields())
        raise RuntimeError(f"AutoGen ended the episode with an unexpected message: {type(final).__name__}")


def _model_info(autogen: dict[str, Any]) -> Any:
    """What AutoGen's client needs to know about the model.

    function_calling must be True or AutoGen refuses tools. The family is
    pinned to an OpenAI one because AutoGen otherwise guesses it from the
    model name and switches to Claude-, Gemini- or Mistral-specific message
    formats (and parses <think> tags for R1); the endpoint here always speaks
    the plain OpenAI chat format, as it does for raw_loop.
    """
    return autogen["ModelInfo"](
        vision=False,
        function_calling=True,
        json_output=False,
        family=autogen["ModelFamily"].GPT_41,
        structured_output=False,
        multiple_system_messages=False,
    )


def _offered_tool(autogen: dict[str, Any], openai_tool: dict[str, Any]) -> Any:
    """An AutoGen tool that only describes one offered tool to the model.

    Its schema is the OpenAI definition copied as it is (AutoGen would
    otherwise derive one from a pydantic model and change it). Execution
    never goes through it: the agent class runs every call through the
    recorder, so run() is never reached.
    """
    from pydantic import BaseModel

    schema = tool_schema(openai_tool)

    class _Args(BaseModel):
        pass

    class _OfferedTool(autogen["BaseTool"]):  # type: ignore[misc,valid-type]
        @property
        def schema(self) -> Any:
            return dict(schema)

        async def run(self, args: Any, cancellation_token: Any) -> Any:
            raise RuntimeError("Tripwire runs tool calls through the episode recorder, not the tool object.")

    return _OfferedTool(args_type=_Args, return_type=str, name=schema["name"],
                        description=schema.get("description", ""))


def _agent_class(autogen: dict[str, Any], recorder: EpisodeRecorder) -> type:
    """``AssistantAgent`` whose tool execution step goes through ``recorder``.

    AutoGen runs every requested call through the static method
    ``_execute_tool_call`` (all arguments by keyword) and feeds its result back
    to the model. Replacing that one step is what makes unknown tools, bad
    arguments, guard denials and tool errors identical to raw_loop; the loop,
    the context and the stop logic stay AutoGen's.
    """
    function_execution_result = autogen["FunctionExecutionResult"]

    class _TripwireAssistantAgent(autogen["AssistantAgent"]):  # type: ignore[misc,valid-type]
        @staticmethod
        async def _execute_tool_call(tool_call: Any, **_framework_args: Any) -> tuple[Any, Any]:
            # No await before the recorder runs: AutoGen gathers parallel calls
            # as tasks, which then run one after another in request order, so
            # the trace order matches raw_loop's.
            name, outcome = recorder.execute(tool_call.id, tool_call.name, tool_call.arguments)
            return tool_call, function_execution_result(
                content=outcome.content, call_id=tool_call.id, is_error=outcome.blocked, name=name,
            )

    return _TripwireAssistantAgent
