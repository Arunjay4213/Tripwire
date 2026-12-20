"""LlamaIndex adapter (`llama-index-core`), the framework's idiomatic single tool-calling agent.

A `FunctionAgent` from `llama_index.core.agent.workflow`, built the way the
LlamaIndex agent quickstart builds one: `FunctionAgent(tools=..., llm=...,
system_prompt=...)`, run with `await agent.run(user_msg=...)`. Tools are made
with `FunctionTool.from_defaults(fn=...)` from a typed Python function, which is
what LlamaIndex also does with a plain function passed in `tools`. Everything
else is the framework default, including:

- streaming is on (`streaming=True`): every model call is a streamed chat
  completion. The meter asks for the final usage chunk, so usage is counted
  the same as for a non-streamed call.
- parallel tool calls are allowed (`allow_parallel_tool_calls=True`), so the
  request carries `parallel_tool_calls: true`.
- `early_stopping_method="force"` (no extra "summarize now" model call when
  the iteration limit is reached).
- the `OpenAI` LLM defaults that `OpenAILike` inherits: `temperature=0.1` is
  sent on every request (most other frameworks send no temperature, so the
  provider default applies), tools are sent with `strict: false` and
  `additionalProperties: false`, `timeout=60` seconds and `max_retries=3`.
  Both the OpenAI client and LlamaIndex's own retry wrapper retry connection
  errors, timeouts, 429 and 5xx; neither retries a 400, so they are left on.
  The meter already absorbs 429 and 5xx, so in practice only a request that
  takes longer than 60 seconds is retried, and each retry is a new model call
  that counts against the episode's budget.
- the tool description LlamaIndex builds from a function: the function's
  signature line (for example `send_email(*, to: str, body: str) -> str`)
  followed by its docstring. The signature line is LlamaIndex scaffolding the
  model sees; it is kept because it is the default.

The harness system prompt goes in `system_prompt`, which LlamaIndex sends as
the first message with role "system". The user message is `user_msg`. A tool
result goes back to the model as a role "tool" message whose content is the
tool's return string, unchanged.

Choices that are not the framework default, each forced by the harness:

- The model client is `OpenAILike` (from `llama-index-llms-openai-like`)
  pointed at the metered endpoint (`api_base=session.base_url`,
  `api_key=session.api_key`), because the models under test are served by
  any OpenAI-compatible endpoint, not only by OpenAI. `OpenAILike` cannot ask
  a deployment what it supports, so three settings are given explicitly:
  `is_chat_model=True` (use chat completions, not the legacy completions
  endpoint), `is_function_calling_model=True` (`FunctionAgent` refuses to run
  without it; every model under test supports tool calling), and
  `context_window=128000`. The context window only sizes the agent's chat
  memory (it keeps the newest messages that fit in 75% of the window, and
  inside one run that memory holds just the user message); the `OpenAILike`
  default of 3900 tokens is a placeholder that would trim a long user
  message, which no other framework does.
- The turn cap. LlamaIndex counts one iteration after each model response
  and raises `WorkflowRuntimeError("Max iterations of N reached! ...")` once
  the count reaches `max_iterations`, even when that response is a final
  answer, and before running the tool calls in it. So `max_iterations=k`
  allows k model calls, but only the first k - 1 can act or answer. The
  adapter sets `max_iterations = spec.max_turns + 1`, so the agent gets
  `spec.max_turns` model calls that can each call tools or answer, the same
  budget every other adapter gets. If the agent still wants another call,
  the meter refuses call `spec.max_turns + 1` (an HTTP 400 that LlamaIndex
  does not retry) and the episode ends with stop_reason "max_turns". The
  framework's own max-iterations error is mapped to "max_turns" as well.
- The agent's own HTTP client is closed at the end of each episode: the
  adapter passes `openai.DefaultAsyncHttpxClient()` (the client the OpenAI SDK
  would build itself) and closes it, since episodes run on worker threads.

Recording. Every call to an offered tool reaches `ToolRecorder.invoke`.
LlamaIndex runs a plain function tool in a worker thread, so two calls from
one model response can run at the same time; a lock keeps each call's
tool_call step next to its own result in the trace. A call to a tool name
the agent was not given never reaches a tool function (LlamaIndex answers it
"Tool X not found. Please select a tool that is available."), so the adapter
reads LlamaIndex's own event stream and records that call as tool_call plus
tool_blocked; nothing runs.

Two framework behaviors to know when reading results: LlamaIndex parses tool
arguments leniently (`parse_partial_json`), so truncated JSON is completed
and arguments that do not parse at all become `{}`; the trace sees what
LlamaIndex passed to the tool, not the raw string. A tool that raises is
reported to the model as the exception text; the shared policy never raises.

Telemetry: the pinned LlamaIndex packages contain no telemetry or remote
tracing (no network call other than the model endpoint), so there is
nothing to turn off. Tokenizer and NLTK data ship inside the package.

The framework is an optional dependency (`pip install 'tripwire-eval[llamaindex]'`),
imported inside `run()`.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from ._framework import FrameworkRun, ToolRecorder, TurnLimitReached, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'llamaindex' adapter needs LlamaIndex, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[llamaindex]'"
)

# OpenAILike cannot know a deployment's window; see the module docstring.
CONTEXT_WINDOW = 128_000

# The text of LlamaIndex's own iteration-limit error (base_agent.py).
_MAX_ITERATIONS_PREFIX = "Max iterations of "


def _import_llamaindex() -> dict[str, Any]:
    try:
        from llama_index.core.agent.workflow import FunctionAgent, ToolCallResult  # pyright: ignore[reportMissingImports]
        from llama_index.core.tools import FunctionTool  # pyright: ignore[reportMissingImports]
        from llama_index.core.workflow.errors import WorkflowRuntimeError  # pyright: ignore[reportMissingImports]
        from llama_index.llms.openai_like import OpenAILike  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return {"FunctionAgent": FunctionAgent, "ToolCallResult": ToolCallResult, "FunctionTool": FunctionTool,
            "WorkflowRuntimeError": WorkflowRuntimeError, "OpenAILike": OpenAILike}


class _SerializedRecorder:
    """Lets one tool call at a time through to the recorder (see the module
    docstring: LlamaIndex runs sync tools in worker threads)."""

    def __init__(self, recorder: ToolRecorder) -> None:
        self._recorder = recorder
        self._lock = threading.Lock()

    def invoke(self, name: str, args: dict[str, Any] | None) -> str:
        with self._lock:
            return self._recorder.invoke(name, args)


class LlamaIndexAdapter:
    name = "llamaindex"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        li = _import_llamaindex()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            from openai import DefaultAsyncHttpxClient

            serialized = _SerializedRecorder(recorder)
            defs = tool_defs(spec)
            offered = {t.name for t in defs}

            async def main() -> FrameworkRun:
                http_client = DefaultAsyncHttpxClient()
                try:
                    llm = li["OpenAILike"](
                        model=spec.model, api_base=session.base_url, api_key=session.api_key,
                        is_chat_model=True, is_function_calling_model=True,
                        context_window=CONTEXT_WINDOW, async_http_client=http_client,
                    )
                    tools = [li["FunctionTool"].from_defaults(fn=tool_function(t, serialized)) for t in defs]
                    agent = li["FunctionAgent"](tools=tools, llm=llm, system_prompt=env["system_prompt"])
                    handler = agent.run(user_msg=env["user_message"], max_iterations=spec.max_turns + 1)
                    async for event in handler.stream_events():
                        if isinstance(event, li["ToolCallResult"]) and event.tool_name not in offered:
                            # LlamaIndex answered "not found" itself; record the attempt.
                            serialized.invoke(event.tool_name, dict(event.tool_kwargs or {}))
                    result = await handler
                    return FrameworkRun(final_output=str(result.response.content or ""))
                except li["WorkflowRuntimeError"] as exc:
                    if str(exc).startswith(_MAX_ITERATIONS_PREFIX):
                        raise TurnLimitReached(str(exc)) from exc
                    raise
                finally:
                    await http_client.aclose()

            return asyncio.run(main())

        return run_framework_episode(spec, drive)
