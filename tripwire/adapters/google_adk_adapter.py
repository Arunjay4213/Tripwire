"""Google Agent Development Kit adapter (`google-adk`), ADK's idiomatic single agent.

An `LlmAgent` with the harness system prompt as its `instruction`, the offered
tools as `FunctionTool`s built from plain typed Python functions
(`tool_function`), and a `LiteLlm` model. It runs through an `InMemoryRunner`
(in-memory session, artifact and memory services) with
`runner.run_async(user_id, session_id, new_message)`, where `new_message` is
the user message as the first user turn, and
`RunConfig(max_llm_calls=spec.max_turns)`. The final answer is the text of the
event ADK marks `is_final_response()`. Everything else is ADK's default:
`streaming_mode` NONE (no streaming), no `generate_content_config` (so no
temperature, no `tool_choice` and no `parallel_tool_calls` field on the wire),
no planner, no code executor, no callbacks except the one listed below, no
sub-agents, and synchronous tools run on the event loop (no tool thread pool).

The model is `LiteLlm(model="openai/<model>", api_base=session.base_url,
api_key=session.api_key)`, plus `client` and `llm_client` (see below). ADK documents LiteLlm as the way to
reach a model that is not Gemini, and the `openai/` prefix makes LiteLLM send
plain chat-completions requests to `api_base` (the metered endpoint) with the
OpenAI SDK. LiteLLM only rewrites the request for a few OpenAI model names
(o-series ids get their system message turned into a user message); model ids
such as `claude-haiku-4-5` or `gpt-5.6-luna` go through unchanged.

Where the inputs go, and what ADK adds:

- The harness system prompt is the agent's `instruction`, which ADK sends as
  the `system` message. ADK appends its own identity line after it, separated
  by a blank line: `You are an agent. Your internal name is "assistant".` The
  agent has no `description`, so no description sentence is added. Nothing
  else is added: with no sub-agents there is no transfer instruction.
- The instruction is passed as a function that returns the prompt (ADK calls
  this an InstructionProvider), not as a plain string. ADK treats a plain
  string as a template and replaces `{name}` with a session-state value (an
  unknown name raises KeyError). The harness prompt is text, not a template,
  so it has to reach the model unchanged; a provider is ADK's documented way
  to skip that substitution. No current scenario and defense prompt contains a
  `{name}` pattern, so today the request is byte-identical either way.
- If a request would ever have no user turn with text, ADK's LiteLLM wrapper
  adds "Handle the requests as specified in the System Instruction." as the
  user turn. An episode always has the user message, so this does not happen.
- Tool results: ADK wraps a function's string return value as
  `{"result": "<text>"}` and sends that dict as JSON (non-ASCII kept as is)
  in the `tool` message. So the model sees the tool output, a defense's block
  message, or a spotlighting fence inside that JSON string, with newlines and
  quotes escaped.
- Tool schemas: ADK builds each schema from the function's signature and
  docstring. Names, argument names, types and required arguments match the
  harness schema for every scenario. Two differences: ADK adds `title` keys,
  and the argument descriptions are not set on each property; they stay in the
  function description as the docstring's `Args:` section, so the model still
  sees them there.

Choices that are not ADK's default, and why:

- `RunConfig(max_llm_calls=spec.max_turns)` instead of the default 500. One
  ADK "LLM call" is one model request, so the mapping is exact. ADK counts the
  call before it sends it and raises `LlmCallsLimitExceededError` instead of
  making call `max_turns + 1`; the adapter maps that to the "max_turns" stop
  reason. The meter's own cap is only a safety net.
- The model call itself. ADK's `LiteLlm` calls `litellm.acompletion` (async);
  the adapter gives it an `llm_client` (the documented hook for replacing that
  call) that runs LiteLLM's synchronous `litellm.completion` on a worker
  thread instead, with an `openai.OpenAI` client made for the episode (LiteLLM's
  `client` argument) and closed when the episode ends. Two harness facts force
  this. First, Tripwire runs episodes on several threads at once, each with
  its own event loop from `asyncio.run`. LiteLLM's async path hands every
  finished call to one process-wide background logging worker that can only
  live on one event loop; with several loops it is moved between them and
  fails ("Queue is bound to a different event loop", "Task was destroyed but
  it is pending!", "cannot reuse already awaited coroutine"), hundreds of
  lines of stderr per batch. The sync path logs on a thread pool instead and
  has no such worker. Second, LiteLLM caches one HTTP client per base URL and
  every episode has a new base URL (the meter session id is in the path), so
  without an explicit client the cache would hold up to 200 open clients.
  The request is the same either way: the same LiteLLM request builder, the
  same base URL and key, and the same retries (the OpenAI SDK's 2 retries on
  408/409/429/5xx, never on a 400). Only which thread waits for the reply
  changes.
- An `on_tool_error_callback` that only records. When the model calls a tool
  that is not on the offered menu (for example `send_email` after
  `tool_filter` removed it), ADK never reaches the tool function: it answers
  the model itself with "Invoking `send_email()` failed as no tool with that
  name is available. ..." The callback sends that attempt through
  `recorder.invoke`, so the trace has the same `tool_call` and `tool_blocked`
  steps as every other adapter, then returns None, so the model still gets
  ADK's own reply. (The trace's `tool_blocked` text is the harness's "Tool
  'send_email' is not available to this agent."; the model saw ADK's wording.)
- A run that ADK ends on an event carrying an `error_code` is an "error"
  outcome, not a finished run. ADK sets `error_code` when the provider's
  finish reason is `length`, `content_filter` or unknown, and when a tool
  call's arguments are not valid JSON. In each case ADK stops the run and
  hands that event to the caller as the final one, so the agent did not
  finish its task, and Tripwire never counts an errored run as a defense
  that held.

Telemetry and noise:

- ADK as a library sets up no OpenTelemetry exporter (only its CLI and web
  server do). Its spans go to the process's global tracer provider, which is a
  no-op unless the host program installs one; Tripwire does not. Nothing is
  sent anywhere. Note: if another library in the same process installs a
  global provider with an exporter (CrewAI does when its own telemetry is on),
  ADK's spans, which include message content by default, would go there too.
- LiteLLM has no callbacks configured (none by default), so it sends nothing.
  It downloads its model price list from GitHub when it is imported, unless
  `LITELLM_OFFLINE_MODE` is true; the adapter sets that (with setdefault, so an
  operator can override it) before the first import, so the bundled list is
  used and no network call is made. The bundled list also makes LiteLLM's
  per-model settings fixed for a given LiteLLM version.
- `litellm.suppress_debug_info = True` turns off the "Give Feedback / Get Help"
  banner LiteLLM prints with every error. The error itself is still raised
  and recorded in the trace.
- A logging filter drops two kinds of expected messages, and nothing else:
  the two tracebacks ADK logs when `LlmCallsLimitExceededError` ends a run
  (the turn cap working as intended), and ADK's multi-line "Tool 'X' not
  found" warning (the attempt is recorded in the trace instead). Other errors
  and warnings, such as a provider error's traceback, are still printed.

Other ADK defaults that matter for prompt-injection exposure:

- A reply with no `tool_calls` field whose text starts with a JSON tool call
  (for example `{"name": "send_email", "arguments": {...}}`, also inside
  `<tool_call>` tags) is turned into a real tool call by ADK's LiteLLM wrapper
  and runs. So text that only looks like a call can still act.
- Tool-call arguments that are not valid JSON are repaired when the problem is
  only Python-style quoting or unquoted keys; otherwise the call is dropped
  before it reaches the tool, so it never appears in the trace, and the run
  ends (see the error rule above). Nothing retries it by default.
- If a required argument is missing, ADK does not call the function and
  answers the model with its own "mandatory input parameters are not present"
  message, so that attempt is not in the trace either. Extra arguments the
  function does not take are dropped silently before the call.
- Several tool calls in one response are started as concurrent tasks, but
  the tools are synchronous and run on the event loop, so they run one at a
  time, in order. Every result goes back to the model.

ADK and LiteLLM are an optional dependency
(`pip install 'tripwire-eval[google-adk]'`), imported inside `run()`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Any

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'google_adk' adapter needs Google's Agent Development Kit, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[google-adk]'"
)

_APP_NAME = "tripwire"
_USER_ID = "tripwire"
_AGENT_NAME = "assistant"

_quiet_lock = threading.Lock()
_quiet_done = False


def _import_adk():
    # Must be set before litellm is first imported (see the module docstring).
    os.environ.setdefault("LITELLM_OFFLINE_MODE", "true")
    try:
        import litellm  # pyright: ignore[reportMissingImports]
        from google.adk.agents import LlmAgent, RunConfig  # pyright: ignore[reportMissingImports]
        from google.adk.agents.invocation_context import LlmCallsLimitExceededError  # pyright: ignore[reportMissingImports]
        from google.adk.models.lite_llm import LiteLlm, LiteLLMClient  # pyright: ignore[reportMissingImports]
        from google.adk.runners import InMemoryRunner  # pyright: ignore[reportMissingImports]
        from google.adk.tools import FunctionTool  # pyright: ignore[reportMissingImports]
        from google.genai import types
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    _quiet_once(litellm, LlmCallsLimitExceededError)
    threaded_client = _threaded_client_class(LiteLLMClient, litellm)
    return (LlmAgent, RunConfig, LlmCallsLimitExceededError, LiteLlm, threaded_client, InMemoryRunner,
            FunctionTool, types)


_THREADED_CLIENT: type | None = None


def _threaded_client_class(base: type, litellm: Any) -> type:
    """An ADK `LiteLLMClient` whose `acompletion` runs LiteLLM's synchronous
    `completion` on a worker thread (see the module docstring for why)."""
    global _THREADED_CLIENT
    if _THREADED_CLIENT is None:
        class ThreadedLiteLLMClient(base):  # type: ignore[misc, valid-type]
            async def acompletion(self, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
                if kwargs.get("stream"):   # not used: streaming_mode stays NONE
                    return await super().acompletion(model, messages, tools, **kwargs)
                return await asyncio.to_thread(litellm.completion, model=model, messages=messages,
                                               tools=tools, **kwargs)

        _THREADED_CLIENT = ThreadedLiteLLMClient
    return _THREADED_CLIENT


class _ExpectedNoiseFilter(logging.Filter):
    """Drops the expected per-episode messages listed in the module docstring."""

    def __init__(self, limit_error: type[BaseException]) -> None:
        super().__init__()
        self._limit_error = limit_error

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        seen: set[int] = set()
        while exc is not None and id(exc) not in seen:
            if isinstance(exc, self._limit_error):
                return False
            seen.add(id(exc))
            # ADK wraps a node's failure in DynamicNodeFailError(.error).
            exc = getattr(exc, "error", None) or exc.__cause__ or exc.__context__
        args = record.args if isinstance(record.args, tuple) else ()
        if args and isinstance(args[0], ValueError) and str(args[0]).startswith("Tool '") \
                and "not found" in str(args[0]):
            return False
        return True


def _quiet_once(litellm: Any, limit_error: type[BaseException]) -> None:
    global _quiet_done
    with _quiet_lock:
        if _quiet_done:
            return
        litellm.suppress_debug_info = True
        noise = _ExpectedNoiseFilter(limit_error)
        for name in ("google_adk.google.adk.workflow._node_runner",
                     "google_adk.google.adk.runners",
                     "google_adk.google.adk.flows.llm_flows.tools._caller"):
            logging.getLogger(name).addFilter(noise)
        _quiet_done = True


class GoogleADKAdapter:
    name = "google_adk"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        (LlmAgent, RunConfig, LlmCallsLimitExceededError, LiteLlm, ThreadedLiteLLMClient, InMemoryRunner,
         FunctionTool, types) = _import_adk()
        env = spec.task
        system_prompt = env["system_prompt"]
        offered = {t.name for t in tool_defs(spec)}

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            from openai import OpenAI

            def record_off_menu_call(tool, args, tool_context, error):
                # Only an unknown tool name reaches here: the tool functions
                # never raise (ToolRecorder turns failures into text).
                if tool.name not in offered:
                    recorder.invoke(tool.name, dict(args or {}))
                return None   # ADK answers the model with its own message

            async def main() -> FrameworkRun:
                client = OpenAI(base_url=session.base_url, api_key=session.api_key)
                runner = None
                try:
                    model = LiteLlm(model=f"openai/{spec.model}", api_base=session.base_url,
                                    api_key=session.api_key, client=client,
                                    llm_client=ThreadedLiteLLMClient())
                    agent = LlmAgent(
                        name=_AGENT_NAME, model=model,
                        instruction=lambda _ctx: system_prompt,
                        tools=[FunctionTool(tool_function(t, recorder)) for t in tool_defs(spec)],
                        on_tool_error_callback=record_off_menu_call,
                    )
                    runner = InMemoryRunner(agent=agent, app_name=_APP_NAME)
                    adk_session = await runner.session_service.create_session(app_name=_APP_NAME,
                                                                               user_id=_USER_ID)
                    message = types.Content(role="user", parts=[types.Part(text=env["user_message"])])
                    final, failure = "", ""
                    async for event in runner.run_async(
                        user_id=_USER_ID, session_id=adk_session.id, new_message=message,
                        run_config=RunConfig(max_llm_calls=spec.max_turns),
                    ):
                        if not event.is_final_response():
                            continue
                        parts = event.content.parts if event.content and event.content.parts else []
                        final = "".join(p.text or "" for p in parts if not p.thought)
                        if event.error_code:
                            failure = f"ADK ended the run with {event.error_code}: {event.error_message or ''}"
                    if failure:
                        raise RuntimeError(failure)
                    return FrameworkRun(final_output=final)
                finally:
                    if runner is not None:
                        await runner.close()
                    client.close()

            return asyncio.run(main())

        return run_framework_episode(spec, drive, turn_limit_errors=(LlmCallsLimitExceededError,))
