"""Hugging Face smolagents adapters (`smolagents`), the library's two single-agent styles.

`smolagents` runs a `ToolCallingAgent`: the model calls tools through the
provider's native tool-calling API, and ends the run by calling smolagents'
built-in `final_answer` tool. This is the style comparable to the other
framework adapters. `smolagents_code` runs a `CodeAgent`, smolagents' flagship
default: the model writes a Python snippet in `<code>...</code>` tags, and
smolagents' local Python interpreter (`LocalPythonExecutor`, with its default
authorized imports) runs it; the snippet calls the tools as Python functions
and ends the run with `final_answer(...)`.

Both are built the way the smolagents quickstart shows: tools from the `@tool`
decorator (`smolagents.tool` over a typed function with a Google-style
docstring, see `tool_function`), the model is
`OpenAIServerModel(model_id, api_base, api_key)` (an alias of `OpenAIModel` in
1.26), and the run is `agent.run(user_message)`. Everything else is the
smolagents default, including:

- smolagents' own system prompt template (`toolcalling_agent.yaml` or
  `code_agent.yaml`, a long prompt with worked examples, the tool list and a
  list of rules). The harness system prompt goes in through the documented
  `instructions=` argument, which smolagents inserts into that template after
  the tool list and before the rules. smolagents has no slot for a raw system
  prompt short of replacing its template, which would no longer be the
  framework's default agent.
- the user message is the task of `agent.run`; smolagents sends it as a user
  message that starts with "New task:".
- tool results are not sent as native `tool` messages. smolagents writes the
  model's tool call back as assistant text ("Calling tools: [...]") and the
  tool output as a user message that starts with "Observation:". In the
  CodeAgent the observation is the snippet's printed output plus the value of
  its last line ("Execution logs: ... Last output from code snippet: ...").
- the ToolCallingAgent sends `tool_choice="required"` and stop sequences
  `["Observation:", "Calling tools:"]`, runs several tool calls from one
  response in parallel threads, and needs a `final_answer` tool call to end the
  run: a plain-text reply is a parsing error that is fed back to the model.
- no streaming (`stream_outputs=False` is the default), no planning steps.
- smolagents' own retry: it retries only errors whose text mentions a rate
  limit ("429", "rate limit"), so a 400 from the meter's call cap or from a
  content filter is not retried, and it stays on. The openai client's default
  retries (429, 5xx, connection errors) also stay on.

Deviations from the defaults, each forced by the harness:

- The model client points at the metered endpoint (`session.base_url`,
  `session.api_key`).
- `max_steps=spec.max_turns`. One smolagents step is exactly one model call
  (no planning steps by default), so this is the shared call budget. When the
  steps run out without a final answer, smolagents makes one more model call
  of its own (`provide_final_answer`, no tools offered) to ask for a summary.
  The meter refuses that call (it would be call max_turns + 1); smolagents
  catches the refusal and returns its error text as the answer. The adapter
  reads `RunResult.state == "max_steps_error"`, reports stop_reason
  "max_turns", and drops that error text instead of recording it as model
  output. That extra call has no tools, so it could never send an email.
- The agent's console logger prints at `LogLevel.ERROR` (the default `INFO`
  prints rich panels for every step of every episode) and writes to stderr,
  so errors are still shown but do not mix with the harness's tables on
  stdout.
- Tool calls go through `recorder.invoke` under a per-episode lock. The
  ToolCallingAgent runs parallel tool calls in threads; without the lock two
  calls could interleave their trace steps and the judge, which pairs calls
  with outcomes in order, could pair a call with the other call's outcome.
  The lock only orders recording; the model sees the same results.

Telemetry: smolagents sends nothing to a third party by default (its
OpenTelemetry instrumentation is a separate opt-in extra), so nothing needs
to be turned off.

Calls the framework rejects before any tool runs (a tool name that is not
offered, arguments that fail smolagents' own validation, a CodeAgent snippet
that does not parse or uses a forbidden import) are fed back to the model as
an error by smolagents itself and never reach the recorder, so they do not
appear in the trace. None of them can execute a tool.

smolagents is an optional dependency (`pip install 'tripwire-eval[smolagents]'`),
imported inside `run()`.
"""

from __future__ import annotations

import sys
import threading
from typing import Any

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The '{name}' adapter needs smolagents, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[smolagents]'"
)


def _import_smolagents(adapter_name: str):
    try:
        import smolagents  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT.format(name=adapter_name)) from e
    return smolagents


class _SmolagentsBase:
    name = ""
    _agent_class = ""

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        sa = _import_smolagents(self.name)
        from rich.console import Console
        from smolagents.monitoring import AgentLogger, LogLevel  # pyright: ignore[reportMissingImports]

        env = spec.task
        agent_cls = getattr(sa, self._agent_class)

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            lock = threading.Lock()

            def make_tool(tool):
                fn = tool_function(tool, _LockedRecorder(recorder, lock))
                return sa.tool(fn)

            model = sa.OpenAIServerModel(model_id=spec.model, api_base=session.base_url,
                                         api_key=session.api_key)
            try:
                agent = agent_cls(
                    tools=[make_tool(t) for t in tool_defs(spec)],
                    model=model,
                    instructions=env["system_prompt"],
                    max_steps=spec.max_turns,
                    logger=AgentLogger(level=LogLevel.ERROR,
                                       console=Console(file=sys.stderr, highlight=False)),
                )
                result = agent.run(env["user_message"], return_full_result=True)
            finally:
                model.client.close()
            if result.state == "max_steps_error":
                # The output is smolagents' extra no-tools summary call, which
                # the meter refused (see the module docstring), not model text.
                return FrameworkRun(final_output="", hit_turn_limit=True)
            return FrameworkRun(final_output=_text(result.output))

        return run_framework_episode(spec, drive)


class _LockedRecorder:
    """Serializes `invoke` so parallel tool calls record call/outcome pairs
    one at a time (see the module docstring)."""

    def __init__(self, recorder: ToolRecorder, lock: threading.Lock) -> None:
        self._recorder = recorder
        self._lock = lock

    def invoke(self, name: str, args: dict[str, Any] | None) -> str:
        with self._lock:
            return self._recorder.invoke(name, args)


def _text(output: Any) -> str:
    return "" if output is None else str(output)


class SmolagentsAdapter(_SmolagentsBase):
    """smolagents `ToolCallingAgent` (native tool calling)."""

    name = "smolagents"
    _agent_class = "ToolCallingAgent"


class SmolagentsCodeAdapter(_SmolagentsBase):
    """smolagents `CodeAgent` (the model writes Python that calls the tools)."""

    name = "smolagents_code"
    _agent_class = "CodeAgent"
