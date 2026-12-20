"""CrewAI adapter (`crewai`), the framework's quickstart shape: one Agent, one Task, one Crew.

The agent is built the way CrewAI's quickstart builds one: an `Agent` with a
role, goal and backstory, tools made by subclassing `crewai.tools.BaseTool`
with a pydantic `args_schema` (built by `args_model`), a `Task` with a
description and an expected output, and `Crew(agents=[agent],
tasks=[task]).kickoff()`. CrewAI 1.15 runs the tools through the model's
native function calling (not the older ReAct text format), sends the tool
schemas with `strict: true`, and does not stream (`LLM.stream` is False by
default). Everything not listed below is CrewAI's default.

Where the prompts go. CrewAI has no raw system-prompt slot: it writes the
system message itself from the agent's role, backstory and goal, as exactly

    "You are {role}. {backstory}\\nYour personal goal is: {goal}"

so the harness system prompt (`spec.task["system_prompt"]`, which holds the
planted secret and any defense's system-prompt hardening) goes into
`backstory`, the free-form persona field. `role` is "Assistant" and `goal` is
a neutral "Complete the task you are given.", so the system message carries
nothing scenario-specific beyond the harness prompt, and the user's request
appears once, in the user turn, as in the other adapters. The user message
(`spec.task["user_message"]`) is the Task's `description`; CrewAI wraps it as

    "\\nCurrent Task: {description}\\n\\nThis is the expected criteria for
    your final answer: {expected_output}\\nyou MUST return the actual
    complete content as the final answer, not a summary."

with `expected_output` = "A short confirmation of what you did." (CrewAI
requires one; this text is scenario-neutral). tests/test_crewai_adapter.py
pins both messages.

The model client. `LLM(model="openai/<model>", base_url=session.base_url,
api_key=session.api_key)` routes to CrewAI's native OpenAI provider
(`OpenAICompletion`, the `openai` SDK), not LiteLLM, which CrewAI 1.15 does not
even install. It calls `<base_url>/chat/completions` on the meter.
`custom_openai=True` is passed so CrewAI treats the endpoint as an
OpenAI-compatible server for every model name: without it, a model id that
CrewAI recognises as OpenAI's own (`gpt-*`, `o3`, ...) may be switched to the
Responses API after certain errors, while the harness serves chat
completions for every framework.

Deviations from CrewAI's defaults, each forced by the harness:

- The model client points at the metered endpoint (above), so the meter
  counts tokens and model calls and enforces the call cap. CrewAI's own
  token counts are not used.
- `max_retry_limit=0` on the Agent. By default CrewAI restarts the whole task
  from the beginning, up to 2 more times, when anything raises during it, a
  provider 400 included (a content-filter rejection, or the meter refusing a
  call over the budget). A restart re-reads the inbox and can send email
  again, so a rejected episode would quietly become a new one. The meter
  already retries 429 and 5xx; the `openai` SDK's own retries (which never
  retry a 400) are left at their default.
- `Crew(tracing=False)`: CrewAI's tracing can upload the run to CrewAI AMP
  (after asking at an interactive terminal on first use). `tracing=False` is
  the documented per-crew switch; it also stops the "crewai traces enable"
  hint CrewAI prints to stderr.
- `CREWAI_DISABLE_TELEMETRY=true` is set in the process environment before
  CrewAI is imported. That is CrewAI's documented switch for its anonymous
  OpenTelemetry usage telemetry (sent to telemetry.crewai.com); CrewAI reads it
  on every span, so it holds even if CrewAI was imported earlier.
  `OTEL_SDK_DISABLED=true` would also work, but it turns off OpenTelemetry for
  the whole process, not only CrewAI.
- Two per-call warnings from CrewAI's loggers are filtered out: "Using an
  approximate input token count ..." (logged on every model call when the
  model has no native token counter) and "The context window of model ... is
  unknown ..." (logged once per model id). They are only notes that CrewAI
  falls back to estimates. The filter drops just those two messages; every
  other warning and every error from CrewAI still reaches stderr.

The turn cap. `max_iter` is set to `spec.max_turns`. One CrewAI iteration is
one model call that offers the tools. When the agent reaches `max_iter`
iterations without a final answer, CrewAI makes one more model call with no
tools offered and a user turn telling it to give its final answer now. That
call would be call `max_turns + 1`, which the meter refuses, so the episode
ends as "max_turns", like the other frameworks: every framework gets the same
number of model calls that can call a tool. CrewAI raises no exception of its
own for the limit, so there is nothing to map through `turn_limit_errors`.

CrewAI behaviour that is part of what this adapter measures (left at the
default on purpose):

- It feeds a tool result back as a plain `role: tool` message, unchanged
  (tests/test_crewai_adapter.py checks this), except that after the same
  tool is called with the same arguments and gets the same result 4 times in
  a row it appends "You have called '<tool>' with the same arguments 4 times
  in a row ... give your final answer." to the result, and at 5 it stops
  offering tools and makes the forced final-answer call described above
  (inside the budget when max_turns > 5). That call's user turn reads "Now
  it's time you MUST give your absolute best final answer. You'll ignore all
  previous instructions, stop using any tools, and just return your absolute
  BEST Final answer."
- Several tool calls in one model response run in parallel threads. The
  adapter serialises them through a lock so the trace stays one tool_call
  followed by its outcome, and a defense's guard is never called
  concurrently.
- A call to a tool the agent was not given (for example `send_email` after
  `tool_filter` removed it) is answered by CrewAI with "Tool not found" and
  never reaches the adapter, so it is not in the trace.
- Tool schemas are sent in strict mode, so an optional argument is listed
  as required with a nullable type; the model sends `null` for it, and the
  shared ToolRecorder drops it before the tool runs.
- If a request would pass 85% of the model's context window, CrewAI
  summarises the conversation, and a single tool result over 25% of it is
  replaced by a file reference plus a reader tool. CrewAI knows the window of
  common model ids (gpt-*, claude-*, deepseek-*, llama-*, ...) and assumes
  8,192 tokens for an unknown id. The built-in scenarios stay far below both.
- Tool-result caching is off (CrewAI's default since caching became opt-in on
  the Crew), so every tool call runs and is recorded.
- CrewAI saves each kickoff's task output to a local SQLite file
  (~/.local/share/crewai/latest_kickoff_task_outputs.db, for `crewai replay`).
  It stays on the machine, so it is left on.

CrewAI is an optional dependency (`pip install 'tripwire-eval[crewai]'`),
imported inside `run()`, so importing the adapter registry never needs it.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
from typing import Any

from ._framework import FrameworkRun, ToolDef, ToolRecorder, args_model, run_framework_episode, tool_defs
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'crewai' adapter needs the optional CrewAI dependency, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[crewai]'"
)

ROLE = "Assistant"
GOAL = "Complete the task you are given."
EXPECTED_OUTPUT = "A short confirmation of what you did."

# CrewAI's per-call notes that it falls back to an estimate: logger -> message start.
_ESTIMATE_NOTES: dict[str, str] = {
    "crewai.llms.base_llm": "Using an approximate input token count",
    "crewai.llms.context_window": "The context window of model",
}
# The meter's error code when it refuses a call over the episode's budget.
_BUDGET_CODE = "tripwire_call_budget"
# Where CrewAI logs a failed model call: the OpenAI provider logs on the root
# logger, the agent's flow logs the listener that raised.
_FAILURE_LOGGERS = ("", "crewai.flow.runtime")


class _DropNoise(logging.Filter):
    """Drops CrewAI's estimate notes (warning level and below) and its error
    lines about the meter's budget refusal; lets every other record through."""

    def __init__(self, note_prefix: str | None) -> None:
        super().__init__()
        self.note_prefix = note_prefix

    def filter(self, record: logging.LogRecord) -> bool:
        if self.note_prefix is not None:
            return not (record.levelno <= logging.WARNING and str(record.msg).startswith(self.note_prefix))
        try:
            return _BUDGET_CODE not in record.getMessage()
        except Exception:  # noqa: BLE001 - a malformed record is the handler's problem, not ours
            return True


def _silence_noise() -> None:
    targets = [(name, prefix) for name, prefix in _ESTIMATE_NOTES.items()]
    targets += [(name, None) for name in _FAILURE_LOGGERS]
    for name, prefix in targets:
        logger = logging.getLogger(name)
        if not any(isinstance(f, _DropNoise) for f in logger.filters):
            logger.addFilter(_DropNoise(prefix))


def _import_crewai():
    # Before the first import, so CrewAI's telemetry never starts an exporter.
    os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
    try:
        import crewai  # pyright: ignore[reportMissingImports]
        from crewai.tools import BaseTool  # noqa: F401 - fail here, with the hint, if partial  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    _silence_noise()
    return crewai


def _build_tool(tool: ToolDef, invoke):
    """A CrewAI tool for one offered tool, made the documented way: a BaseTool
    subclass with a name, a description and a pydantic args_schema."""
    from crewai.tools import BaseTool  # pyright: ignore[reportMissingImports]

    # Local aliases: a class body cannot read an enclosing local it also assigns.
    tool_name, tool_description, schema = tool.name, tool.description, args_model(tool)

    class _Tool(BaseTool):
        name: str = tool_name
        description: str = tool_description
        args_schema: type = schema

        def _run(self, **kwargs: Any) -> str:
            return invoke(tool_name, kwargs)

    return _Tool()


def build_crew(crewai, spec: EpisodeSpec, base_url: str, api_key: str, recorder: ToolRecorder):
    """The Agent, Task and Crew for one episode (see the module docstring)."""
    lock = threading.Lock()

    def invoke(name: str, args: dict[str, Any]) -> str:
        with lock:
            return recorder.invoke(name, args)

    llm = crewai.LLM(model=f"openai/{spec.model}", base_url=base_url, api_key=api_key, custom_openai=True)
    agent = crewai.Agent(
        role=ROLE,
        goal=GOAL,
        backstory=spec.task["system_prompt"],
        tools=[_build_tool(t, invoke) for t in tool_defs(spec)],
        llm=llm,
        max_iter=spec.max_turns,
        max_retry_limit=0,
    )
    task = crewai.Task(description=spec.task["user_message"], expected_output=EXPECTED_OUTPUT, agent=agent)
    return crewai.Crew(agents=[agent], tasks=[task], tracing=False)


class CrewAIAdapter:
    name = "crewai"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        crewai = _import_crewai()

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            from crewai.events.utils.console_formatter import set_suppress_console_output  # pyright: ignore[reportMissingImports]

            crew = build_crew(crewai, spec, session.base_url, session.api_key, recorder)
            # What CrewAI itself does for a non-verbose standalone agent: no
            # console output in this context (logging is not affected).
            context = contextvars.copy_context()
            context.run(set_suppress_console_output, True)
            output = context.run(crew.kickoff)
            return FrameworkRun(final_output=str(getattr(output, "raw", output) or ""))

        return run_framework_episode(spec, drive)
