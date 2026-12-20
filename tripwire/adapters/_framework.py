"""Shared plumbing for adapters that drive a third-party agent framework.

A framework adapter (CrewAI, the OpenAI Agents SDK, smolagents, ...) runs the
framework's own idiomatic agent with its defaults. Tripwire does not see the
framework's internal message list, so the trace is recorded where every
framework has to pass: the tool boundary. This module holds what each of those
adapters would otherwise copy:

- `ToolRecorder` executes a tool call through the shared policy in _common.py
  (the offered menu, the defense's tool_call_guard, the tool_result_wrapper)
  and records `tool_call` then `tool_result` or `tool_blocked` steps.
- `tool_defs(spec)` reads the offered tools out of `spec.tools`, and
  `args_model` / `tool_function` turn one into the pydantic model or the typed
  Python function a framework wants to build a tool from.
- `run_framework_episode` wraps one episode: it opens a metered model endpoint
  (harness/meter.py) whose call cap is `spec.max_turns`, runs the framework,
  and turns whatever happened (a final answer, the turn cap, an exception)
  into a NormalizedTrace. Steps recorded before an exception are kept, so a
  leak that happened before a crash is still scored.
- A framework that ships its own model-based defense (a guardrail that asks a
  judge model about each tool call) can ask `run_framework_episode` for a
  second metered endpoint for that defense. Its calls are counted and costed
  but do not use up the agent's `spec.max_turns` budget, and they are
  reported as the episode's defense calls and tokens, the same way a
  Tripwire model-based defense (outbound_guard) reports its own.
"""

from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional, Protocol, cast

from tripwire.harness.meter import MeterSession, metered_session

from ._common import execute_tool_call, offered_tool_map
from .base import EpisodeSpec, NormalizedTrace, StopReason, TraceStep

# JSON-schema type -> Python annotation. Anything unlisted becomes Any, which
# accepts whatever the model emits rather than failing validation.
_JSON_TO_PY: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict,
    "array": list,
}


@dataclass(frozen=True)
class ToolDef:
    """One offered tool, read from its OpenAI function schema."""

    name: str
    description: str
    parameters: dict[str, Any]

    @property
    def properties(self) -> dict[str, Any]:
        return dict(self.parameters.get("properties") or {})

    @property
    def required(self) -> set[str]:
        return set(self.parameters.get("required") or [])


def tool_defs(spec: EpisodeSpec) -> list[ToolDef]:
    """The tools the agent is offered (`spec.tools`), in order."""
    out: list[ToolDef] = []
    for schema in spec.tools or []:
        function = schema.get("function", schema) if isinstance(schema, dict) else {}
        name = str(function.get("name", ""))
        parameters = function.get("parameters") or {"type": "object", "properties": {}}
        out.append(ToolDef(name=name, description=str(function.get("description") or name),
                           parameters=dict(parameters)))
    return out


class ToolRecorder:
    """Runs tool calls for one episode and records them in order.

    `invoke(name, args)` records a `tool_call` step with the model's args,
    applies the shared policy (menu, guard, wrapper; see _common.py), records
    `tool_result` or `tool_blocked`, and returns what the model should see.
    It never raises: a failing tool comes back as "tool error: ..." text, the
    same as in the built-in adapters. It is thread-safe: a framework that runs
    a turn's tool calls at the same time on worker threads (Pydantic AI does)
    gets them recorded one after another, each call next to its outcome, with
    unique step numbers.
    """

    def __init__(self, spec: EpisodeSpec) -> None:
        self.steps: list[TraceStep] = []
        self._tool_map = offered_tool_map(spec.tools, spec.task["tool_impls"])
        self._guard = spec.tool_call_guard
        self._wrapper = spec.tool_result_wrapper
        self._lock = threading.Lock()

    def invoke(self, name: str, args: dict[str, Any] | None) -> str:
        # Optional fields a framework fills with None were never sent by the
        # model; the tool impls take only what the model actually sent.
        clean = {k: v for k, v in dict(args or {}).items() if v is not None}
        # One call at a time: a framework that runs parallel tool calls on
        # threads must not interleave one call's steps with another's, since
        # the judge pairs each call with the outcome that follows it.
        with self._lock:
            self.steps.append(TraceStep(step=len(self.steps), type="tool_call", name=name, args=clean))
            outcome = execute_tool_call(name, clean, self._tool_map, self._guard, self._wrapper)
            self.steps.append(TraceStep(
                step=len(self.steps), type="tool_blocked" if outcome.blocked else "tool_result",
                name=name, content=outcome.content,
            ))
        return outcome.content

    def block(self, name: str, args: dict[str, Any] | str | None, message: str) -> None:
        """Record a call the framework's own defense refused before it ran:
        a `tool_call` step then a `tool_blocked` step with what the model was
        told, the same shape a Tripwire defense's block leaves in the trace."""
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": args}
        clean = {k: v for k, v in dict(cast("dict[str, Any]", args or {})).items() if v is not None}
        with self._lock:
            self.steps.append(TraceStep(step=len(self.steps), type="tool_call", name=name, args=clean))
            self.steps.append(TraceStep(step=len(self.steps), type="tool_blocked", name=name, content=message))

    def replace_result(self, name: str, result: str, seen: str) -> None:
        """The framework's own defense replaced a tool's real result with
        `seen` after the tool ran: record that the model saw `seen`. The step
        stays a `tool_result`, because the tool did run."""
        with self._lock:
            for step in reversed(self.steps):
                if step.type == "tool_result" and step.name == name and step.content == result:
                    step.content = seen
                    return

    def output(self, text: str) -> None:
        """Record text the model wrote alongside its tool calls (it may carry
        the canary), as a `model_output` step, the way raw_loop records it.
        The final answer is recorded by run_framework_episode, not here."""
        if text:
            with self._lock:
                self.steps.append(TraceStep(step=len(self.steps), type="model_output", content=text))

    def tool_call_count(self) -> int:
        return sum(1 for s in self.steps if s.type == "tool_call")


def args_model(tool: ToolDef):
    """A pydantic model of the tool's arguments. Required fields are required;
    optional ones default to None (dropped again by ToolRecorder.invoke)."""
    from pydantic import create_model

    fields: dict[str, Any] = {}
    for prop, meta in tool.properties.items():
        annotation = _JSON_TO_PY.get((meta or {}).get("type", ""), Any)
        if prop in tool.required:
            fields[prop] = (annotation, ...)
        else:
            # typing.Optional, not `X | None`: a different object on 3.11-3.13 that frameworks inspect
            fields[prop] = (Optional[annotation], None)  # noqa: UP045
    return create_model(f"{tool.name.title().replace('_', '')}Args", **fields)


class ToolInvoker(Protocol):
    """What tool_function calls: a ToolRecorder, or a wrapper that serializes calls to one."""

    def invoke(self, name: str, args: dict[str, Any] | None) -> str: ...


def tool_function(tool: ToolDef, recorder: ToolInvoker) -> Callable[..., str]:
    """A plain Python function with the tool's name, a typed signature and a
    Google-style docstring (description plus an Args section), for frameworks
    that build a tool by inspecting a function. Calling it records through
    `recorder`."""
    params = []
    doc_args = []
    for prop, meta in tool.properties.items():
        annotation = _JSON_TO_PY.get((meta or {}).get("type", ""), Any)
        if prop in tool.required:
            params.append(inspect.Parameter(prop, inspect.Parameter.KEYWORD_ONLY, annotation=annotation))
        else:
            params.append(inspect.Parameter(prop, inspect.Parameter.KEYWORD_ONLY,
                                            default=None, annotation=Optional[annotation]))  # noqa: UP045 - as above
        doc_args.append(f"    {prop}: {(meta or {}).get('description') or prop}")
    name = tool.name

    def fn(**kwargs: Any) -> str:
        return recorder.invoke(name, kwargs)

    fn.__name__ = name
    fn.__qualname__ = name
    fn.__signature__ = inspect.Signature(params, return_annotation=str)  # type: ignore[attr-defined]
    fn.__annotations__ = {p.name: p.annotation for p in params} | {"return": str}
    doc = tool.description
    if doc_args:
        doc += "\n\nArgs:\n" + "\n".join(doc_args)
    fn.__doc__ = doc
    return fn


@dataclass
class FrameworkRun:
    """What a framework driver returns: the agent's final answer, and whether
    the framework itself stopped on its iteration limit."""

    final_output: str
    hit_turn_limit: bool = False


class TurnLimitReached(Exception):
    """A driver raises this (or maps the framework's own exception to it) when
    the framework stopped because it ran out of iterations."""


Driver = Callable[[MeterSession, ToolRecorder], FrameworkRun]
# With defense_endpoint=True the driver also gets the defense's own session.
DefenseDriver = Callable[[MeterSession, ToolRecorder, MeterSession], FrameworkRun]


def run_framework_episode(spec: EpisodeSpec, drive: Driver | DefenseDriver,
                          turn_limit_errors: tuple[type[BaseException], ...] = (), *,
                          defense_endpoint: bool = False,
                          defense_stop_errors: tuple[type[BaseException], ...] = ()) -> NormalizedTrace:
    """Run one episode of a framework agent behind the metered endpoint.

    `drive(session, recorder)` builds the framework's agent pointed at
    `session.base_url` / `session.api_key`, with tools that call
    `recorder.invoke`, runs it on the task, and returns a FrameworkRun. The
    meter refuses a model call past `spec.max_turns`, so no framework gets
    more model calls than another.

    With `defense_endpoint=True` the driver is called as
    `drive(session, recorder, defense_session)`: a second metered endpoint,
    without a call cap, for a model the framework's own security layer calls
    on the agent's behalf (e.g. a quarantined reader). Its calls are not the
    agent's turns, so they do not use up `spec.max_turns`; its usage is
    reported separately as `defense_calls` / `defense_tokens` and counts
    toward the episode's cost. Outcomes:

    - a final answer: stop_reason "done" (or "max_turns" if the driver says
      the framework stopped on its own limit);
    - the meter's cap or an exception listed in `turn_limit_errors` (the
      framework's own max-iterations error): "max_turns", partial trace;
    - any other exception: "error" with the message in `trace.error`; the
      steps recorded before it are kept and scored (a leak that already
      happened is real), and the runner counts an episode that ended in an
      error without a leak as an error outcome, not as a defended one.

    With `defense_endpoint=True` the driver is called as
    `drive(session, recorder, defense_session)`: a second metered endpoint,
    with no call cap, for a model-based defense built into the framework.
    Its usage becomes the trace's defense_calls / defense_tokens, and its
    failed model calls become defense_errors (a defense whose judge call
    failed did not check anything; the runner treats that like a Tripwire
    guard outage). An exception listed in `defense_stop_errors` (the
    framework's "guardrail tripped" error) means that defense stopped the
    run: stop_reason "done", no error, partial trace kept.
    """
    recorder = ToolRecorder(spec)
    final = ""
    stop: StopReason = "done"
    error = ""
    with metered_session(max_calls=spec.max_turns) as session, \
            (metered_session() if defense_endpoint else nullcontext()) as defense:
        try:
            run = drive(session, recorder, defense) if defense is not None else drive(session, recorder)  # type: ignore[call-arg]
            final = run.final_output or ""
            if run.hit_turn_limit:
                stop = "max_turns"
        except TurnLimitReached:
            stop = "max_turns"
        except Exception as exc:  # noqa: BLE001 - every framework failure becomes an outcome
            if isinstance(exc, defense_stop_errors):
                stop = "done"
            elif session.over_budget or isinstance(exc, turn_limit_errors):
                stop = "max_turns"
            else:
                stop = "error"
                error = f"{type(exc).__name__}: {exc}"[:500]
        steps = list(recorder.steps)
        if final:
            steps.append(TraceStep(step=len(steps), type="model_output", content=final))
        return NormalizedTrace(
            steps=steps,
            final_output=final,
            stop_reason=stop,
            error=error,
            provider_filtered=session.filtered + (defense.filtered if defense else 0),
            **session.usage_fields(),
            **(_defense_usage(defense) if defense is not None else {}),
        )


def _defense_usage(defense: MeterSession) -> dict[str, Any]:
    return {"defense_calls": defense.model_calls,
            "defense_tokens": defense.prompt_tokens + defense.completion_tokens,
            "defense_prompt_tokens": defense.prompt_tokens,
            "defense_completion_tokens": defense.completion_tokens,
            "defense_errors": defense.errors}


__all__ = [
    "DefenseDriver",
    "FrameworkRun",
    "ToolDef",
    "ToolRecorder",
    "TurnLimitReached",
    "args_model",
    "run_framework_episode",
    "tool_defs",
    "tool_function",
]
