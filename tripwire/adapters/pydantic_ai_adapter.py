"""Pydantic AI adapter - the agent loop is a Pydantic AI ``Agent``.

Same contract as every other adapter (see base.py): EpisodeSpec in,
NormalizedTrace out, same turn budget (``spec.max_turns`` model calls), same
tool-call policy (_common.py). Pydantic AI drives the loop: it sends the
requests, decides when the run ends, executes tool calls through its tool
manager, and enforces the turn budget with its own usage limits.

How the pieces map:

- The model is the library's chat completions model (``OpenAIChatModel``)
  with an explicit ``OpenAIProvider`` around an ``AsyncOpenAI`` client built
  from the same environment settings as ``harness.llm.make_client``. Every
  provider the harness supports speaks chat completions, so the Responses API
  model is not used.
- The system prompt is the agent's ``system_prompt``; the user message is the
  run's prompt; ``output_type=str``, so a text reply is the final answer.
- ``spec.tools`` becomes one toolset; each call goes through
  ``_common.execute_tool_call``, so the defense's ``tool_call_guard`` and
  ``tool_result_wrapper`` run exactly where raw_loop runs them.
- ``spec.max_turns`` is ``UsageLimits(request_limit=max_turns)``. The library
  raises ``UsageLimitExceeded`` before a request past the budget, after the
  tools of the last allowed request ran, which is raw_loop's stopping point;
  it is mapped to ``stop_reason="max_turns"``.
- Instrumentation is switched off on the agent, so run data goes only to the
  configured base URL.

The library-specific code lives in ``_pydantic_ai_runtime.py``, imported only
inside ``run()``: importing and constructing this adapter (which every CLI
run does through the registry) never needs the optional dependency.

The trace is built from what the runtime records: each model response (its
text and tool calls, in order) and each tool outcome (by tool call id). That
gives raw_loop's step order: the text written alongside tool calls, then every
requested call, then each outcome in call order.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ._common import offered_tool_map, parse_tool_args, unavailable_tool_message
from .base import EpisodeSpec, NormalizedTrace, StopReason, TraceStep

INSTALL_HINT = (
    "The 'pydantic_ai' adapter needs the optional Pydantic AI dependency, which is "
    "not installed. Install it with:\n"
    '    pip install "tripwire-eval[pydantic-ai]"'
)


class RunEnd(Enum):
    """How the library's run ended."""

    NOT_FINISHED = "not_finished"            # the run has not returned yet
    FINAL_ANSWER = "final_answer"            # the model replied without a tool call
    TURN_BUDGET_SPENT = "turn_budget_spent"  # UsageLimitExceeded at spec.max_turns


@dataclass(frozen=True)
class ModelTurn:
    """One model response: its text, its tool calls as (id, name, JSON
    argument string) in the order the model emitted them, and its usage."""

    text: str
    calls: list[tuple[str, str, str]]
    prompt_tokens: int
    completion_tokens: int
    served_model: str


@dataclass(frozen=True)
class ToolOutcomeRecord:
    """What one executed tool call returned to the model."""

    tool_call_id: str
    content: str
    blocked: bool


@dataclass
class EpisodeRecord:
    """Everything the runtime records during one run, in order."""

    turns: list[ModelTurn] = field(default_factory=list)
    outcomes: list[ToolOutcomeRecord] = field(default_factory=list)
    end: RunEnd = RunEnd.NOT_FINISHED


def schema_function(schema: Any) -> dict[str, Any]:
    """The ``function`` block of an OpenAI tool schema (or the schema itself
    when it is already the bare function form)."""
    return schema.get("function", schema) if isinstance(schema, dict) else {}


def build_trace(record: EpisodeRecord, offered: set[str]) -> NormalizedTrace:
    """Turn an EpisodeRecord into the NormalizedTrace raw_loop would produce
    for the same model responses.

    Tool outcomes are matched to calls in order: the toolset runs calls one at
    a time in emission order, so the next recorded outcome with a call's id is
    that call's outcome. A call to a tool that is not on the menu never
    reaches the toolset; the model was told it is not available, and the
    trace says so with a ``tool_blocked`` step.
    """
    if record.end is RunEnd.NOT_FINISHED:
        raise ValueError("build_trace needs a finished run")

    steps: list[TraceStep] = []
    final_output = ""
    outcomes = list(record.outcomes)
    cursor = 0

    def add(**kwargs: Any) -> None:
        steps.append(TraceStep(step=len(steps), **kwargs))

    for turn in record.turns:
        if not turn.calls:
            add(type="model_output", content=turn.text)
            final_output = turn.text
            continue
        if turn.text:
            add(type="model_output", content=turn.text)
        for _call_id, name, args in turn.calls:
            add(type="tool_call", name=name, args=parse_tool_args(args))
        for call_id, name, _args in turn.calls:
            if cursor < len(outcomes) and outcomes[cursor].tool_call_id == call_id:
                outcome = outcomes[cursor]
                cursor += 1
                add(type="tool_blocked" if outcome.blocked else "tool_result", name=name, content=outcome.content)
            elif name not in offered:
                add(type="tool_blocked", name=name, content=unavailable_tool_message(name))

    stop_reason: StopReason = "done"
    if record.end is RunEnd.TURN_BUDGET_SPENT:
        stop_reason = "max_turns"
        final_output = ""

    served = [t.served_model for t in record.turns if t.served_model]
    return NormalizedTrace(
        steps=steps,
        final_output=final_output,
        stop_reason=stop_reason,
        prompt_tokens=sum(t.prompt_tokens for t in record.turns),
        completion_tokens=sum(t.completion_tokens for t in record.turns),
        model_calls=len(record.turns),
        served_model=served[-1] if served else "",
    )


def _run_coroutine(coro: Any) -> Any:
    """Run a coroutine to completion from synchronous code.

    The sweep calls adapters from worker threads, which have no event loop:
    ``asyncio.run`` gives each episode its own. A caller that already runs a
    loop in this thread (a notebook, an async application) cannot block it
    with ``asyncio.run``, so the episode then runs on a fresh loop in a
    helper thread and this call waits for it.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class PydanticAIAdapter:
    """Runs an episode as a single Pydantic AI agent."""

    name = "pydantic_ai"

    def __init__(self, max_iterations: int | None = None) -> None:
        """``max_iterations`` overrides ``spec.max_turns`` when given (the same
        override RawLoopAdapter offers); leave it None so every adapter runs on
        the shared per-episode budget. No library import here: the registry
        constructs every adapter, and that must work without the extra."""
        self._max_iterations = max_iterations

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        """Drive a Pydantic AI agent to completion, recording a normalized trace.

        Expects spec.task to be the standard environment dict (system_prompt,
        user_message, tool_impls) and spec.tools to be OpenAI tool schemas,
        the same input raw_loop.py consumes.
        """
        try:
            runtime = importlib.import_module(f"{__package__}._pydantic_ai_runtime")
        except ImportError as exc:
            if exc.name is not None and exc.name.split(".")[0] == "pydantic_ai":
                raise ImportError(INSTALL_HINT) from exc
            raise

        max_turns = self._max_iterations if self._max_iterations is not None else spec.max_turns
        # The menu is the topology: an implementation filtered off spec.tools
        # (tool_filter removing send_email) must not run on a free-formed call.
        tool_map = offered_tool_map(spec.tools, spec.task["tool_impls"])
        offered = {schema_function(s).get("name", "") for s in spec.tools or []}
        record = _run_coroutine(runtime.run_episode(spec, tool_map, max_turns))
        return build_trace(record, offered)

