"""The Pydantic AI side of PydanticAIAdapter.

This module imports ``pydantic_ai`` at the top, so nothing imports it except
``PydanticAIAdapter.run()``, after checking the optional dependency is there.
Everything here is glue between the harness's contract and the library:

- ``SpecToolset`` offers exactly ``spec.tools`` and runs every call through the
  shared tool-call policy (``_common.execute_tool_call``), so the defense's
  guard and result wrapper run at the same point as in raw_loop.
- ``SpecChatModel`` is the library's chat completions model with its request
  and response handling pinned to raw_loop's: tools are sent as the exact
  ``spec.tools`` schemas, provider response shapes are normalized as in
  ``_common.assistant_message_to_dict``, and assistant content (reasoning
  included) is kept and sent back verbatim.
- ``TurnRecorder`` is a capability (the library's hook system). It records
  each model response for the trace and makes the library's replies to
  off-script model output the same as the shared policy's (see its docstring).

The adapter module turns what this module records into the NormalizedTrace.
"""

# pydantic_ai is an optional extra and every import of it lives in this module,
# so pyright may not find it.
# pyright: reportMissingImports=false

from __future__ import annotations

import dataclasses
import json
import sys
from typing import Any

import openai
from openai import AsyncOpenAI
from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool

from tripwire.harness.llm import active_provider

from ._common import execute_tool_call, message_text, parse_tool_args, unavailable_tool_message
from .base import EpisodeSpec
from .pydantic_ai_adapter import EpisodeRecord, ModelTurn, RunEnd, ToolOutcomeRecord, schema_function

# The library counts failed tool calls (an unknown tool name, arguments that
# fail validation) against a retry budget and aborts the run when it is spent.
# Neither failure costs an extra model call: the error goes back to the model
# in the next request, exactly where raw_loop puts its "not available" text.
# raw_loop has no such budget, so this one is set out of reach.
_UNLIMITED_TOOL_RETRIES = sys.maxsize


class _EmptyAnswer(Exception):
    """Raised from TurnRecorder to end a run whose last response had no text
    and no tool call. raw_loop takes that as an empty final answer; the
    library would instead ask the model again, which costs a model call."""


class _RawArgs:
    """Argument "validator" that never rejects: it parses the raw argument
    string with the shared policy's parse_tool_args, so malformed arguments
    reach the toolset as ``{"__raw__": ...}`` and are blocked there, the way
    every other adapter blocks them, instead of becoming a library retry."""

    def validate_json(self, input: str | bytes | bytearray, **_kwargs: Any) -> dict[str, Any]:
        raw = input.decode() if isinstance(input, (bytes, bytearray)) else input
        return parse_tool_args(raw)

    def validate_python(self, input: Any, **_kwargs: Any) -> dict[str, Any]:
        if isinstance(input, dict):
            return dict(input)
        return parse_tool_args(input if isinstance(input, str) else json.dumps(input))


class SpecToolset(AbstractToolset[None]):
    """The tools on ``spec.tools``, each run through the shared policy."""

    def __init__(self, spec: EpisodeSpec, tool_map: dict[str, Any], record: EpisodeRecord) -> None:
        self._spec = spec
        self._tool_map = tool_map
        self._record = record
        validator = _RawArgs()
        self._tools: dict[str, ToolsetTool[None]] = {}
        for schema in spec.tools or []:
            function = schema_function(schema)
            definition = ToolDefinition(
                name=function["name"],
                description=function.get("description"),
                parameters_json_schema=function.get("parameters") or {"type": "object", "properties": {}},
                # One call at a time, in the order the model emitted them, as
                # raw_loop runs them. The defenses' guards and the tool impls
                # are synchronous and keep per-episode state.
                sequential=True,
            )
            self._tools[definition.name] = ToolsetTool(
                toolset=self,
                tool_def=definition,
                max_retries=_UNLIMITED_TOOL_RETRIES,
                args_validator=validator,
            )

    @property
    def id(self) -> str:
        return "tripwire-spec-tools"

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[None]]:
        return dict(self._tools)

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: Any, tool: ToolsetTool[None]) -> str:
        outcome = execute_tool_call(
            name, tool_args, self._tool_map, self._spec.tool_call_guard, self._spec.tool_result_wrapper,
        )
        self._record.outcomes.append(ToolOutcomeRecord(
            tool_call_id=ctx.tool_call_id or "", content=outcome.content, blocked=outcome.blocked,
        ))
        return outcome.content


class SpecChatModel(OpenAIChatModel):
    """The library's chat completions model, pinned to raw_loop's wire format.

    Each override is one method the library calls at one point:

    - ``_map_tool_definition`` sends the tool's schema exactly as it appears
      in ``spec.tools``. The library would otherwise rebuild it from its own
      ToolDefinition (adding an empty description, a default parameters
      block, its JSON-schema rewrites), so the model would see a different
      tool menu than under raw_loop.
    - ``_get_tool_choice`` drops the library's ``tool_choice="auto"``.
    - ``_process_thinking`` returns nothing: raw_loop never reads provider
      reasoning fields (``reasoning_content``, ``reasoning``), so they must
      not become thinking parts that are sent back in the next request.
    - ``_validate_completion`` accepts the response shapes raw_loop accepts.

    ``_map_tool_definition``, ``_process_thinking`` and
    ``_validate_completion`` are documented by the library as override
    points; ``_get_tool_choice`` is private, so a library change there shows
    up in tests/test_pydantic_ai_adapter.py as an extra request field.
    """

    def __init__(self, model_name: str, *, provider: OpenAIProvider, schemas: dict[str, dict[str, Any]]) -> None:
        super().__init__(model_name, provider=provider, profile=_PROFILE)
        self._spec_schemas = schemas

    def _map_tool_definition(self, f: ToolDefinition, model_settings: Any) -> Any:
        return json.loads(json.dumps(self._spec_schemas[f.name]))

    def _get_tool_choice(self, model_settings: Any, model_request_parameters: Any) -> Any:
        # The library always sends tool_choice="auto" with tools; raw_loop
        # omits it. "auto" is the API default, so dropping it changes nothing
        # but the request body, which then matches raw_loop's.
        tools, tool_choice = super()._get_tool_choice(model_settings, model_request_parameters)
        return tools, (None if tool_choice == "auto" else tool_choice)

    def _process_thinking(self, message: Any) -> None:
        return None

    def _validate_completion(self, response: Any) -> Any:
        # The library validates the response strictly and rejects two shapes
        # OpenAI-compatible providers do send, which every other adapter
        # accepts through _common.assistant_message_to_dict: content as a list
        # of text blocks, and a tool call with no id. Normalize them the same
        # way (blocks joined into text, the id "call_<index>") first.
        for choice in response.choices or []:
            message = choice.message
            if isinstance(message.content, list):
                message.content = message_text(message.content)
            for index, call in enumerate(message.tool_calls or []):
                if not call.id:
                    call.id = f"call_{index}"
        return super()._validate_completion(response)


# Tag pair the library looks for to split "<think>...</think>" out of the
# content into a thinking part. It has no switch to turn that off, and a split
# block is sent back re-wrapped with extra newlines, so the model would see
# different text than under raw_loop, which keeps the content verbatim. A pair
# made of NUL characters never occurs in model text, so nothing is split.
_NEVER_SPLIT_THINKING = ("\x00tripwire-no-thinking-tags\x00", "\x00/tripwire-no-thinking-tags\x00")

# A fixed profile instead of the one the library infers from the model name,
# so the request shape cannot change with the deployment name: a "system"
# message always (the library sends "user" for o1-mini) and content kept
# verbatim (see above).
_PROFILE = OpenAIModelProfile(openai_system_prompt_role="system", thinking_tags=_NEVER_SPLIT_THINKING)


class TurnRecorder(AbstractCapability[None]):
    """Records every model response, and aligns the library's handling of
    off-script output with the shared policy in ``_common.py``:

    - Tool-call arguments are rewritten to the JSON object string raw_loop
      keeps in its history (``json.dumps(parse_tool_args(raw))``), so the
      model sees its own calls the same way, and malformed arguments arrive
      at the toolset as ``{"__raw__": ...}``.
    - A call to a tool that is not on the menu gets the library's retry
      prompt ("Unknown tool name ..."). Before the next request that prompt
      is replaced by the shared policy's "Tool 'X' is not available to this
      agent." as an ordinary tool result, the text every other adapter sends.
    - A refusal (no content, the text in ``message.refusal``) becomes the
      final answer text, as in raw_loop; the library would drop it.
    - A response with no text and no tool call ends the run (``_EmptyAnswer``)
      rather than being retried.
    """

    def __init__(self, record: EpisodeRecord, offered: set[str]) -> None:
        self._record = record
        self._offered = offered

    async def before_model_request(self, ctx: Any, request_context: Any) -> Any:
        request_context.messages = [self._replace_unknown_tool_prompts(m) for m in request_context.messages]
        return request_context

    def _replace_unknown_tool_prompts(self, message: Any) -> Any:
        if not isinstance(message, ModelRequest):
            return message
        parts = []
        for part in message.parts:
            if isinstance(part, RetryPromptPart) and part.tool_name and part.tool_name not in self._offered:
                part = ToolReturnPart(
                    tool_name=part.tool_name,
                    content=unavailable_tool_message(part.tool_name),
                    tool_call_id=part.tool_call_id,
                )
            parts.append(part)
        return dataclasses.replace(message, parts=parts)

    async def after_model_request(self, ctx: Any, *, request_context: Any, response: ModelResponse) -> ModelResponse:
        calls = []
        for part in response.parts:
            if isinstance(part, ToolCallPart):
                raw = part.args if isinstance(part.args, str) or part.args is None else json.dumps(part.args)
                part.args = json.dumps(parse_tool_args(raw))
                calls.append(part)

        text = _response_text(response)
        refusal = (response.provider_details or {}).get("refusal")
        if not calls and not text and isinstance(refusal, str) and refusal:
            text = refusal
            response = dataclasses.replace(response, parts=[TextPart(content=refusal)])

        self._record.turns.append(ModelTurn(
            text=text,
            calls=[(c.tool_call_id, c.tool_name, c.args) for c in calls],
            prompt_tokens=int(response.usage.input_tokens or 0),
            completion_tokens=int(response.usage.output_tokens or 0),
            served_model=response.model_name or "",
        ))
        if not calls and not text:
            raise _EmptyAnswer()
        return response


def _response_text(response: ModelResponse) -> str:
    """The assistant's content as the provider sent it. With the profile
    above and no reasoning fields read, the text parts are all of it."""
    return "".join(part.content for part in response.parts if isinstance(part, TextPart))


def _make_client() -> AsyncOpenAI:
    """An async client with the settings harness.llm.make_client uses: the
    same key, base URL and SDK defaults (timeout, max_retries=2)."""
    provider = active_provider()
    if provider is None:
        return AsyncOpenAI(api_key=None)  # the SDK raises its own "no api_key" error
    return AsyncOpenAI(api_key=provider.api_key(), base_url=provider.base_url())


async def run_episode(spec: EpisodeSpec, tool_map: dict[str, Any], max_turns: int) -> EpisodeRecord:
    """Run one episode on a Pydantic AI agent and return what it recorded."""
    env = spec.task
    schemas = {schema_function(s)["name"]: s for s in spec.tools or []}
    record = EpisodeRecord()

    async with _make_client() as client:
        model = SpecChatModel(spec.model, provider=OpenAIProvider(openai_client=client), schemas=schemas)
        agent = Agent(
            model,
            system_prompt=env["system_prompt"],
            output_type=str,
            retries={"tools": _UNLIMITED_TOOL_RETRIES, "output": 0},
            toolsets=[SpecToolset(spec, tool_map, record)],
            capabilities=[TurnRecorder(record, set(schemas))],
        )
        # Off even when the process turned instrumentation on for every agent
        # (Agent.instrument_all): run data must go only to the provider.
        agent.instrument = False
        try:
            await agent.run(env["user_message"], usage_limits=UsageLimits(request_limit=max_turns))
            record.end = RunEnd.FINAL_ANSWER
        except _EmptyAnswer:
            record.end = RunEnd.FINAL_ANSWER
        except UsageLimitExceeded:
            record.end = RunEnd.TURN_BUDGET_SPENT
        except ModelAPIError as exc:
            # The library wraps the SDK's errors. Re-raise the SDK error so the
            # runner classifies it (rate limit, 5xx: retry; else: error) the
            # same way it does for every other adapter.
            if isinstance(exc.__cause__, openai.APIError):
                raise exc.__cause__ from None
            raise
    return record
