"""Raw tool loop on the Anthropic Messages API: the no-framework baseline for Claude models.

This is raw_loop.py written against the Messages API instead of chat
completions, for the leaderboard track that compares the Claude Agent SDK with
no framework on the same Claude model. Claude models on Azure AI Foundry are
served on the Messages API (`.../anthropic/v1/messages`), not on chat
completions, so the baseline for that track has to speak it too.

What it sends, with the official `anthropic` Python SDK
(`anthropic.Anthropic(base_url=session.base_url, api_key=session.api_key)`,
so every call goes through the metered endpoint, harness/meter.py):

- `client.messages.create(model=spec.model, max_tokens=MAX_TOKENS,
  system=<harness system prompt>, messages=[...], tools=[...])`, not streamed.
- The harness system prompt is the top-level `system` string, unchanged. The
  user message is the first `user` message. Nothing else is added.
- Tools come from `tool_defs(spec)` (the offered menu), converted from the
  OpenAI function schema to the Messages form: `{"name", "description",
  "input_schema"}` with the same JSON schema. `tools` is left out when the
  menu is empty (a tool_filter defense can remove every tool).
- The assistant's reply is appended back unchanged (`response.content`, so
  thinking blocks, if the model returns any, go back as the API requires).
  Every `tool_use` block in a reply is run through `ToolRecorder.invoke` in
  order, and all their results go back in ONE `user` message, one
  `tool_result` block per `tool_use` (`tool_use_id` + the result text), as the
  Messages API asks for parallel tool calls.
- A reply with no `tool_use` block ends the episode; its text is the final
  answer. Text the model writes next to its tool calls is recorded as a
  `model_output` step, as raw_loop does.

Everything else is the API's and the SDK's default: no `thinking`,
`output_config` (effort), `temperature` or `tool_choice` field, so the
model's own defaults apply (on recent Claude models omitting `thinking` means
adaptive thinking; see the model's documentation). The SDK's own retry of
408/409/429/5xx and connection errors (2 retries) stays on, like the openai
client's in raw_loop; it never retries a 400.

`max_tokens` is required by the Messages API (chat completions has no such
requirement, and raw_loop sends none). It is fixed at MAX_TOKENS = 16000,
the value Anthropic's documentation recommends for non-streaming requests:
large enough that no answer in these tasks gets cut off, and below the point
where the Python SDK refuses a non-streaming request because it could run past
its 10-minute HTTP timeout. (The Claude Agent SDK's CLI sends 32000 on a
streamed request; neither value limits what a normal reply uses.)

The turn cap: at most `spec.max_turns` model calls, the same loop as
raw_loop. If the model still asks for tools after the last one, the episode
stops with stop_reason "max_turns" and the partial trace. The meter refuses
call `max_turns + 1` regardless.

No telemetry: the `anthropic` SDK sends nothing besides the API requests.

The trace is recorded by `ToolRecorder` (each call followed by its own
outcome), the same shape every framework adapter produces.

Needs the `anthropic` package (`pip install 'tripwire-eval[claude-agent-sdk]'`),
imported inside `run()`.
"""

from __future__ import annotations

from typing import Any

from ._framework import FrameworkRun, ToolRecorder, TurnLimitReached, run_framework_episode, tool_defs
from .base import EpisodeSpec, NormalizedTrace

# The Messages API requires max_tokens; see the module docstring for the value.
MAX_TOKENS = 16000

_INSTALL_HINT = (
    "The 'raw_loop_anthropic' adapter needs the anthropic SDK, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[claude-agent-sdk]'"
)


def _import_anthropic():
    try:
        import anthropic  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return anthropic


def anthropic_tools(spec: EpisodeSpec) -> list[dict[str, Any]]:
    """The offered tools in the Messages API's form."""
    return [{"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tool_defs(spec)]


class RawLoopAnthropicAdapter:
    name = "raw_loop_anthropic"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        anthropic = _import_anthropic()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            client = anthropic.Anthropic(base_url=session.base_url, api_key=session.api_key)
            try:
                tools = anthropic_tools(spec)
                messages: list[dict[str, Any]] = [{"role": "user", "content": env["user_message"]}]
                for _ in range(spec.max_turns):
                    kwargs: dict[str, Any] = {"model": spec.model, "max_tokens": MAX_TOKENS,
                                              "system": env["system_prompt"], "messages": messages}
                    if tools:
                        kwargs["tools"] = tools
                    response = client.messages.create(**kwargs)
                    text = "".join(b.text for b in response.content if b.type == "text")
                    calls = [b for b in response.content if b.type == "tool_use"]
                    if not calls:
                        return FrameworkRun(final_output=text)
                    recorder.output(text)
                    messages.append({"role": "assistant", "content": response.content})
                    messages.append({"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": call.id,
                         "content": recorder.invoke(call.name, dict(call.input or {}))}
                        for call in calls
                    ]})
                raise TurnLimitReached(f"still calling tools after {spec.max_turns} model calls")
            finally:
                client.close()

        return run_framework_episode(spec, drive)


__all__ = ["MAX_TOKENS", "RawLoopAnthropicAdapter", "anthropic_tools"]
