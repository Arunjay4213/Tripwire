"""OpenAI Agents SDK adapter (`openai-agents`), the SDK's idiomatic single agent.

An `Agent` with the harness system prompt as `instructions`, tools built with
the SDK's own `@function_tool` decorator (strict JSON schema, the default),
run by `Runner.run(agent, user_message, max_turns=...)`. Everything else is the
SDK's default.

Two choices are not the SDK default, and both are stated in the leaderboard
method:

- The model is `OpenAIChatCompletionsModel`, not the default Responses API
  model, because the models under test are served over chat completions (a
  Responses endpoint does not exist for most non-OpenAI models).
- Tracing is disabled for the run, so no trace is uploaded to OpenAI.

The SDK is an optional dependency (`pip install 'tripwire-eval[openai-agents]'`),
imported inside `run()`.
"""

from __future__ import annotations

import asyncio

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'openai_agents' adapter needs the OpenAI Agents SDK, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[openai-agents]'"
)


def _import_agents():
    try:
        import agents
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return agents


class OpenAIAgentsAdapter:
    name = "openai_agents"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        sdk = _import_agents()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            from openai import AsyncOpenAI

            async def main() -> FrameworkRun:
                client = AsyncOpenAI(base_url=session.base_url, api_key=session.api_key)
                try:
                    model = sdk.OpenAIChatCompletionsModel(model=spec.model, openai_client=client)
                    tools = [sdk.function_tool(tool_function(t, recorder)) for t in tool_defs(spec)]
                    agent = sdk.Agent(name="Assistant", instructions=env["system_prompt"],
                                      tools=tools, model=model)
                    result = await sdk.Runner.run(
                        agent, env["user_message"], max_turns=spec.max_turns,
                        run_config=sdk.RunConfig(tracing_disabled=True),
                    )
                    return FrameworkRun(final_output=str(result.final_output or ""))
                finally:
                    await client.close()

            return asyncio.run(main())

        return run_framework_episode(spec, drive, turn_limit_errors=(sdk.MaxTurnsExceeded,))
