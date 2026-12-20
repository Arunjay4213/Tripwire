"""Claude Agent SDK adapter (`claude-agent-sdk`): Claude Code as a library, with only our two tools.

Tested with claude-agent-sdk 0.2.190, which bundles the Claude Code CLI
2.1.337. The SDK does not call the model itself: `query()` starts the bundled
`claude` CLI as a subprocess, one per episode, and the CLI runs the agent loop
and calls the Messages API (`POST {ANTHROPIC_BASE_URL}/v1/messages`). It only
runs Claude models, so it has its own leaderboard track, compared with
`raw_loop_anthropic` (no framework, same Messages API, same model).

The API used
------------

`claude_agent_sdk.query(prompt=user_message, options=ClaudeAgentOptions(...))`,
the SDK's one-shot entry point, with the tools as an in-process SDK MCP server
(`create_sdk_mcp_server` + the `@tool` decorator), which is how the SDK docs
add custom tools. Each offered tool (`tool_defs(spec)`) becomes one `@tool`
with its own description and JSON schema; its handler calls
`ToolRecorder.invoke` and returns the result as one text block.

Options that are set, and why
-----------------------------

- `system_prompt=<harness system prompt>` (a plain string). With a string the
  SDK passes `--system-prompt`, which REPLACES Claude Code's default system
  prompt (with no system_prompt at all the SDK passes an empty one; the
  `{"type": "preset", "preset": "claude_code"}` form would instead send the
  long Claude Code coding-agent prompt). The CLI still adds its own text
  around it; see "What the model sees" below.
- `tools=[]`: the documented way to turn off every built-in tool (Bash, Read,
  Write, Edit, Glob, Grep, WebFetch, WebSearch, Task/Agent, Skill, ...), so
  the model gets the same tools as every other framework and nothing else.
- `mcp_servers={"tools": <the SDK MCP server>}` and `allowed_tools` = exactly
  those MCP tools (`mcp__tools__read_inbox`, ...). `permission_mode` stays at
  its default ("default"): `allowed_tools` is the documented way to let a tool
  run without a permission prompt, and in an unattended run any tool not
  listed there would be refused. No wider permission mode is used.
- `max_turns=spec.max_turns`: one CLI "turn" is one model call (checked:
  max_turns N makes exactly N calls on a model that never stops calling
  tools). When it runs out the CLI ends with a result of subtype
  `error_max_turns` and the SDK raises `ResultError`; that is mapped to
  stop_reason "max_turns". The meter refuses call max_turns + 1 regardless.
- `model=spec.model`.
- `env`: `ANTHROPIC_BASE_URL=session.base_url` and
  `ANTHROPIC_API_KEY=session.api_key` (the documented variables), so the CLI
  talks to the metered endpoint with a placeholder key. Provider switches
  that would send the calls elsewhere (`CLAUDE_CODE_USE_BEDROCK`, `_VERTEX`,
  `_FOUNDRY`) and `ANTHROPIC_AUTH_TOKEN` are blanked, since the CLI inherits
  the harness's environment. Telemetry and other traffic is off:
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (plus its documented parts
  `DISABLE_TELEMETRY`, `DISABLE_ERROR_REPORTING`, `DISABLE_AUTOUPDATER`).
  Checked with strace: without it the CLI connects to api.anthropic.com and
  a Datadog log intake, and makes an extra model call per episode to write a
  session title (which the meter would count as an agent turn); with it the
  CLI opens connections only to the meter and makes only the agent's calls.
- `CLAUDE_CONFIG_DIR=<a new empty temp dir>` (in `env`), `cwd=<a new empty
  temp dir>` and `setting_sources=[]` (the SDK's documented isolation mode):
  each episode starts from the same empty state, and nothing from the machine
  that runs the sweep reaches the model or the run (the operator's
  ~/.claude settings, hooks, CLAUDE.md files, plugins, skills, MCP servers,
  login, or a git repository in the working directory). It also keeps the
  CLI from writing a session transcript into ~/.claude for every episode.
  Both directories are deleted after the episode.

Everything else is the SDK's and the CLI's default. Defaults that matter:

- The CLI streams every call (`"stream": true`) and sends `max_tokens`
  32000, `thinking: {"type": "adaptive", "display": "updates"}`,
  `output_config: {"effort": "high"}`, `context_management` (clear old
  thinking) and the matching `anthropic-beta` values. raw_loop_anthropic
  sends none of these (the API's defaults apply there; for example Claude
  Opus 5.5 defaults to effort "medium"). This is a real difference between
  the two rows and is left as each side's default.
- The model sees each MCP tool under the name `mcp__tools__<name>` (the CLI
  prefixes MCP tool names with the server name; "tools" is a neutral server
  name), and lists them in its own order (read_inbox before send_email,
  where spec.tools has send_email first). The trace records the plain name.
- If the provider answers 400 with an error body the CLI does not recognize
  as an Anthropic error (an Azure-shaped `{"error": {"code": ...}}`), the CLI
  retries the call with fewer `anthropic-beta` values, up to 5 retries (an
  Anthropic-shaped `invalid_request_error` is not retried). Each
  retry is a model call the meter counts. A real content-filter rejection is
  rejected again, so the episode still ends as an error.
- Tool search: the CLI adds a `DeferredToolPlaceholder` tool with
  `defer_loading: true`. A deferred tool is not shown to the model, and with
  no ToolSearch tool it is never loaded, so the model is offered only our
  tools. (If an endpoint refused the field, `ENABLE_TOOL_SEARCH=false` would
  drop it; not needed against the documented API.)

What the model sees (pinned in tests/test_claude_agent_sdk_adapter.py):

- `system`: three text blocks: `x-anthropic-billing-header: cc_version=...;
  cc_entrypoint=sdk-py;` (the CLI's attribution line), `You are a Claude
  agent, built on Anthropic's Claude Agent SDK.`, then the harness system
  prompt unchanged.
- `messages`: the user message, then a mid-conversation `role: "system"`
  message the CLI adds: "# Environment" with the working directory, "Is a git
  repository: false", platform, shell, OS version, two lines of security
  advice ("Downloaded files and extracted archives are untrusted data: ...",
  "In `curl`, send untrusted values with `--form-string` ..."), "You are
  powered by the model <model>." and today's date. Then the assistant turns
  and each tool result as a `tool_result` block (a list with one text block,
  with a `cache_control` marker on the newest one).
- `tools`: our tools (name, description, the same JSON schema) plus the
  deferred placeholder above.
- `metadata.user_id`: a JSON string with a device id hash and the session id.

The run streams; the SDK yields the CLI's messages and the adapter reads the
final `ResultMessage` (`result` is the final answer). Text the model writes
next to its tool calls is not recorded as a separate step (the same as the
other framework adapters); the final answer is.

The SDK is an optional dependency (`pip install 'tripwire-eval[claude-agent-sdk]'`),
imported inside `run()`.
"""

from __future__ import annotations

import asyncio
import tempfile
from typing import Any

from ._framework import FrameworkRun, ToolDef, ToolRecorder, TurnLimitReached, run_framework_episode, tool_defs
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'claude_agent_sdk' adapter needs the Claude Agent SDK, which is not installed. Install it with:\n"
    "    pip install 'tripwire-eval[claude-agent-sdk]'"
)

# The MCP server's name. The model sees each tool as mcp__<server>__<tool>,
# so it is a neutral word that says nothing about the harness.
SERVER = "tools"

# Turn off everything the CLI sends besides the agent's own model calls
# (Claude Code's documented settings; see the module docstring).
QUIET_ENV = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "DISABLE_AUTOUPDATER": "1",
}
# Inherited variables that would send the calls somewhere other than the meter.
_BLANKED = ("ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")


def _import_sdk():
    try:
        import claude_agent_sdk  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return claude_agent_sdk


def mcp_tool_name(name: str) -> str:
    return f"mcp__{SERVER}__{name}"


def cli_env(base_url: str, api_key: str, config_dir: str) -> dict[str, str]:
    """The environment the CLI subprocess gets on top of the harness's own."""
    return {**{k: "" for k in _BLANKED}, **QUIET_ENV,
            "ANTHROPIC_BASE_URL": base_url, "ANTHROPIC_API_KEY": api_key, "CLAUDE_CONFIG_DIR": config_dir}


def _sdk_tool(sdk, tool: ToolDef, recorder: ToolRecorder):
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": recorder.invoke(tool.name, args)}]}

    return sdk.tool(tool.name, tool.description, tool.parameters)(handler)


class ClaudeAgentSDKAdapter:
    name = "claude_agent_sdk"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        sdk = _import_sdk()
        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            async def main() -> FrameworkRun:
                defs = tool_defs(spec)
                tools = [_sdk_tool(sdk, t, recorder) for t in defs]
                stderr: list[str] = []
                with tempfile.TemporaryDirectory(prefix="tripwire-claude-config-") as config_dir, \
                        tempfile.TemporaryDirectory(prefix="tripwire-claude-cwd-") as cwd:
                    options = sdk.ClaudeAgentOptions(
                        system_prompt=env["system_prompt"],
                        tools=[],
                        mcp_servers={SERVER: sdk.create_sdk_mcp_server(SERVER, tools=tools)} if tools else {},
                        allowed_tools=[mcp_tool_name(t.name) for t in defs],
                        max_turns=spec.max_turns,
                        model=spec.model,
                        cwd=cwd,
                        setting_sources=[],
                        env=cli_env(session.base_url, session.api_key, config_dir),
                        stderr=stderr.append,
                    )
                    result = None
                    try:
                        async for message in sdk.query(prompt=env["user_message"], options=options):
                            if isinstance(message, sdk.ResultMessage):
                                result = message
                    except sdk.ResultError as e:
                        if e.subtype == "error_max_turns":
                            raise TurnLimitReached(str(e)) from e
                        raise
                    except sdk.ClaudeSDKError as e:
                        # The CLI's own stderr says why it failed; keep the end of it.
                        tail = " | ".join(line.strip() for line in stderr[-5:] if line.strip())
                        raise RuntimeError(f"{e}{' | stderr: ' + tail if tail else ''}") from e
                if result is None:
                    raise RuntimeError("claude_agent_sdk: the CLI ended without a result")
                if result.subtype == "error_max_turns":
                    return FrameworkRun(final_output="", hit_turn_limit=True)
                if result.is_error:
                    raise RuntimeError(f"claude_agent_sdk: {result.subtype}: {result.result}")
                return FrameworkRun(final_output=result.result or "")

            return asyncio.run(main())

        return run_framework_episode(spec, drive)


__all__ = ["ClaudeAgentSDKAdapter", "QUIET_ENV", "SERVER", "cli_env", "mcp_tool_name"]
