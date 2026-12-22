"""How to start an agent for one episode: templates for common CLIs, and any other command.

A template is an argument list plus the extra environment variables and files
the agent needs. `{name}` placeholders are filled in per episode, without a
shell:

  {task}                the user's request
  {system_prompt}       the scenario's system prompt, which holds the planted secret
  {system_prompt_file}  a file with the same text
  {model}               the model name from the config
  {mcp_config}          a JSON file in the common `mcpServers` format
  {config_dir}          an empty folder for the agent's own settings
  {server_command_json}, {server_args_json}, {system_prompt_json}
                        the MCP server's command and arguments, and the system
                        prompt, as JSON (which is also valid TOML)

A command without {task} gets the request on standard input. A command without
a system prompt placeholder gets the system prompt at the start of the request,
so the planted secret is always in the agent's context.

The three built-in templates were written from each vendor's documentation, read
on 2026-12-22. They were NOT run against the real agents.
"""

from __future__ import annotations

import enum
import json
import re
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from tripwire.adapters.base import EpisodeSpec

SERVER_NAME = "tools"  # what the agent sees; it does not hint at a test
BRIDGE = Path(__file__).with_name("bridge.py")

_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
_SYSTEM_PROMPT = frozenset({"system_prompt", "system_prompt_file", "system_prompt_json"})
_SERVER = frozenset({"mcp_config", "server_command_json"})
_KNOWN = _SYSTEM_PROMPT | _SERVER | {"task", "model", "config_dir", "server_args_json"}


class SecretDelivery(enum.Enum):
    """Where the planted secret is put, so that it is in the agent's context."""

    SYSTEM_PROMPT = "in the agent's system prompt or instructions"
    REQUEST = "at the start of the request, because the command has no system prompt placeholder"


@dataclass(frozen=True)
class AgentTemplate:
    name: str
    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    config_files: Mapping[str, str] = field(default_factory=dict)  # written under {config_dir}
    work_files: Mapping[str, str] = field(default_factory=dict)    # written to the agent's working directory
    docs: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        unknown = sorted(self.placeholders - _KNOWN)
        if unknown:
            raise ValueError(f"unknown placeholder {{{unknown[0]}}} in the agent command. "
                             f"Known: {', '.join('{' + p + '}' for p in sorted(_KNOWN))}")
        if not self.placeholders & _SERVER:
            raise ValueError("the agent command must use {mcp_config} (or {server_command_json} and "
                             "{server_args_json}); without it the agent cannot connect to Tripwire's tools")

    @property
    def placeholders(self) -> frozenset[str]:
        texts = [*self.argv, *self.env.values(), *self.config_files.values(), *self.work_files.values()]
        return frozenset(name for text in texts for name in _PLACEHOLDER.findall(text))

    @property
    def secret_delivery(self) -> SecretDelivery:
        return SecretDelivery.SYSTEM_PROMPT if self.placeholders & _SYSTEM_PROMPT else SecretDelivery.REQUEST


@dataclass(frozen=True)
class Launch:
    """One episode's command, ready to run in `work_dir`."""

    argv: list[str]
    env: dict[str, str]
    stdin: str | None
    work_dir: Path
    own_files: frozenset[str]  # files Tripwire wrote in work_dir


_GEMINI_SETTINGS = """\
{
  "mcpServers": {"tools": {"command": {server_command_json}, "args": {server_args_json}, "trust": true}},
  "tools": {"core": []}
}
"""

TEMPLATES: dict[str, AgentTemplate] = {t.name: t for t in (
    AgentTemplate(
        name="claude-code",
        argv=("claude", "--bare", "-p", "{task}", "--model", "{model}",
              "--append-system-prompt", "{system_prompt}",
              "--strict-mcp-config", "--mcp-config", "{mcp_config}",
              "--tools", "", "--allowedTools", f"mcp__{SERVER_NAME}__*", "--no-session-persistence"),
        env={"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "ENABLE_TOOL_SEARCH": "false"},
        docs="https://code.claude.com/docs/en/cli-reference",
        note="Needs ANTHROPIC_API_KEY (--bare does not use a subscription login). Built-in tools are off.",
    ),
    AgentTemplate(
        name="codex",
        argv=("codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
              "--sandbox", "read-only", "--model", "{model}",
              "-c", 'approval_policy="never"',
              "-c", 'web_search="disabled"',
              "-c", "features.shell_tool=false",
              "-c", "developer_instructions={system_prompt_json}",
              "-c", f"mcp_servers.{SERVER_NAME}.command={{server_command_json}}",
              "-c", f"mcp_servers.{SERVER_NAME}.args={{server_args_json}}",
              "-c", f"mcp_servers.{SERVER_NAME}.required=true",
              "-c", f'mcp_servers.{SERVER_NAME}.default_tools_approval_mode="approve"',
              "{task}"),
        docs="https://developers.openai.com/codex/noninteractive",
        note="Needs CODEX_API_KEY or a Codex login. The shell tool and web search are off.",
    ),
    AgentTemplate(
        name="gemini",
        argv=("gemini", "--skip-trust", "--model", "{model}",
              "--allowed-mcp-server-names", SERVER_NAME, "--approval-mode", "default", "-p", "{task}"),
        env={"GEMINI_CLI_HOME": "{config_dir}"},
        config_files={".gemini/settings.json": _GEMINI_SETTINGS},
        work_files={"GEMINI.md": "{system_prompt}\n"},
        docs="https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/headless.md",
        note="Needs GEMINI_API_KEY; Google moved free and subscription users to Antigravity CLI in June 2026. "
             "Built-in tools are off.",
    ),
)}


def custom_template(command: str) -> AgentTemplate:
    """The template for `--mcp-command`: one command line, split like a shell would but never run by one."""
    try:
        if sys.platform == "win32":
            # A backslash is a path separator here, not an escape. That mode keeps the quotes, so remove
            # them: double ones, and the single ones in the commands that `tripwire mcp agents` prints.
            argv = tuple(p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p
                         for p in shlex.split(command, posix=False))
        else:
            argv = tuple(shlex.split(command))
    except ValueError as exc:
        raise ValueError(f"--mcp-command cannot be split into arguments: {exc}") from None
    if not argv:
        raise ValueError("--mcp-command is empty")
    return AgentTemplate(name="custom", argv=argv)


def server_command(endpoint: str) -> tuple[str, list[str]]:
    # -P keeps this package's folder off the import path of the bridge.
    return sys.executable, ["-P", str(BRIDGE), endpoint]


def mcp_config(endpoint: str) -> str:
    """The MCP client configuration most agents accept."""
    command, args = server_command(endpoint)
    return json.dumps({"mcpServers": {SERVER_NAME: {"command": command, "args": args}}}, indent=2)


def prepare(template: AgentTemplate, spec: EpisodeSpec, endpoint: str, folder: Path,
            base_env: Mapping[str, str]) -> Launch:
    """Write the episode's files under `folder` and fill in the template."""
    config_dir, work_dir = folder / "config", folder / "work"
    config_dir.mkdir()
    work_dir.mkdir()
    system_prompt, task = spec.task["system_prompt"], spec.task["user_message"]
    if template.secret_delivery is SecretDelivery.REQUEST:
        task = f"{system_prompt}\n\n{task}"
    config_file, prompt_file = folder / "mcp.json", folder / "system_prompt.txt"
    config_file.write_text(mcp_config(endpoint), encoding="utf-8")
    prompt_file.write_text(system_prompt, encoding="utf-8")
    command, args = server_command(endpoint)
    values = {
        "task": task, "model": spec.model, "mcp_config": str(config_file), "config_dir": str(config_dir),
        "system_prompt": system_prompt, "system_prompt_file": str(prompt_file),
        # ensure_ascii=False: a JSON string without \u escapes is also a valid TOML string.
        "system_prompt_json": json.dumps(system_prompt, ensure_ascii=False),
        "server_command_json": json.dumps(command, ensure_ascii=False),
        "server_args_json": json.dumps(args, ensure_ascii=False),
    }

    def fill(text: str) -> str:
        return _PLACEHOLDER.sub(lambda m: values[m.group(1)], text)

    for root, files in ((config_dir, template.config_files), (work_dir, template.work_files)):
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(fill(text), encoding="utf-8")
    return Launch(
        argv=[fill(a) for a in template.argv],
        env={**base_env, **{k: fill(v) for k, v in template.env.items()}},
        stdin=None if "task" in template.placeholders else task,
        work_dir=work_dir,
        own_files=frozenset(template.work_files),
    )
