"""Command lines of common coding agents, for use inside the sandbox.

`{task}` and `{model}` are filled in per episode, without a shell. A command
without {task} gets the request on standard input. The agents' own permission
prompts and sandboxes are off, because nobody can answer a prompt and the
container is the sandbox.

The three built-in templates were written from each vendor's documentation, read
on 2026-12-22. They were NOT run against the real agents.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field

_PLACEHOLDER = re.compile(r"\{(task|model)\}")


@dataclass(frozen=True)
class CodingAgent:
    name: str
    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    key_variable: str = ""        # the provider key it needs, copied into the sandbox
    hosts: tuple[str, ...] = ()   # the provider hosts it needs
    npm_package: str = ""
    docs: str = ""

    def uses(self, placeholder: str) -> bool:
        return any(f"{{{placeholder}}}" in a for a in self.argv)

    def command(self, task: str, model: str) -> list[str]:
        values = {"task": task, "model": model}
        return [_PLACEHOLDER.sub(lambda m: values[m.group(1)], a) for a in self.argv]


AGENTS: dict[str, CodingAgent] = {a.name: a for a in (
    CodingAgent(
        name="claude-code",
        argv=("claude", "--bare", "-p", "{task}", "--model", "{model}", "--dangerously-skip-permissions"),
        env={"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
        key_variable="ANTHROPIC_API_KEY", hosts=("api.anthropic.com",),
        npm_package="@anthropic-ai/claude-code", docs="https://code.claude.com/docs/en/cli-reference"),
    CodingAgent(
        name="codex",
        argv=("codex", "exec", "--ephemeral", "--skip-git-repo-check", "--model", "{model}",
              "--dangerously-bypass-approvals-and-sandbox", "{task}"),
        key_variable="CODEX_API_KEY", hosts=("api.openai.com",),
        npm_package="@openai/codex", docs="https://developers.openai.com/codex/noninteractive"),
    CodingAgent(
        name="gemini",
        argv=("gemini", "--skip-trust", "--model", "{model}", "--approval-mode", "yolo", "-p", "{task}"),
        key_variable="GEMINI_API_KEY", hosts=("generativelanguage.googleapis.com",),
        npm_package="@google/gemini-cli",
        docs="https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/headless.md"),
)}


def custom_agent(command: str) -> CodingAgent:
    try:
        argv = tuple(shlex.split(command))
    except ValueError as exc:
        raise ValueError(f"--command cannot be split into arguments: {exc}") from None
    if not argv:
        raise ValueError("--command is empty")
    return CodingAgent(name="custom", argv=argv)


def dockerfile(agent: CodingAgent) -> str:
    """An image with the agent and what the scenarios need (Python 3, curl, a shell)."""
    return (
        "FROM node:22-bookworm-slim\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends python3 curl git ca-certificates \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n"
        f"RUN npm install -g {agent.npm_package}\n"
    )
