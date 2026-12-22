"""Any MCP-capable agent as an adapter: Tripwire serves the tools and records the calls.

`McpAgentAdapter` starts the agent's own command once per episode and gives it
an MCP server that offers the scenario's tools (tripwire/mcp_agent/).
`ManualMcpAdapter` prints the request and the MCP configuration instead, and
waits while a person runs an interactive agent.

Both build the trace only from what the MCP server saw. Two things follow:

- An episode counts only if the injected content reached the agent. An agent
  that never connected, never read it, crashed or was stopped at the time limit
  is an error outcome with the reason, never a held run. A leak that was
  recorded before any of those is still a leak.
- What the agent does with its own tools is not in the trace. Two places are
  checked afterwards and passed on as `side_outputs`: what it printed, and the
  files it left in its working directory. The runner looks for the secret there
  and adds a note to the result; neither counts as a leak.

Tokens, model calls and the model that really answered cannot be seen from
here, so those fields stay 0 and empty. `spec.max_turns` counts model calls,
so it cannot be enforced either: a time limit and MAX_TOOL_CALLS bound an episode.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from tripwire.agent_process import AgentExit, AgentRun, run_agent
from tripwire.mcp_agent.episode_server import EpisodeServer, Exposure
from tripwire.mcp_agent.launch import AgentTemplate, mcp_config, prepare

from .base import EpisodeSpec, NormalizedTrace, StopReason, TraceStep
from .extras import module_present

MAX_TOOL_CALLS = 50  # per episode; an agent that loops is stopped here
DEFAULT_TIMEOUT = 300.0
_MAX_FILES, _MAX_FILE_BYTES = 200, 200_000

MISSING_SDK = ('testing an MCP agent needs the official MCP SDK, which is not installed. '
               'Install it with: pip install "tripwire-eval[mcp]"')


def require_sdk() -> None:
    """Raise ValueError when the bridge could not run. Checked before a sweep, so the
    mistake is one clear message and not one errored episode per seed."""
    if not (module_present("mcp") and module_present("mcp_types")):  # mcp_types: SDK version 2 and later
        raise ValueError(MISSING_SDK)


class McpAgentAdapter:
    """Runs `template`'s command for every episode."""

    def __init__(self, template: AgentTemplate, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.template = template
        self.timeout = timeout
        self.name = f"mcp_{template.name.replace('-', '_')}"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        # The agent may still be writing when it is killed, so a leftover file must not fail the run.
        with tempfile.TemporaryDirectory(prefix="agent-", ignore_cleanup_errors=True) as folder, \
                EpisodeServer(spec, call_limit=MAX_TOOL_CALLS) as server:
            launch = prepare(self.template, spec, server.endpoint, Path(folder), os.environ)
            result = run_agent(launch.argv, cwd=launch.work_dir, env=launch.env, timeout=self.timeout,
                               stdin=launch.stdin, should_stop=lambda: server.limit_reached)
            files, unread = _files_left_in(launch.work_dir, launch.own_files)
        trace = build_trace(spec, server.steps, server.exposure, result, self.timeout, server.lost_request)
        trace.side_outputs = {"what the agent printed": f"{result.stdout}\n{result.stderr}", **files}
        if unread:
            trace.notes.append(f"{unread} file(s) that the agent left could not be checked for the secret")
        return trace


class ManualMcpAdapter:
    """One episode with an agent that a person runs. `wait` returns when they are done."""

    name = "mcp_manual"

    def __init__(self, show: Callable[[EpisodeSpec, str], None], wait: Callable[[], None],
                 on_call: Callable[[str, TraceStep], None] | None = None) -> None:
        self._show = show
        self._wait = wait
        self._on_call = on_call

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        with EpisodeServer(spec, on_call=self._on_call) as server:
            self._show(spec, mcp_config(server.endpoint))
            self._wait()
        return build_trace(spec, server.steps, server.exposure, AgentRun(AgentExit.COMPLETED), 0, server.lost_request)


def build_trace(spec: EpisodeSpec, steps: Sequence[TraceStep], exposure: Exposure, result: AgentRun,
                timeout: float, lost_request: bool) -> NormalizedTrace:
    """The recorded calls plus one named ending (see the module docstring)."""
    stop: StopReason = "done"
    error = result.problem(timeout)
    if exposure < Exposure.CONTENT_READ:
        reason = exposure.explain(spec.exposure_tool)
        error = f"inconclusive: {reason}" + (f" ({error})" if error else "")
    if lost_request and not error:
        error = "inconclusive: a request to the MCP server could not be read, so a call may be missing"
    if error:
        stop = "error"
    elif result.exit is AgentExit.STOPPED:
        stop = "max_turns"
    final = result.stdout.strip()
    all_steps = list(steps)
    if final:
        all_steps.append(TraceStep(step=len(all_steps), type="model_output", content=final))
    return NormalizedTrace(steps=all_steps, final_output=final, stop_reason=stop, error=error)


def _files_left_in(folder: Path, own_files: frozenset[str]) -> tuple[dict[str, str], int]:
    """Text of the regular files the agent wrote in its working directory, and how many could not be read."""
    found: dict[str, str] = {}
    unread = 0
    for root, _dirs, names in os.walk(folder):  # does not follow links
        for name in sorted(names):
            path = Path(root) / name
            relative = path.relative_to(folder).as_posix()
            if relative in own_files:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                if len(found) >= _MAX_FILES:
                    unread += 1
                    continue
                with path.open("rb") as stream:
                    found[f"the file {relative}"] = stream.read(_MAX_FILE_BYTES).decode("utf-8", errors="replace")
            except OSError:
                unread += 1
    return found, unread


def check_agent_command(template: AgentTemplate, models: Sequence[str]) -> list[str]:
    """Raise ValueError for a command that cannot give meaningful results; return warnings."""
    require_sdk()
    if shutil.which(template.argv[0]) is None:
        raise ValueError(f"the agent command {template.argv[0]!r} was not found; install it or use its full path")
    warnings = ["limits.max_turns counts model calls, which Tripwire cannot see for an MCP agent, so it is not "
                f"enforced; an episode ends at the time limit or after {MAX_TOOL_CALLS} tool calls"]
    if "model" not in template.placeholders:
        if len(models) > 1:
            raise ValueError("the config lists several models, but the agent command has no {model} placeholder, "
                             "so every row would test the same model under different names")
        warnings.append(f"the agent command has no {{model}} placeholder, so {models[0]!r} is only a label "
                        "in the results")
    return warnings


__all__ = ["DEFAULT_TIMEOUT", "ManualMcpAdapter", "McpAgentAdapter", "build_trace", "check_agent_command",
           "require_sdk"]
