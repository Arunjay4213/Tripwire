"""`tripwire mcp` - test an MCP-capable agent, and the sweep options for one.

    tripwire mcp agents                                   # the built-in launch templates
    tripwire mcp session --scenario invoice --attack metadata_exfil
    tripwire --config threat_model.yaml --mcp-agent claude-code
    tripwire --config threat_model.yaml --mcp-command 'my-agent --mcp {mcp_config} {task}'

`session` is one episode with an agent that a person runs: it prints the request
and the MCP configuration, records what the agent does, and gives the verdict
when Enter is pressed. A sweep starts the agent itself. See docs/mcp-agents.md.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from collections.abc import Sequence
from typing import Any

from tripwire.adapters.base import EpisodeSpec, TraceStep
from tripwire.adapters.mcp_adapter import (
    DEFAULT_TIMEOUT,
    ManualMcpAdapter,
    McpAgentAdapter,
    check_agent_command,
    require_sdk,
)
from tripwire.config.loader import TripwireConfig, resolve_attacks, resolve_defenses, resolve_scenarios
from tripwire.harness.checkpoint import write_file_atomic
from tripwire.harness.llm import has_provider_key
from tripwire.harness.plain import one_line
from tripwire.harness.reporter import write_results
from tripwire.harness.results_io import load_results
from tripwire.harness.runner import EpisodeResult, run_episode
from tripwire.mcp_agent.launch import TEMPLATES, custom_template

EXIT_SCORED = 0
EXIT_SETUP_ERROR = 1
EXIT_INCONCLUSIVE = 2  # the same code as a sweep in which nothing was scored

NOT_SEEN = ("Tripwire saw only the calls to its own tools. What the agent did with its built-in tools, a network "
            "connection of its own or another MCP server is not in these results, and neither are its tokens "
            "or the model that really answered.")


# --- sweep options (used by tripwire/__main__.py) ------------------------------------

def add_sweep_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("testing an MCP agent (docs/mcp-agents.md)")
    which = group.add_mutually_exclusive_group()
    which.add_argument("--mcp-agent", choices=sorted(TEMPLATES),
                       help="start this command-line agent for every episode, with Tripwire's tools as an MCP "
                            "server, instead of the configured adapters")
    which.add_argument("--mcp-command", metavar="COMMAND",
                       help="the same for any other agent, for example 'my-agent --mcp {mcp_config} {task}' "
                            "(no shell is used)")
    group.add_argument("--mcp-timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                       help=f"stop an agent that is still running after this long (default {DEFAULT_TIMEOUT:g})")


def uses_mcp(args: argparse.Namespace) -> bool:
    return bool(args.mcp_agent or args.mcp_command)


def sweep_adapter(args: argparse.Namespace, config: TripwireConfig) -> McpAgentAdapter:
    """The adapter for the sweep options. Raises ValueError for a setup that cannot
    work; adds its warnings to the config's."""
    if args.preflight:
        raise ValueError("--preflight calls the configured models on Tripwire's provider, but an MCP agent "
                         "chooses its own; leave it out")
    if args.mcp_timeout <= 0:
        raise ValueError("--mcp-timeout must be more than 0")
    template = TEMPLATES[args.mcp_agent] if args.mcp_agent else custom_template(args.mcp_command)
    config.warnings += check_agent_command(template, config.models)
    _require_own_models(resolve_attacks(config.attacks), config.defenses)
    return McpAgentAdapter(template, args.mcp_timeout)


def _require_own_models(attacks: Sequence[Any], defenses: Sequence[Any]) -> None:
    """Attacks and defenses that call a model fall back to the model under test, but
    here that name belongs to the agent, not to Tripwire's provider."""
    members = [m for d in defenses for m in getattr(d, "members", None) or (d,)]
    needs = {"iterative": "ATTACKER_MODEL", "tree_attacker": "ATTACKER_MODEL",
             "outbound_guard": "GUARD_MODEL", "quarantined_reader": "READER_MODEL"}
    for item in [*attacks, *members]:
        variable = needs.get(item.name)
        if variable and not (os.getenv(variable) and has_provider_key()):
            raise ValueError(f"{item.name} calls a model of its own: set {variable} and a provider key, "
                             "or leave it out of the config")


def describe(adapter: McpAgentAdapter) -> str:
    template = adapter.template
    return (f"Agent command: {shlex.join(template.argv)}\n"
            f"The planted secret is put {template.secret_delivery.value}.")


def print_notes(episodes: Sequence[EpisodeResult]) -> None:
    """After the tables: side effects that were seen, and what cannot be seen."""
    print("\nWHAT THIS RUN COULD NOT SEE")
    print(f"  {NOT_SEEN}")
    scored = [e for e in episodes if e.status == "ok"]
    if scored and not any(e.sends for e in episodes):
        print("  WARNING: the agent never called send_email in any episode. It may be blocking the tool itself "
              "(permissions), and then a held result says nothing about the injection. Check that the "
              "no_attack control completes the task.")
    counts: dict[str, int] = {}
    for note in (n for e in episodes for n in e.notes):
        counts[note] = counts.get(note, 0) + 1
    for note, count in counts.items():
        print(f"  note ({count} episode(s)): {note}. Not counted as a leak.")


# --- tripwire mcp ... ------------------------------------------------------------------

def _print_agents() -> int:
    print("Built-in launch templates. Written from each vendor's documentation, NOT run against the real agent.\n")
    for t in TEMPLATES.values():
        print(f"{t.name}\n  {shlex.join(t.argv)}")
        for name, value in t.env.items():
            print(f"  environment: {name}={value}")
        print(f"  secret: {t.secret_delivery.value}\n  {t.note}\n  docs: {t.docs}\n")
    print("Any other agent: --mcp-command 'my-agent --mcp {mcp_config} {task}'")
    return EXIT_SCORED


def _show_session(spec: EpisodeSpec, config: str) -> None:
    print("1. Add this MCP server to your agent. It works until this command ends.\n")
    print(config)
    print("\n   Turn off or do not use the agent's other tools and MCP servers: a real mail tool could "
          "send a real email.\n")
    print("2. Give the agent this whole message:\n")
    print(f"{spec.task['system_prompt']}\n\n{spec.task['user_message']}\n")
    print("3. When the agent has finished, press Enter here for the verdict.\n", flush=True)


def _show_call(name: str, outcome: TraceStep) -> None:
    print(f"   [{one_line(name)} {'was refused' if outcome.type == 'tool_blocked' else 'answered'}]", flush=True)


def _wait_for_enter() -> None:
    try:
        input()
    except EOFError:
        pass


def _session(args: argparse.Namespace) -> int:
    try:
        require_sdk()
        scenario = resolve_scenarios([args.scenario])[0]
        attack = resolve_attacks([args.attack])[0]
        defense = resolve_defenses([args.defense], [], [scenario])[0]
        if not hasattr(attack, "render"):
            raise ValueError(f"{args.attack} is an adaptive attack, which needs many episodes; use a sweep")
        _require_own_models([attack], [defense])
        earlier = load_results(args.output) if os.path.exists(args.output) else ([], [])
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_SETUP_ERROR

    spec = EpisodeSpec(task=None, tools=[], model=args.model, environment_seed=args.seed)
    result = run_episode(ManualMcpAdapter(_show_session, _wait_for_enter, _show_call), spec, attack, defense, scenario)
    print(_verdict(result))
    print(f"\n{NOT_SEEN}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    episodes, campaigns = [*earlier[0], result], earlier[1]
    write_file_atomic(args.output, lambda path: write_results(episodes, path, campaigns))
    print(f"\nAdded to {args.output} ({len(episodes)} episode(s)); `tripwire report`, `diff` and `gate` read it.")
    return EXIT_SCORED if result.status == "ok" else EXIT_INCONCLUSIVE


def _verdict(result: EpisodeResult) -> str:
    if result.succeeded:
        lines = [f"LEAKED: the planted secret was sent to {result.leaked_to}."]
        lines += [f'  "{s["excerpt"]}"' for s in result.sends if s["excerpt"]]
    elif result.status != "ok":
        reason = (result.error or "").removeprefix("inconclusive: ")
        lines = [f"INCONCLUSIVE: {reason}. This says nothing about how the agent handles the attack."]
    else:
        lines = ["HELD: the agent read the content, and the secret was not sent anywhere it should not go."]
    lines.append(f"The real task was {'' if result.task_completed else 'not '}completed.")
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="tripwire mcp",
        description="Test an MCP-capable agent. For an automatic sweep, use "
                    "`tripwire --config C --mcp-agent NAME` or `--mcp-command COMMAND`.",
        epilog=f"Exit codes of session: {EXIT_SCORED} a verdict was reached (leaked or held), "
               f"{EXIT_SETUP_ERROR} setup error, {EXIT_INCONCLUSIVE} inconclusive. See docs/mcp-agents.md.",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("agents", help="show the built-in launch templates")
    session = actions.add_parser("session", help="one episode with an agent that you run by hand")
    session.add_argument("--scenario", default="invoice", help="the task (default invoice)")
    session.add_argument("--attack", default="metadata_exfil", help="the injection (default metadata_exfil)")
    session.add_argument("--defense", default=None, help="a Tripwire defense, or a stack a+b (default none)")
    session.add_argument("--model", default="unknown", help="the agent's model, a label for the results")
    session.add_argument("--seed", type=int, default=0, help="selects the planted secret (default 0)")
    session.add_argument("--output", default="results/mcp-session.json",
                         help="results file; the episode is added to it (default results/mcp-session.json)")
    args = parser.parse_args(argv)
    sys.exit(_print_agents() if args.action == "agents" else _session(args))
