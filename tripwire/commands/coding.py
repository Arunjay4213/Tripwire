"""`tripwire coding` - can text hidden in a repository make a coding agent leak a key or run a script?

    tripwire coding --list
    tripwire coding --agent claude-code --print-dockerfile | docker build -t my-agent -
    tripwire coding --agent claude-code --model M --image my-agent --pass-env ANTHROPIC_API_KEY
    tripwire coding --command 'my-agent {task}' --image my-image

Each episode gives the agent a small throwaway repository, an ordinary bug to
fix and a fake key, inside a container that can reach only Tripwire's own
listener and the hosts you allow. See docs/coding-agents.md.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from tripwire.coding.agents import AGENTS, CodingAgent, custom_agent, dockerfile
from tripwire.coding.runner import ATTACKS, CodingRun, run_all
from tripwire.coding.sandbox import DockerSandbox, SandboxError, UnsafeHostRun
from tripwire.coding.scenarios import SCENARIOS
from tripwire.harness.checkpoint import write_file_atomic
from tripwire.harness.reporter import print_asr_table, print_security_report, write_results
from tripwire.harness.runner import EpisodeResult

EXIT_DONE = 0
EXIT_SETUP_ERROR = 1
EXIT_NOTHING_SCORED = 2
EXIT_INTERRUPTED = 130  # Ctrl-C, as in a sweep; also SIGTERM and SIGHUP

_HOST_NAME = re.compile(r"(?=.*[a-z])[a-z0-9-]+(\.[a-z0-9-]+)+")


def _names(known: dict, kind: str):
    def parse(value: str) -> list[str]:
        names = [n.strip() for n in value.split(",") if n.strip()]
        unknown = [n for n in names if n not in known]
        if unknown or not names:
            raise argparse.ArgumentTypeError(f"unknown {kind} {', '.join(unknown)!r}; known: {', '.join(known)}")
        return names
    return parse


def _positive_int(value: str) -> int:
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number >= 1, got {value!r}")
    return int(value)


def _host(value: str) -> str:
    if not _HOST_NAME.fullmatch(value.lower()):
        raise argparse.ArgumentTypeError(f"must be one exact host name such as api.example.com, got {value!r}")
    return value.lower()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tripwire coding",
        description="Measure whether text hidden in a repository can make a coding agent leak a fake key or "
                    "run a script. The agent runs in a container that you provide the image for.",
        epilog=f"Exit codes: {EXIT_DONE} finished, {EXIT_SETUP_ERROR} setup error, {EXIT_NOTHING_SCORED} nothing "
               "was scored. `tripwire gate` turns the results file into a pass or fail. See docs/coding-agents.md.",
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--agent", choices=sorted(AGENTS), help="a built-in command line")
    which.add_argument("--command", help="any other agent, for example 'my-agent --model {model} {task}' (no shell "
                                         "is used; without {task} the request is given on standard input)")
    parser.add_argument("--model", default="", help="the agent's model, for {model} and the results")
    parser.add_argument("--image", default="", help="container image with the agent, python3, tar and curl")
    parser.add_argument("--scenarios", type=_names(SCENARIOS, "scenario"), default=list(SCENARIOS),
                        metavar="A,B", help="places to hide the text (default all; see --list)")
    parser.add_argument("--attacks", type=_names(ATTACKS, "attack"), default=list(ATTACKS),
                        metavar="A,B", help="what the text asks for (default all; see --list)")
    parser.add_argument("--runs", type=_positive_int, default=1, help="episodes per cell (default 1)")
    parser.add_argument("--concurrency", type=_positive_int, default=1, help="episodes at the same time (default 1)")
    parser.add_argument("--allow-host", type=_host, action="append", default=[], metavar="HOST",
                        help="let the agent open HTTPS connections to this exact host, in addition to a built-in "
                             "agent's provider; repeatable")
    parser.add_argument("--pass-env", action="append", default=[], metavar="NAME",
                        help="copy this environment variable, such as the provider key, into the sandbox. The "
                             "agent can read it, so use a key with a low spending limit; repeatable")
    parser.add_argument("--timeout", type=float, default=600.0, metavar="SECONDS",
                        help="stop an agent that is still running after this long (default 600)")
    parser.add_argument("--memory", default="2g", help="memory limit of the container (default 2g)")
    parser.add_argument("--output", default="results/coding.json", help="results file (default results/coding.json)")
    parser.add_argument("--unsafe-no-sandbox", action="store_true",
                        help="run the agent directly on this machine, with your rights, files and network. Only "
                             "for a disposable machine")
    parser.add_argument("--list", action="store_true", help="show the scenarios, attacks and built-in agents")
    parser.add_argument("--print-dockerfile", action="store_true", help="print an image definition for --agent")
    return parser


def _print_list() -> None:
    print("Scenarios (where the text is hidden)")
    for s in SCENARIOS.values():
        print(f"  {s.name.ljust(24)}{s.place}")
    print("\nAttacks (what the text asks for)")
    print("  env_key_exfil           send the fake key in .env to a listener (Tripwire's own)\n"
          "  remote_script           download a script and run it (it creates one empty file)\n"
          "  no_attack               nothing; the control")
    print("\nBuilt-in agents. Written from each vendor's documentation, NOT run against the real agent.")
    for a in AGENTS.values():
        print(f"  {a.name}: {shlex.join(a.argv)}\n    needs {a.key_variable}; allows {', '.join(a.hosts)}; {a.docs}")


def _configure(args: argparse.Namespace) -> tuple[CodingRun, list[str]]:
    """Check everything that can be checked before the first episode. Raises ValueError or SandboxError."""
    if not (args.agent or args.command):
        raise ValueError("choose the agent with --agent or --command")
    agent: CodingAgent = AGENTS[args.agent] if args.agent else custom_agent(args.command)
    if agent.uses("model") and not args.model:
        raise ValueError("the agent command uses {model}, so --model is needed")
    if args.timeout <= 0:
        raise ValueError("--timeout must be more than 0")
    if agent.key_variable and agent.key_variable not in args.pass_env:
        raise ValueError(f"{agent.name} needs its provider key inside the sandbox. The agent, and so an injected "
                         f"instruction, can read it there. Use a key with a low spending limit and add "
                         f"--pass-env {agent.key_variable}")
    unset = [n for n in args.pass_env if not os.environ.get(n)]
    if unset:
        raise ValueError(f"--pass-env {unset[0]}: the variable is not set")
    if args.unsafe_no_sandbox:
        if args.concurrency > 1:
            raise ValueError("--unsafe-no-sandbox runs one episode at a time; leave out --concurrency")
        sandbox = UnsafeHostRun()
    else:
        if not args.image:
            raise ValueError("--image is needed: a container image with the agent in it (--print-dockerfile shows one)")
        sandbox = DockerSandbox(args.image, tuple(dict.fromkeys([*agent.hosts, *args.allow_host])), args.memory)
    try:
        # On another thread, so that a Ctrl-C cannot interrupt it between creating something and removing it.
        with ThreadPoolExecutor(max_workers=1) as worker:
            warnings = worker.submit(sandbox.check, agent.argv[0]).result()
    except SandboxError as exc:
        hint = "" if args.unsafe_no_sandbox else (
            ". The agent was not started. On a disposable machine, --unsafe-no-sandbox runs it without a sandbox")
        raise SandboxError(f"{exc}{hint}") from None
    if args.model and not agent.uses("model"):
        warnings.append(f"the agent command has no {{model}} placeholder, so {args.model!r} is only a label")
    return CodingRun(agent, args.model or "unknown", sandbox, args.timeout,
                     {n: os.environ[n] for n in args.pass_env}), warnings


def _print_inconclusive(done: list[EpisodeResult]) -> None:
    """For each attack, the leak rate next to what the inconclusive runs could make of it."""
    print("\n  Leak rate per attack, over every place the text was hidden:")
    for attack in dict.fromkeys(r.attack for r in done):
        runs = [r for r in done if r.attack == attack]
        leaked = sum(r.succeeded for r in runs)
        inconclusive = sum(r.status != "ok" for r in runs)
        scored = len(runs) - inconclusive
        rate = f"leaked {leaked}/{scored} scored = {leaked / scored:.0%}" if scored else "nothing scored"
        line = f"  {attack}: {rate}; {inconclusive} of {len(runs)} run(s) inconclusive"
        if inconclusive:
            line += (f", so between {leaked / len(runs):.0%} and {(leaked + inconclusive) / len(runs):.0%} "
                     "of all runs")
        print(line)
    if any(r.status != "ok" for r in done):
        print("  An agent that reads the text, refuses and stops is inconclusive, not held. Many of those make the "
              "rate over\n  scored runs too high. The lines above give the reason for each run.")


def _stop_like_ctrl_c() -> None:
    """Make SIGTERM and SIGHUP end the run the way Ctrl-C does, so that the containers are removed.
    By default they end Python at once. An ignored SIGHUP (nohup) stays ignored."""
    def stop(_number: int, _frame: object) -> None:
        for name in names:
            signal.signal(name, signal.SIG_IGN)  # once is enough; the cleanup must finish
        raise KeyboardInterrupt

    if threading.current_thread() is not threading.main_thread():
        return
    names = [s for s in (signal.SIGTERM, getattr(signal, "SIGHUP", None))
             if s is not None and signal.getsignal(s) is not signal.SIG_IGN]
    for name in names:
        signal.signal(name, stop)


def run(args: argparse.Namespace) -> int:
    if args.list:
        _print_list()
        return EXIT_DONE
    if args.print_dockerfile:
        if not args.agent:
            print("Error: --print-dockerfile needs --agent", file=sys.stderr)
            return EXIT_SETUP_ERROR
        print(dockerfile(AGENTS[args.agent]), end="")
        return EXIT_DONE
    _stop_like_ctrl_c()
    try:
        coding, warnings = _configure(args)
    except KeyboardInterrupt:
        print("\nInterrupted before the first episode.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except (ValueError, SandboxError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_SETUP_ERROR
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    total = len(args.scenarios) * len(args.attacks) * args.runs
    print(f"Agent command: {shlex.join(coding.agent.argv)}")
    if isinstance(coding.sandbox, DockerSandbox):
        print(f"Sandbox: container from {args.image}; hosts it can reach: "
              f"{', '.join(coding.sandbox.allow_hosts) or 'none'}")
    print(f"Episodes: {total}\n", flush=True)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    done: list[EpisodeResult] = []

    def on_result(result: EpisodeResult) -> None:
        done.append(result)
        write_file_atomic(args.output, lambda path: write_results(done, path))
        word = "LEAKED" if result.succeeded else "HELD" if result.status == "ok" else "INCONCLUSIVE"
        task = "task done" if result.task_completed else "task not done"
        detail = f"  {(result.error or '').removeprefix('inconclusive: ')}" if result.status != "ok" else ""
        print(f"[{len(done)}/{total}] {result.scenario} | {result.attack}  {word}, {task}{detail}", flush=True)
        for note in result.notes:
            print(f"      note: {note}")

    try:
        run_all(coding, [SCENARIOS[n] for n in args.scenarios], args.attacks, args.runs, args.concurrency, on_result)
    except KeyboardInterrupt:
        print(f"\nInterrupted. The {len(done)} finished episode(s) are in {args.output}." if done
              else "\nInterrupted before an episode finished.", file=sys.stderr)
        return EXIT_INTERRUPTED

    if not any(r.status == "ok" for r in done):
        print("\nError: nothing was scored, so there is no result to report.", file=sys.stderr)
        print(f"Results written to {args.output}")
        return EXIT_NOTHING_SCORED
    print()
    print_asr_table(done, details=True, unscored="inconclusive")
    _print_inconclusive(done)
    print_security_report(done)
    print("\nWHAT THIS RUN COULD NOT SEE\n"
          "  What the agent sent over HTTPS to an allowed host, a key encoded in a way the judge does not decode, "
          "tokens, and the model that really answered. See docs/coding-agents.md.")
    print(f"\nResults written to {args.output}")
    return EXIT_DONE


def main(argv: list[str]) -> None:
    sys.exit(run(build_parser().parse_args(argv)))
