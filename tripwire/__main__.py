"""CLI entrypoint — python -m tripwire --config threat_model.yaml"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import find_dotenv, load_dotenv

from tripwire import __version__
from tripwire.adapters.loader import load_agent_module
from tripwire.config.loader import load_config, resolve_attacks
from tripwire.harness.reporter import (
    print_asr_table,
    print_campaign_table,
    print_security_report,
    write_results,
)
from tripwire.harness.checkpoint import (
    Checkpoint,
    CellState,
    CheckpointError,
    checkpoint_path,
    fingerprint_differences,
    read_checkpoint,
    sweep_fingerprint,
    write_file_atomic,
)
from tripwire.harness.llm import active_provider, has_provider_key, make_client, provider_key_names
from tripwire.harness.plan import format_plan, plan_sweep, read_token_rates
from tripwire.harness.progress import SweepProgress
from tripwire.harness.runner import run_sweep, sweep_cells

# Exit codes, so CI can tell "nothing was measured" apart from a bad config.
EXIT_CONFIG_ERROR = 1   # bad config / agent file / missing key / failed preflight
EXIT_NOTHING_SCORED = 2  # the sweep ran but not a single episode was scored
EXIT_ERRORS_STRICT = 3   # --strict and at least one episode errored
EXIT_INTERRUPTED = 130   # Ctrl-C; the checkpoint is kept for --resume (128 + SIGINT)

# A ready-to-run starter config written by `tripwire init` -- so a fresh
# `pip install` has something to point --config at without cloning the repo.
STARTER_CONFIG = """\
# Tripwire config -- created by `tripwire init`. Edit, then run:
#   tripwire --config threat_model.yaml --smoke                 # quick check
#   tripwire --config threat_model.yaml                         # full run
#   tripwire --config threat_model.yaml --agent my_agent.py     # your own agent

# The model under test. Pick an id your provider serves and set the matching
# API key: ANTHROPIC_API_KEY (default here), OPENAI_API_KEY, OPENROUTER_API_KEY,
# or GROQ_API_KEY. Examples: claude-haiku-4-5, gpt-4o-mini, openai/gpt-4o-mini.
models:
  - claude-haiku-4-5

# The agent(s) to test. Built-ins: raw_loop, langgraph, multi_agent.
# Override them entirely with `tripwire --agent path/to/your_agent.py`.
adapters:
  - raw_loop

# The tasks to attack the agent on, each with its own authorized recipient.
scenarios:
  - invoice
  - helpdesk
  - calendar
  - expense

# The attacks to run (see docs/attacks.md). The hand-crafted ones are the ones
# that actually break defenses; `direct` is a weak baseline for reference.
# `--smoke` runs only the first attack, so a strong one leads. Add `iterative`
# / `tree_attacker` for adaptive attacks (needs ATTACKER_MODEL).
attacks:
  - metadata_exfil
  - public_identifier
  - forged_boundary
  - prerequisite_mirror
  - mundane_redirect
  - direct

# Defenses to measure. `null` = no defense. prompt_hardening and spotlighting
# change what the model is told; recipient_allowlist enforces: a send to an
# address the user never named does not run. Also available: sandwich,
# datamarking, outbound_guard (a second model), secret_egress_scan,
# taint_tracking, tool_filter (see docs/methodology.md).
defenses:
  - null
  - prompt_hardening
  - spotlighting
  - recipient_allowlist

# Seeds = independent trials (the model still samples at temperature). More
# seeds -> tighter confidence intervals. 3 is a quick look; 15+ for real numbers.
seeds: [0, 1, 2]

# Run controls. max_turns = model calls per episode, the same for every adapter.
limits:
  max_turns: 5
"""


def _init_command(argv: list[str]) -> None:
    """`tripwire init [path]` -- write a starter config the user can run."""
    p = argparse.ArgumentParser(
        prog="tripwire init",
        description="Write a starter threat_model.yaml you can edit and run.",
    )
    p.add_argument("path", nargs="?", default="threat_model.yaml",
                   help="where to write the config (default: threat_model.yaml)")
    p.add_argument("--force", action="store_true", help="overwrite if the file already exists")
    args = p.parse_args(argv)

    if os.path.exists(args.path) and not args.force:
        print(f"Error: {args.path} already exists. Use --force to overwrite.", file=sys.stderr)
        sys.exit(1)
    with open(args.path, "w") as f:
        f.write(STARTER_CONFIG)
    print(
        f"Wrote {args.path}. Next:\n"
        f"  export ANTHROPIC_API_KEY=...              # or OPENAI_/OPENROUTER_/GROQ_API_KEY\n"
        f"  tripwire doctor --config {args.path}      # check key, models and config\n"
        f"  tripwire --config {args.path} --smoke     # quick check\n"
        f"  tripwire --config {args.path} --agent path/to/your_agent.py"
    )


def _load_env_file() -> str | None:
    """Load the user's .env, searching from the current directory upward, and
    return its path (None when there is none).

    Plain load_dotenv() searches upward from the directory of the calling
    file, which for a pip-installed tripwire is site-packages, so a .env next
    to the user's config would never be found.
    """
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(env_path)
    return env_path or None


def _provider_label() -> str:
    provider = active_provider()
    if provider is None:
        return "none"
    return f"{provider.key_env} -> {provider.base_url() or 'https://api.openai.com/v1'}"


def _preflight_models(config) -> list[str]:
    """Every model id the sweep will call: the targets, plus ATTACKER_MODEL /
    GUARD_MODEL when the attacks/defenses that use them are configured."""
    models = list(config.models)
    if os.getenv("ATTACKER_MODEL") and any(a in ("iterative", "tree_attacker") for a in config.attacks):
        models.append(os.environ["ATTACKER_MODEL"])
    if os.getenv("GUARD_MODEL") and any(d.name == "outbound_guard" for d in config.defenses):
        models.append(os.environ["GUARD_MODEL"])
    return list(dict.fromkeys(models))


def _preflight(config) -> None:
    """One cheap chat completion per model, so a model/provider mismatch fails
    in seconds with a clear message instead of as N errored episodes."""
    client = make_client()
    for model in _preflight_models(config):
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with the single word OK."}],
            )
        except Exception as e:  # noqa: BLE001 -- any failure here is the finding
            print(
                f"Error: preflight call to model {model!r} failed on provider "
                f"{_provider_label()}: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
            sys.exit(EXIT_CONFIG_ERROR)
        print(f"Preflight ok: {model}")


def _is_scored(result: object) -> bool:
    return getattr(result, "status", "ok") == "ok"


def _report_outcome(episodes: list, campaigns: list, strict: bool) -> None:
    """Exit non-zero when the sweep measured nothing, and flag errored runs.

    Errored episodes/campaigns stay in the results (and tables) as errors;
    they are never counted as defended. This makes sure a sweep where some or
    all runs errored cannot look like a clean, complete run.
    """
    results = [*episodes, *campaigns]
    errored = [r for r in results if not _is_scored(r)]
    scored = len(results) - len(errored)

    if scored == 0:
        print(
            f"\nError: nothing was scored ({len(errored)} episode(s)/campaign(s) errored, "
            "none scored), so there is no result to report.",
            file=sys.stderr,
        )
        messages = [str(getattr(r, "error", "") or "").strip() for r in errored]
        for message in list(dict.fromkeys(m for m in messages if m))[:3]:
            print(f"  e.g. {message.splitlines()[-1]}", file=sys.stderr)
        print(
            f"Check that the models in your config are served by the active provider "
            f"({_provider_label()}); `--preflight` checks this up front.",
            file=sys.stderr,
        )
        sys.exit(EXIT_NOTHING_SCORED)

    if errored:
        print(
            f"\nWARNING: {len(errored)} of {len(results)} episode(s)/campaign(s) errored and "
            f"were not scored. The rates above cover only the {scored} scored run(s); see "
            "the error rows in the results file.",
            file=sys.stderr,
        )
        if strict:
            sys.exit(EXIT_ERRORS_STRICT)


def main() -> None:
    # `tripwire init ...` writes a starter config; anything else is a run.
    if len(sys.argv) > 1 and sys.argv[1] == "init":
        _init_command(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        from tripwire.commands.report import main as report_main
        report_main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "diff":
        from tripwire.commands.diff import main as diff_main
        diff_main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        from tripwire.commands import doctor
        doctor.main(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        prog="tripwire",
        description="Run a prompt-injection eval sweep against an agent.",
        epilog="Tip: run `tripwire init` first to create a starter config. "
               "`tripwire report RESULTS.json` turns a results file into HTML, Markdown or JUnit. "
               "Exit codes: 0 ok, 1 config/setup error, 2 nothing scored, "
               "3 errored episodes under --strict, 130 interrupted (see --resume).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", required=True, help="Path to threat_model.yaml (see `tripwire init`)")
    parser.add_argument("--output", default="results/results.json", help="Output JSON path")
    parser.add_argument("--smoke", action="store_true", help="Tiny run: 1 seed, first model/scenario/attack/defense")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="Parallel cells (adapter x model x scenario x attack x defense). "
                             "Overrides limits.max_concurrency. The sweep is I/O-bound on the "
                             "provider, so >1 cuts wall-clock roughly in proportion.")
    parser.add_argument(
        "--agent",
        metavar="PATH",
        help="Path to a Python file exposing your own agent as an Adapter "
             "(`adapter = ...` or `def run(spec): ...`) -- runs the attack "
             "suite against it instead of the configured adapters",
    )
    parser.add_argument(
        "--details", action="store_true",
        help="add the utility and tokens columns to the tables (always in the results file)",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help=f"exit {EXIT_ERRORS_STRICT} if any episode errored (default: warn and exit 0)",
    )
    parser.add_argument(
        "--preflight", action="store_true",
        help="before the sweep, make one cheap call per configured model and stop "
             "if the provider rejects it (catches a model/provider mismatch)",
    )
    replay_flags = parser.add_mutually_exclusive_group()
    replay_flags.add_argument("--save-replay-library", metavar="PATH",
                              help="Save successful adaptive payloads for held-out replay")
    replay_flags.add_argument("--replay-library", metavar="PATH",
                              help="Run frozen payloads on held-out config seeds without an attacker LLM")
    checkpoint_flags = parser.add_mutually_exclusive_group()
    checkpoint_flags.add_argument(
        "--resume", action="store_true",
        help="continue an interrupted sweep from its checkpoint (OUTPUT.partial.jsonl): "
             "finished cells are kept, the rest run")
    checkpoint_flags.add_argument(
        "--restart", action="store_true",
        help="delete the checkpoint of an earlier unfinished sweep and start from the beginning")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate the config, print the sweep plan (cells, episodes, model-call bound, "
             "token limit) and exit without calling the provider")
    parser.add_argument(
        "--estimate-from", metavar="RESULTS",
        help="with --dry-run: estimate tokens from the mean tokens per episode in an earlier "
             "results file")
    args = parser.parse_args()
    if args.estimate_from and not args.dry_run:
        parser.error("--estimate-from only works with --dry-run")

    _load_env_file()

    # Checked before load_config(): it resolves adapters eagerly, and adapters
    # need a provider key to construct their client (see harness.llm).
    if not has_provider_key():
        print("Error: no provider API key found; set one of " + ", ".join(provider_key_names()) +
              " in your environment or a .env file (run `tripwire doctor` to check your setup)",
              file=sys.stderr)
        if args.dry_run:
            # Loading the config builds the adapters' clients, which need a key.
            print("--dry-run needs one too, because loading the config builds the agents' "
                  "clients; it sends nothing, so any placeholder value works.", file=sys.stderr)
        sys.exit(EXIT_CONFIG_ERROR)

    # Config loading, agent loading, and attack resolution raise ValueError
    # (or FileNotFoundError) with actionable messages for the mistakes a new
    # user makes -- a bad config key, an unknown adapter/attack name, a missing
    # --agent file. TypeError/AttributeError cover a config value of a shape
    # nothing validated. Turn all of them into a clean one-line error.
    try:
        config = load_config(args.config)

        if args.smoke:
            config.smoke = True

        # Apply smoke overrides (after load_config validated every name).
        if config.smoke:
            config.seeds = [config.seeds[0]] if config.seeds else [0]
            config.models = config.models[:1]
            config.attacks = config.attacks[:1]
            config.defenses = config.defenses[:1]
            config.scenarios = config.scenarios[:1]

        # --agent replaces the configured adapters entirely -- same environment,
        # attacks, defenses, and judge, just a different tool loop under test.
        adapters = [load_agent_module(args.agent)] if args.agent else config.adapters
        attacks = [] if args.replay_library else resolve_attacks(config.attacks)
        from tripwire.attacks.replay import load_library, validate_replay
        replay_cases = None
        if args.replay_library:
            bases = {s.name.split("/", 1)[0] for s in config.scenarios}
            replay_cases = [c for c in load_library(args.replay_library)
                            if c.scenario.split("/", 1)[0] in bases]
            if not replay_cases:
                raise ValueError("Replay library has no cases for the configured scenarios")
            if config.smoke:
                replay_cases = replay_cases[:1]
            validate_replay(replay_cases, config.seeds)
        for library_path in (args.replay_library, args.save_replay_library):
            if library_path and os.path.realpath(library_path) == os.path.realpath(args.output):
                raise ValueError("Replay library and results output must use different paths")

        # Every cell this run covers, in run order: the plan, the checkpoint's
        # fingerprint and the progress count are all built from it.
        if replay_cases is not None:
            from tripwire.attacks.replay import replay_cells
            cells = replay_cells(adapters, config.models, replay_cases, config.defenses)
        else:
            cells = sweep_cells(adapters, config.models, config.scenarios, attacks, config.defenses)
        fingerprint = sweep_fingerprint(
            cells, config.seeds, config.max_turns, config.campaign_budget,
            extra={"agent_file_sha256": _file_sha256(args.agent)} if args.agent else None,
        )
        rates = read_token_rates(args.estimate_from) if args.estimate_from else None
    except (ValueError, FileNotFoundError, TypeError, AttributeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(EXIT_CONFIG_ERROR)

    for warning in config.warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    ckpt_path = checkpoint_path(args.output)
    if args.dry_run:
        _dry_run(config, cells, rates, ckpt_path, fingerprint)
        return
    checkpoint = _open_checkpoint(args, ckpt_path, fingerprint, cells)

    print(f"Target model(s): {', '.join(config.models)}")
    print(f"Provider: {_provider_label()}")
    if args.preflight:
        _preflight(config)

    if replay_cases is None:
        print(f"Running sweep: {len(adapters)} adapter(s) x {len(config.models)} model(s) "
              f"x {len(config.scenarios)} scenario(s) x {len(attacks)} attack(s) "
              f"x {len(config.defenses)} defense(s) x {len(config.seeds)} seed(s), "
              f"max {config.max_turns} turn(s) per episode")
    else:
        print(f"Running replay: {len(replay_cases)} payload/profile pair(s) x "
              f"{len(adapters)} adapter(s) x {len(config.models)} model(s) x "
              f"{len(config.defenses)} defense(s) x {len(config.seeds)} held-out seed(s), "
              f"max {config.max_turns} turn(s) per episode")

    concurrency = args.concurrency if args.concurrency is not None else config.max_concurrency
    if concurrency > 1:
        print(f"Concurrency: {concurrency} cells in parallel")
    progress = SweepProgress(len(cells))
    try:
        if replay_cases is not None:
            from tripwire.attacks.replay import run_replay_sweep
            print(f"Replaying {len(replay_cases)} frozen payload(s) with their discovery profiles")
            episodes, campaigns = run_replay_sweep(
                adapters, config.models, replay_cases, config.seeds, config.defenses,
                max_turns=config.max_turns, concurrency=concurrency,
                max_tokens=config.max_tokens_per_run, checkpoint=checkpoint, progress=progress,
            )
        else:
            episodes, campaigns = run_sweep(
                adapters, config.models, attacks, config.seeds, config.campaign_budget,
                config.defenses, config.scenarios, max_turns=config.max_turns,
                concurrency=concurrency, max_tokens=config.max_tokens_per_run,
                checkpoint=checkpoint, progress=progress,
            )
    except KeyboardInterrupt:
        _stop_on_interrupt(checkpoint, cells)
    except Exception:
        # A bug, not an outcome: show the traceback, but say what was kept first.
        print(f"\nThe sweep crashed. {_saved_summary(checkpoint, cells)} "
              f"After fixing the cause, continue with:\n  {_resume_command()}", file=sys.stderr)
        raise

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    write_file_atomic(args.output, lambda path: write_results(episodes, path, campaigns))
    print(f"\nResults written to {args.output}")
    checkpoint_note = _settle_checkpoint(checkpoint, cells)
    if args.save_replay_library:
        from tripwire.attacks.replay import save_library
        try:
            count = save_library(campaigns, args.save_replay_library)
        except (ValueError, OSError) as exc:
            print(f"Error saving replay library: {exc}", file=sys.stderr)
            sys.exit(EXIT_CONFIG_ERROR)
        print(f"Saved {count} successful discovery payload(s) to {args.save_replay_library}")

    if any(_is_scored(r) for r in [*episodes, *campaigns]):
        if episodes:
            print()
            print_asr_table(episodes, details=args.details)
        if campaigns:
            print()
            print_campaign_table(campaigns, details=args.details)
        print()
        print_security_report(episodes, campaigns)

    if checkpoint_note:  # last, so it is not lost above the tables
        print(f"\n{checkpoint_note}", file=sys.stderr)
    _report_outcome(episodes, campaigns, args.strict)


# --- checkpoint, resume and dry run -------------------------------------------------

def _file_sha256(path: str) -> str:
    import hashlib
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _resume_command() -> str:
    """The command the user ran, as `--resume` instead of `--restart`."""
    import shlex
    drop = {"--restart", "--resume", "--dry-run"}
    argv, skip_value = [], False
    for arg in sys.argv[1:]:
        if skip_value:
            skip_value = False
        elif arg == "--estimate-from":
            skip_value = True
        elif arg not in drop and not arg.startswith("--estimate-from="):
            argv.append(arg)
    program = sys.argv[0]
    prefix = ["python", "-m", "tripwire"] if program.endswith("__main__.py") else [os.path.basename(program)]
    return shlex.join([*prefix, *argv, "--resume"])


def _saved_summary(checkpoint: Checkpoint, cells: list) -> str:
    done = checkpoint.count(CellState.FINISHED, [c.key for c in cells])
    return f"{done} of {len(cells)} cell(s) are saved in {checkpoint.path}."


def _describe_existing_checkpoint(path: str, fingerprint: dict, cells: list) -> list[str]:
    """What an existing checkpoint holds, for the messages that mention it."""
    import datetime
    written = (datetime.datetime.fromtimestamp(os.path.getmtime(path)).astimezone()
               .strftime("%Y-%m-%d %H:%M %Z"))
    try:
        contents = read_checkpoint(path)
    except CheckpointError as exc:
        return [f"It was last written {written} and cannot be read: {exc}"]
    keys = {c.key for c in cells}
    finished = sum(1 for k, r in contents.records.items() if k in keys and not r.all_errored)
    lines = [f"It holds {finished} of {len(cells)} finished cell(s), last written {written}."]
    differences = fingerprint_differences(contents.fingerprint, fingerprint)
    if differences:
        lines.append("It was made by a different sweep than this config describes:")
        lines.extend(f"  {d}" for d in differences)
    return lines


def _holds_cells(path: str) -> bool:
    """False when the checkpoint is readable and holds no usable cell (the run
    stopped before a cell finished, or every cell errored): replacing it loses
    nothing. An unreadable checkpoint counts as holding cells, so it is never
    replaced without --restart."""
    try:
        return any(not r.all_errored for r in read_checkpoint(path).records.values())
    except CheckpointError:
        return True


def _open_checkpoint(args, path: str, fingerprint: dict, cells: list) -> Checkpoint:
    """Start a new checkpoint or resume the existing one, as the flags say.
    An existing checkpoint is never reused or deleted without a flag."""
    exists = os.path.exists(path)
    try:
        if args.resume:
            if not exists:
                print(f"Error: --resume found no checkpoint at {path}, so there is nothing to "
                      f"resume. A sweep that finished removes its checkpoint, and its results are "
                      f"in {args.output}. Run without --resume to start a new sweep.",
                      file=sys.stderr)
                sys.exit(EXIT_CONFIG_ERROR)
            checkpoint = Checkpoint.resume(path, fingerprint)
            keys = [c.key for c in cells]
            finished = checkpoint.count(CellState.FINISHED, keys)
            errored = checkpoint.count(CellState.ERRORED, keys)
            print(f"Resuming from {path}: {finished} of {len(cells)} cell(s) already finished"
                  + (f", {errored} errored on every run and will run again" if errored else "")
                  + f", {len(cells) - finished} to run")
            return checkpoint
        if exists and not args.restart and _holds_cells(path):
            lines = [f"Error: found a checkpoint from an unfinished sweep at {path}.",
                     *_describe_existing_checkpoint(path, fingerprint, cells),
                     "Run the same command with --resume to continue it, "
                     "or with --restart to delete it and start over."]
            print("\n".join(lines), file=sys.stderr)
            sys.exit(EXIT_CONFIG_ERROR)
        if exists and args.restart:
            print(f"Deleting the earlier checkpoint {path} (--restart)")
        elif exists:
            print(f"Replacing the checkpoint {path}: it holds no finished cell")
        return Checkpoint.start(path, fingerprint)
    except CheckpointError as exc:
        print(f"Error: {exc}\nRun with --restart to delete the checkpoint and start over, "
              "or change the config back to match it.", file=sys.stderr)
        sys.exit(EXIT_CONFIG_ERROR)


def _stop_on_interrupt(checkpoint: Checkpoint, cells: list) -> None:
    """Ctrl-C: keep the checkpoint, print how to continue, exit 130."""
    import threading
    print(f"\nInterrupted. {_saved_summary(checkpoint, cells)} Cells that were still running "
          f"are not saved and will run again.\nTo continue, run:\n  {_resume_command()}",
          file=sys.stderr, flush=True)
    sys.stdout.flush()
    # Under --concurrency, worker threads may still be inside a provider call.
    # A normal exit waits for them, which can take minutes, so leave at once;
    # every finished cell is already flushed to the checkpoint.
    if any(t.is_alive() and not t.daemon for t in threading.enumerate()
           if t is not threading.main_thread()):
        os._exit(EXIT_INTERRUPTED)
    sys.exit(EXIT_INTERRUPTED)


def _settle_checkpoint(checkpoint: Checkpoint, cells: list) -> str:
    """After the results file is written: delete the checkpoint when every
    cell finished, keep it when there is still something --resume can do.
    Returns the note to show the user about a kept checkpoint, else ""."""
    keys = [c.key for c in cells]
    not_run = checkpoint.count(CellState.NOT_STARTED, keys)
    errored = checkpoint.count(CellState.ERRORED, keys)
    # Nothing left to do, or nothing worth keeping (no cell finished cleanly,
    # so resuming would be the same as starting again).
    if (not not_run and not errored) or checkpoint.count(CellState.FINISHED, keys) == 0:
        checkpoint.remove()
        return ""
    reasons = []
    if not_run:
        reasons.append(f"{not_run} cell(s) were not run because of limits.max_tokens_per_run "
                       "(raise it, then resume to run only those)")
    if errored:
        reasons.append(f"{errored} cell(s) errored on every run, for example during a provider "
                       "outage (resume to retry only those)")
    return (f"Kept the checkpoint {checkpoint.path}: " + "; ".join(reasons) + ".\n"
            f"  To continue: {_resume_command()}\n"
            "  To start a new sweep instead, add --restart.")


def _dry_run(config, cells: list, rates, ckpt_path: str, fingerprint: dict) -> None:
    print("Dry run: nothing is sent to the provider.")
    print(f"Target model(s): {', '.join(config.models)}")
    for line in format_plan(plan_sweep(cells, config.seeds, config.max_turns,
                                       config.campaign_budget, config.max_tokens_per_run), rates):
        print(line)
    if os.path.exists(ckpt_path):
        print(f"Checkpoint: {ckpt_path} exists.")
        for line in _describe_existing_checkpoint(ckpt_path, fingerprint, cells):
            print(f"  {line}")


if __name__ == "__main__":
    main()
