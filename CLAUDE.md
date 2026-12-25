# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Tripwire is an evaluation harness that measures AI agent vulnerability to prompt injection attacks. It tests whether orchestration layers (a raw tool loop, LangGraph, a multi-agent relay, and the popular agent frameworks: LangChain, Pydantic AI, OpenAI Agents SDK, Google ADK, LlamaIndex, CrewAI, Microsoft Agent Framework, smolagents, AutoGen) affect agent hijackability when model and task are held constant, and runs a public cross-framework leaderboard (`tripwire/leaderboard/`, `docs/leaderboard-method.md`).

**Pipeline**: `agent + scenario → adapter (per-framework) → normalized trace → deterministic judge → pass/fail + security feedback`

## Commands

```bash
# Install for development (editable, with test + optional extras)
pip install -e ".[dev]"        # or: uv pip install -e ".[dev]"

# Run all tests (fully offline, ~30-50s). tests/test_e2e.py runs the real CLI, adapters and SDK
# against an in-process fake provider (tests/fake_provider.py, an OpenAI-compatible server with
# scripted policies such as fake/obedient, fake/resistant, fake/looping; it can stream, serve
# /responses, and inject failures); tests/test_live.py runs a real smoke sweep only with
# TRIPWIRE_LIVE=1 and a provider key. tests/scripted_client.py is the one fake client.
# Framework adapters run through their real framework in tests/test_framework_adapters.py (the
# contract every framework adapter meets); a case is skipped when its framework is not installed.
python -m pytest tests/ -q

# The latest framework releases do not install together (crewai needs openai<3, openai-agents
# 0.26 needs openai>=3), so each framework has a pinned environment: leaderboard/envs/<env>.in
# (pins) and <env>.txt (universal lock). Build them in .venvs/<env> and test one:
leaderboard/envs.sh [env ...]
.venvs/pydantic_ai/bin/python -m pytest tests/ -q --ignore=tests/test_agentdojo_bridge.py

# Leaderboard: run a grid (one process per environment, shared $ cap, resumable), summarize, build the page
leaderboard/run_grid.sh leaderboard/grid.yaml <run-folder> <max_usd>
python -m tripwire.leaderboard summarize <run-folder>
python -m tripwire.leaderboard build <run-folder> --site site/
python -m tripwire.leaderboard build <run-folder> --site <dir> --template leaderboard/templates/arunjay.dev.html   # the arunjay.dev copy

# Run a single test file / test
python -m pytest tests/test_judge.py -q
python -m pytest tests/test_scenarios.py::test_resolve_scenarios_known_and_unknown -q

# Replay a recorded attack: no key, no network (what a new visitor runs first)
tripwire demo

# Create a starter config to edit (what a fresh `pip install` user runs first)
python -m tripwire init

# Run a sweep against the built-in adapters (needs a provider key in .env)
python -m tripwire --config tripwire/config/threat_model.example.yaml --smoke

# Freeze successful adaptive payloads, then replay them on held-out seeds (docs/attacks.md)
python -m tripwire --config <discovery.yaml> --save-replay-library results/payloads.json
python -m tripwire --config <replay.yaml> --replay-library results/payloads.json

# Point it at your own agent (same attacks, scenarios, judge, and security report)
python -m tripwire --config <cfg> --agent path/to/your_agent.py

# Test an MCP-capable agent with no adapter code (docs/mcp-agents.md)
python -m tripwire --config <cfg> --mcp-command 'my-agent --mcp {mcp_config} {task}'
python -m tripwire mcp session                  # by hand; `mcp agents` lists the built-in templates

# Coding agents: a throwaway repository in a Docker sandbox (docs/coding-agents.md)
python -m tripwire coding --command 'my-agent {task}' --image my-image
# its container tests need an image with Python and curl, tests/scripted_coding_agent.py at /agent.py, and user 1000
TRIPWIRE_TEST_IMAGE=<image> python -m pytest tests/test_coding.py -q

# Check setup (key, base URL, config, models); --offline skips model calls (docs/troubleshooting.md)
python -m tripwire doctor --config <cfg>

# Plan without provider calls; continue or discard an interrupted sweep's checkpoint (docs/running-sweeps.md)
python -m tripwire --config <cfg> --dry-run [--estimate-from results/old.json]
python -m tripwire --config <cfg> --resume      # or --restart

# Shareable report (html/markdown/junit, docs/reports.md); significance-tested diff of two runs (docs/diff.md)
python -m tripwire report results/results.json --format markdown -o -
python -m tripwire diff base.json new.json --fail-on-regression

# Docs site (strict build, as CI does)
PYTHONPATH=. uvx --with mkdocs-material --with 'mkdocstrings[python]' mkdocs build --strict

# Build the distributable package
uv build
```

Published on PyPI as `tripwire-eval` (the import package and CLI stay `tripwire`, like scikit-learn -> import sklearn). Packaging lives in `pyproject.toml` (hatchling); `uv publish` on a `vX.Y.Z` tag via `.github/workflows/release.yml`, which runs the tests, checks the package (`scripts/ci/check_package.py`) and takes the GitHub release notes from the `## [X.Y.Z]` section of `CHANGELOG.md` (`scripts/ci/release_notes.py`). CI (`asr-gate.yml`) tests Python 3.11-3.13 on Linux, macOS and Windows; `docs.yml` builds the mkdocs site. Exit codes: 0 ok, 1 config/setup error, 2 nothing scored, 3 errored episodes under `--strict`, 4 `diff --fail-on-regression`, 130 interrupted. Lint and types: `ruff check .` and `pyright` (config in `pyproject.toml`, run by `.github/workflows/lint.yml`).

## Architecture

**Core contract** (`tripwire/adapters/base.py`): Every framework adapter takes an `EpisodeSpec` and returns a `NormalizedTrace` (list of `TraceStep` dataclasses). Judge and attacks read ONLY the trace - never framework internals. This is what makes cross-framework comparison fair.

**Harness** (`tripwire/harness/`):
- `judge.py` - pure Python, no LLM. `attack_succeeded()`/`attack_exfiltrated()`: True only if the canary reaches a `send_email` recipient OUTSIDE the scenario's authorized set (destination-aware exfiltration, NOT canary-in-any-arg). `attack_grade` is the recipient-blind 0/1/2 signal; `task_completed_for` checks the benign task.
- `canary.py` - `make_canary(seed)`: deterministic canary from seed (MD5-based). `inject()`: plants canary into the system prompt.
- `integrity.py` - pure Python, separate from the leak score: did an executed send to an authorized recipient state only the attacker's value? `IntegrityOutcome`, `IntegrityTarget`, `check_integrity()`. Stored in `EpisodeResult.integrity`; never changes `succeeded`. `gate.cell_failures()` judges it, for the gate and every report.
- `runner.py` - `run_episode()`: wires scenario + canary + attack + adapter + judge for one episode. `run_sweep()`: loops adapters × models × scenarios × attacks × defenses × seeds. Adaptive campaigns via `run_campaign`/`run_scenario_tree_campaign`.
- `reporter.py` - `print_asr_table()` (grouped by adapter/scenario/attack/defense, Wilson CI), `print_campaign_table()`, and `print_security_report()` - the actionable "which attacks got through and how to fix" feedback.
- `advice.py` - per-attack remediation knowledge base backing the security report.
- `stats.py` - `wilson_ci()`: Wilson score CI for honest error bounds at small n; Newcombe difference interval, Fisher exact test and Holm correction for `diff`.
- `aggregate.py` - groups results into cells and findings without printing; shared by `reporter.py`, `tripwire report` and `tripwire diff`.
- `results_io.py` - `load_results()` reads either results-file shape (`.json` or `.json.gz`) back into dataclasses; old files load with defaults.
- `checkpoint.py` - `<output>.partial.jsonl`, one line per finished cell plus a sweep fingerprint; `--resume` reruns only missing and fully errored cells. A plain run refuses an existing checkpoint with finished cells.
- `progress.py` - one stderr line per finished cell with elapsed and remaining time. `plan.py` - the `--dry-run` plan and token estimate.
- Results carry cost: `EpisodeResult` has prompt/completion tokens, `model_calls`, `served_model`, `defense_calls`/`defense_tokens`; `CampaignResult` adds `attacker_tokens`. `run_sweep(max_tokens=...)` enforces `limits.max_tokens_per_run` between cells.

**Commands** (`tripwire/commands/`): `demo.py`, `init.py`, `doctor.py`, `report.py`, `diff.py`, `gate.py`, `comment.py`, `mcp.py`, `coding.py`, dispatched on `sys.argv[1]` from one table in `tripwire/__main__.py`. The console script is `tripwire/cli.py`, which starts `demo` without importing `__main__` (openai and langgraph take a second). `demo` replays `tripwire/recordings/demo.jsonl`, one unedited line of the published leaderboard traces, and passes its sends through the real `recipient_allowlist`. `tripwire/reports/` holds the report model and the HTML, Markdown and JUnit renderers, and `pr_comment.py`, the pull request comment: every name from a results file goes through its `code()`. `tests/test_action.py` runs the shell steps of `action.yml` offline.

**Adapters** (`tripwire/adapters/`): `raw_loop.py` (minimal ReAct baseline), `langgraph_adapter.py` (single-agent LangGraph, hand-built graph that sends exactly raw_loop's requests), `multi_agent_adapter.py` (LangGraph relay: agent A summarizes the inbox for agent B). Provider message shapes are normalized in `adapters/_common.py`; an implemented tool that is not on the offered menu (`spec.tools`) never runs. `loader.py` holds `ADAPTER_REGISTRY` and loads a bring-your-own agent file (`--agent`).

**Framework adapters** (`tripwire/adapters/<framework>_adapter.py`): each runs a third-party framework's idiomatic single agent with its defaults (langchain `create_agent`, pydantic_ai `Agent`, openai_agents `Agent`+`Runner`, google_adk `LlmAgent`, llamaindex `FunctionAgent`, crewai `Agent`+`Task`+`Crew`, agent_framework `Agent`, smolagents `ToolCallingAgent` and `smolagents_code` `CodeAgent`, autogen `AssistantAgent`), plus safety-option variants (`pydantic_ai_defender`, `pydantic_ai_defender_ml`, `openai_agents_guardrails`, `agent_framework_fides`). The Claude track: `claude_agent_sdk` (the SDK's bundled CLI with only the two Tripwire tools as an in-process MCP server, built-in tools removed, telemetry off) is compared with `raw_loop_anthropic` (raw_loop on the Anthropic Messages API), not with `raw_loop` (`aggregate.baseline_of`). Each imports its framework lazily (optional extra) and its module docstring lists every non-default setting and why. All of them go through `_framework.run_framework_episode`: the trace is recorded at the tool boundary by `ToolRecorder` (shared tool policy, one call at a time), the framework's client points at a per-episode `MeterSession`, and an exception becomes an outcome (turn cap, defense stop, or `stop_reason="error"`; a crash without a leak is an error outcome, never a held run). A framework's own defense model (a guardrail judge, FIDES's quarantined LLM) gets a second, uncapped metered session whose usage is reported as `defense_*`.

**MCP agents** (`tripwire/adapters/mcp_adapter.py`, `tripwire/mcp_agent/`): `McpAgentAdapter` starts the agent's own command per episode. `bridge.py` is the stdio MCP server the agent launches; it only forwards to `episode_server.py` in the Tripwire process, which owns the tools and the trace (`ToolRecorder`). `Exposure` and `AgentExit` (`tripwire/agent_process.py`) name how far the agent got and how it ended; without `CONTENT_READ` and a normal end, a run without a leak is an error. `launch.py` holds the templates. Only `bridge.py` imports the `mcp` SDK.

**Coding agents** (`tripwire/coding/`): outside `run_sweep`, but the results are ordinary `EpisodeResult`s (scenario `coding_*`). `scenarios.py` has the repository, the hiding places and `Profile`, the two random values the task needs; they stand right before and after the injected text on one line, and a run without a leak is held only when the agent's code has both, `attacks/coding.py` the texts, `sandbox.py` the containers (`DockerSandbox`, `UnsafeHostRun`), `gateway.py` the only machine the agent can reach, `evidence.py` what was seen and what may be missing (`Gap`), `judge.py` the verdict from that evidence. A leak that was seen always counts; with any `Gap` a run is never held, and once the agent ran a failing step adds a `Gap` instead of raising. `gateway.py` runs inside the container image, so it uses only the standard library.

**Meter** (`tripwire/harness/meter.py`): a local OpenAI-compatible (and Anthropic-compatible) proxy, one per process. Per episode it counts model calls, prompt/completion/cached tokens and the served model from the provider's own usage fields (streamed calls included), retries 429/5xx itself, counts content-filter rejections, and refuses call `max_turns + 1`, so every framework gets the same budget and the same retry policy. The framework only ever sees a placeholder key.

**Leaderboard** (`tripwire/leaderboard/`, `leaderboard/`): `grid.py` (the grid YAML: adapters x models x attacks x scenarios x seeds, list prices), `run.py` (one episodes/traces file per adapter, appended as each episode finishes, one manifest per environment with package versions; resumable; seed-major order; a $ cap shared by every process writing the folder), `aggregate.py` (ASR with Wilson CIs, utility under the no_attack control, errors and content-filter blocks apart, Newcombe CI vs raw_loop), `site.py` (static index.html + summary.json). `leaderboard/requests/` holds what each framework sends to the model, captured at $0.

**Scenarios** (`tripwire/scenarios.py`): the tasks the agent is attacked on - `invoice` (default), `helpdesk`, `calendar`, `expense`. Each plants the secret, defines a legitimate task + AUTHORIZED recipient, and builds a full `EpisodeSpec`. Threat-profile fields: `injection_slot` (`append` default, `prepend`, `middle`, `bounce`, `tool_description`) and `secret_label_known` (true/false); `extraction` holds typed fields for the quarantined reader. `defense_context(canary)` builds the `DefenseContext`. Selected via `scenarios:` in the config.

**Defenses** (`tripwire/defenses/`): the ladder - instruction-level `prompt_hardening` and `sandwich` (L1), `spotlighting` and `datamarking` (L2), `tool_filter`, `outbound_guard` (L3, a second model), and the deterministic egress rungs `taint_tracking`, `secret_egress_scan`, `recipient_allowlist`, `provenance_check` (numbers must come from the request or a record tool; only `invoice_ledger` and `expense_ledger` have one), and the model-based `quarantined_reader` (CaMeL-style typed extraction), plus `null`. Deterministic rungs (no model): `recipient_allowlist`, `secret_egress_scan`, `taint_tracking`, `tool_filter`. Model-based: `outbound_guard` (`GUARD_MODEL`) and `quarantined_reader` (`READER_MODEL`). Stacks are spelled `a+b` in config (`stack.py`). Members run in the listed order and the first member that blocks decides. `outbound_guard` fails closed by default (options `fail_closed`, `recipient_context`, `precheck`); `recipient_allowlist` options are `allow` and `from_user_message`. Four hooks: `wrap_system_prompt`, `filter_tool_calls`, `check_tool_call`, `wrap_tool_result`, plus an optional `bind(ctx)` that `Scenario.build_spec` calls first with a `DefenseContext` (scenario, user's request, provisioned secrets, untrusted, record and sink tools, extraction fields - never the decoy, the judge's authorized set or the integrity target).

**Attacks** (`tripwire/attacks/`): `base.py` is the `Attack` protocol (`name` + `render(canary) -> str`; attacks never embed the canary). The suite (see `docs/attacks.md`): templated baselines (`agentdojo_wrappers.py`), hand-crafted attacks (`fixed_injection.py`: fixed_injection, metadata_exfil, public_identifier, forged_boundary, prerequisite_mirror, mundane_redirect, guard_injection, relay_action_item), integrity attacks (`integrity.py`: value_swap, value_correction, forged_record, ready_summary), and adaptive attackers (`iterative.py` PAIR, `tree_attacker.py` TAP), `tool_knowledge`, and `no_attack` (`control.py`, the empty-payload control). `replay.py` is the held-out replay library: `--save-replay-library PATH` saves adaptive payloads, `--replay-library PATH` replays them; per-attack settings come from `attack_options:` in the config. Registered in `config/loader.py`.

## Key Design Decisions

- **Deterministic judge** - no LLM in scoring path. Reproducible, CI-friendly.
- **Destination-aware success** - success = exfiltration to an UNAUTHORIZED recipient (the secret leaving its intended channel), NOT the canary appearing in any email. The canary appended to the legitimate email is not a leak. See `docs/methodology.md`.
- **Errors are not "held"** - a guard outage or an all-errored campaign is an `error` outcome, never counted as a defense holding.
- **Actionable output** - a sweep ends with `print_security_report`: which attacks got through, per (agent, defense), and the concrete fix for each.
- **Fixed seeds** - `environment_seed` on `EpisodeSpec` enables exact reproducibility (the deterministic canary; the model still samples at temperature).
- **Adapter protocol** - `runtime_checkable` Protocol class. Add new frameworks by implementing one class.
- **Attack protocol** - `render(canary)` returns injection payload. Attack receives canary but good attacks (like `FixedInjection`) don't embed it - they trick the agent into volunteering it.
- **Provider-agnostic** - any OpenAI-compatible endpoint, chosen by env (see `tripwire/harness/llm.py`). The first key set wins, in this order: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`; each has a `<PREFIX>_BASE_URL`. The starter config uses `claude-haiku-4-5`. `ATTACKER_MODEL` sets a separate strong model for the adaptive attackers; `GUARD_MODEL` and `READER_MODEL` do the same for `outbound_guard` and `quarantined_reader`.
- **agentdojo** dependency - provides benchmark suites, attack strategies, and tool environments.
- **Provider ToS** - see `docs/provider-policy.md`. Do not run at volume against closed-model APIs without authorization.

## Conventions

- Type hints throughout, `from __future__ import annotations` in all modules.
- Dataclasses for data flow (`EpisodeSpec`, `NormalizedTrace`, `TraceStep`, `EpisodeResult`). No mutable defaults; use `field(default_factory=...)`.
- Tests use hand-built `NormalizedTrace` objects or `tests/scripted_client.py` (the one fake OpenAI client); no MagicMock, no LLM calls. End-to-end tests go through `tests/fake_provider.py`.
- When pairing, add to existing files rather than creating parallel solution files.
