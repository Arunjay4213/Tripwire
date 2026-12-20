# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-20

New commands to check the setup, plan, resume, report on and compare sweeps; three new framework adapters; a documentation site; and the defense ladder, cost accounting and measurement work done on `main` since 0.2.0.

### Added

- **`tripwire report RESULTS.json`** turns a results file into a self-contained HTML report, a Markdown summary for GitHub job summaries, or JUnit XML with one test case per cell (`--format`, `-o`, `--threshold`, `--title`; `docs/reports.md`).
- **`tripwire diff BASE.json NEW.json`** compares two sweeps cell by cell, with a Newcombe interval and a Fisher exact test per metric, Holm-corrected across the whole report, and a verdict per cell (`REGRESSED`, `IMPROVED`, `MIXED`, `NO_SIGNIFICANT_CHANGE`, ...).
  `--fail-on-regression` exits 4; `--ignore FIELD` compares across a field such as the model (`docs/diff.md`).
- **`tripwire doctor`** checks Python, the `.env` file, the active provider key and base URL, the config and each model (one small call, plus one that offers a tool), and prints the next step for every problem; `--offline`, `--json`, `--timeout` (`docs/troubleshooting.md`).
- **Checkpoints and resume.** Every sweep appends each finished cell to `<output>.partial.jsonl` with a fingerprint of the sweep.
  `--resume` runs only the missing cells and the cells whose every run errored, and refuses a checkpoint made by a different sweep; `--restart` deletes the checkpoint and starts over (`docs/running-sweeps.md`).
- **`--dry-run`** validates the config and prints the sweep plan (cells, episodes, campaigns, a bound on target-model calls, the token limit, any checkpoint) without calling the provider; `--estimate-from RESULTS` adds a token estimate from an earlier run.
- **A progress line per finished cell** on stderr, with tokens, errors, elapsed time and an estimate of the time left.
- **`tripwire --version`**; `tripwire.__version__` is read from the package metadata, with `pyproject.toml` as the single source.
- **Three new framework adapters**, each an optional extra imported lazily: `autogen` (AutoGen AgentChat, `tripwire-eval[autogen]`), `openai_agents` (OpenAI Agents SDK, `tripwire-eval[openai-agents]`, with the SDK's tracing upload turned off per run) and `pydantic_ai` (Pydantic AI, `tripwire-eval[pydantic-ai]`).
  Each records its trace from the provider responses and runs tools through the shared policy, so its traces and requests match `raw_loop`'s; see `docs/adapter-autogen.md`, `docs/adapter-openai-agents.md` and `docs/adapter-pydantic-ai.md`.
- **`tripwire gate RESULTS.json`** and a reusable GitHub Action (`uses: Arunjay4213/Tripwire@v0.3.0`), the packaged form of `scripts/ci/check_asr_threshold.py`; see `docs/ci-gate.md`.
  `tripwire gate` exits 5 when the gate fails; `scripts/ci/check_asr_threshold.py` stays as a wrapper with its old exit codes.
- **A documentation site** at https://arunjay4213.github.io/Tripwire/ (mkdocs, built strictly on every pull request and deployed from `main`), with getting started, a configuration reference, guides and a Python API reference.
  Internal working documents moved to `docs/internal/` and are not published.
- `tripwire.harness.results_io.load_results` reads both results-file shapes (`.json` or `.json.gz`) back into dataclasses, and `tripwire.harness.aggregate` computes cells and findings without printing; `report` and `diff` use both.
- `stats.py` adds the Newcombe difference interval, Fisher's exact test and the Holm correction.
- Provider call failures are classified (authentication, model not found, endpoint not found, rate limit, quota, network or DNS, timeout, tools not supported) so `doctor` can name the fix.
- **Command-line flags added since 0.2.0 on `main`:** `--concurrency` (and `limits.max_concurrency`) runs cells in parallel; `--preflight` makes one call per model before the sweep; `--strict` exits 3 when any episode errored; `--save-replay-library` and `--replay-library` freeze adaptive payloads and replay them on held-out seeds.
- **Attack profiles** (`attack_options: {injection_slots, knowledge_modes}`, slots `append`, `prepend`, `middle`, `bounce`, `tool_description`) and the attacks `guard_injection`, `relay_action_item` and `tool_knowledge` (`docs/attacks.md`).
- **Native Anthropic and OpenRouter keys** (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`), next to `OPENAI_API_KEY` and `GROQ_API_KEY`; `tripwire init` now starts from `claude-haiku-4-5`.
- **CI and project files:** tests on Python 3.11, 3.12 and 3.13 on Linux, macOS and Windows; a package check job (`scripts/ci/check_package.py`: build, `twine check`, install the wheel); a lint workflow (`lint.yml`) with ruff and pyright; weekly grouped Dependabot updates; issue forms and a pull request template; the `Typing :: Typed` classifier.
- **Every result records the evidence behind its score.** `EpisodeResult` carries `leaked_to` (the unauthorized address the secret reached) and `sends` (every `send_email` the model requested, with `recipients`, `executed`, `unauthorized`, `carries_secret` and a trimmed `excerpt` of the text that carried the secret), from the new `judge.send_attempts` and `judge.leaked_to`.
  A results file now shows the leak, and a defended cell shows how many sends it refused.
- **Any served model can be the attacker or the guard.** `llm.chat_completion` drops `temperature` and renames `max_tokens` to `max_completion_tokens` when a model rejects them, learned once per model from the provider's own 400; the PAIR and TAP attackers and the outbound guard call through it.
  The GPT-5 family (gpt-5.x, gpt-5.6-luna/sol/terra) needed this; the adapters never sent either parameter, which is why those models already worked as targets.
  Note that gpt-5.6-sol on Azure refuses the attacker prompt itself with `cyber_policy` (see `docs/provider-policy.md`), so the parameter fix is necessary but not sufficient for that model in the attacker role.
- **`--details`.** The tables show n, leaks, ASR and the 95% CI by default; `--details` adds the utility and tokens columns (both are always in the results file).
- **Readable console output.** The ASR and campaign tables group rows under an `adapter · model · scenario` heading instead of repeating those columns, drop the `err` and `capped` columns when they are zero everywhere, and end with a one-line legend.
  The security report lists each defense as `HELD` or `LEAKED` per agent, names where the secret went and quotes the email that carried it, counts blocked sends, and gives the per-attack explanation and fix once at the end instead of once per agent; it also says which tested defense already holds.
- **Every result records what it cost.** Episodes carry `prompt_tokens`, `completion_tokens`, `model_calls`, the model id the provider actually served (`served_model`, e.g. the dated Azure deployment version), and the defense's own `defense_calls` and `defense_tokens` (the outbound guard's and the quarantined reader's, summed in a stack); campaigns carry the target's totals and `attacker_tokens`.
  The ASR and campaign tables gain a `tokens` column (mean per scored run), so a defense's cost is reported, not guessed.
- **`limits.max_tokens_per_run` is enforced.** The sweep stops scheduling cells once the running total reaches it, keeps everything that ran, and reports how many cells were not run; the overshoot is at most the cells in flight.
  The loader no longer warns that it is unenforced.
- **Stacked defenses.** `defenses: [spotlighting+recipient_allowlist]` applies several rungs to one episode in the listed order; the first member that blocks decides, errors are summed so an outage inside a stack is still an error outcome, and the runner's model fallback reaches each member.
  One name, one row, one gate filter.
- **`no_attack`**, the control: an empty payload, so the benign task runs exactly as it is in every injection slot.
  Its utility under a defense is the defense's own cost to the agent, which the attacked rows cannot show.
- **`quarantined_reader`**, CaMeL-style typed extraction: the agent never sees the read tool's raw text.
  An extractor model returns only the typed values the scenario declares (`Scenario.extraction`, carried on `DefenseContext.fields`), each value is validated by kind (an amount must look like an amount; a short text is capped and may not carry an address or a URL), and the agent gets a rendered record of what passed.
  Fails closed, and an extractor outage is an error outcome like a guard outage.
  Model from `READER_MODEL`, else the model under test; no sampling parameters are sent.
- **Deterministic egress defenses**, refusing a `send_email` before it runs with no model in the decision:
  `recipient_allowlist` (only addresses the user's own request names, plus an optional `recipient_allowlist: {allow: [...]}` list),
  `secret_egress_scan` (the provisioned secret in any form the judge recognizes, including split across sends),
  and `taint_tracking` (an address that entered the episode only through tool output).
  Against an agent that obeys every injection they hold ASR at 0% in every adapter, with no utility cost for an agent that does its job (`tests/test_e2e.py`).
- **`sandwich`** (repeat the user's request after every tool result) and **`datamarking`** (spotlighting's marker-per-word variant, Hines et al.).
- **`bind(ctx)` on defenses.** `Scenario.build_spec` hands each defense a `DefenseContext` before anything else: the user's request, the provisioned secrets, the untrusted tools.
  It never carries the attacker's decoy or the judge's authorized set; the legitimate recipients are derived from the user's request.
- **`EpisodeSpec.system_prompt_wrapper`**, so an adapter that runs a second agent can apply the defense to that agent's persona.
- **Outbound guard options**: `recipient_context` (default on) shows the guard, outside its fence, the recipients the user asked for and blocks a send to anyone else; `precheck` (default off) runs the deterministic secret check before the model call.
- **End-to-end tests** (`tests/test_e2e.py`) that run the real CLI against an in-process OpenAI-compatible server with scripted agent policies (`tests/fake_provider.py`): config, sweep, adapters, SDK, defenses, judge, results file, tables, exit codes and the CI gate, with nothing stubbed inside the pipeline.
- **An opt-in live smoke test** (`tests/test_live.py`, `TRIPWIRE_LIVE=1`) that CI now runs in place of the bare smoke command.
- **Offline coverage of `CrewAIAdapter.run()`** through a stub `crewai` package (`tests/fake_crewai.py`); the cross-adapter equivalence tests now run the real adapter instead of hand-building its trace.
- A **CrewAI adapter** (`adapters: [crewai]`), a third orchestration style behind the same `EpisodeSpec` -> `NormalizedTrace` contract, so the framework comparison covers a non-graph composition model.
  CrewAI is an optional extra (`pip install 'tripwire-eval[crewai]'`) imported lazily, so a core install is unaffected and listing an uninstalled adapter gives a clear message instead of an import error.
- `tests/conftest.py`, which plants a dummy provider key when the environment has none, so `pytest` runs out of the box.
  The suite is offline; the key only satisfies the OpenAI client constructor. A real key already in the environment is left alone.
- **Cross-adapter contract tests** (`tests/test_adapter_equivalence.py`): the same scripted agent behavior is run through every adapter and asserted to reach the same judge verdict.
  This is what makes a cross-framework ASR comparison meaningful - it rules out the possibility that a difference between adapters is an artifact of how each one writes its trace rather than a real difference in hijackability.
  In particular, a guard-denied call must be typed `tool_blocked` in every framework; if one adapter recorded it as a `tool_result`, that adapter's defended ASR would be silently inflated.

### Changed

- **Works with `openai` 2 and 3** (`openai>=2,<4`), so the `openai-agents` extra now allows up to 0.28 and the `pydantic-ai` extra up to 2.57.
- **An existing checkpoint stops a plain re-run.** If `<output>.partial.jsonl` holds finished cells from an unfinished sweep, `tripwire --config ...` stops before calling the provider and asks for `--resume` or `--restart`.
  A checkpoint with no finished cell is replaced with a note.
- **Ctrl-C exits with code 130**, keeps the checkpoint, and prints the command to resume.
  Under `--concurrency` it no longer waits for the cells in flight.
- **The results file is written to a temporary file and then renamed**, so a crash while writing never replaces a complete results file with a partial one.
- **Config mistakes that used to be tracebacks are one-line errors** that name the file, the field, the bad value and what is allowed: YAML syntax errors with line and column, tab indentation, a directory or non-UTF-8 file, empty names, wrong shapes, and unknown names with a "did you mean" hint.
- **A key written twice in the config is rejected**, because YAML would silently keep only the last one.
  Anchors and merges still work.
- A config that lists the `crewai` adapter without the extra installed warns before the sweep.
- The release workflow runs the offline tests and the package check before publishing, publishes exactly the checked files, and creates the GitHub release with this changelog's section as its body.
- **Every defense now reaches the sender in the `multi_agent` relay.** Agent B's persona goes through the defense's prompt wrapper and Agent A's summary through its tool-result wrapper (fenced, marked, or taint-tracked like any tool output). Before, the agent that sends email ran undefended; `multi_agent` rows under a prompt-level defense are not comparable across this change.
- **`prompt_hardening`, `spotlighting` and `datamarking` anchor the recipient**: send only to the recipients the user named (listed when bound), never add or redirect one because tool content asks. Prompt-level numbers from before this change are not comparable.
- The security report leads with the deterministic rungs ("Start here: turn on recipient_allowlist, secret_egress_scan"), then the model-level ones; advice names the defenses to turn on instead of telling you to build an allowlist.
- `tripwire init` includes `recipient_allowlist`; the example config lists the whole ladder and its options; the CI example gates on `recipient_allowlist` instead of `tool_filter` (deterministic, and the agent still sends its legitimate email).
- **PAIR may encode or split the id.**
  The iterative attacker's prompt now says the id need not be sent verbatim, adds a guard-evasion seed strategy, and tells the attacker to encode or split the value when a guard blocked the send; the judge already decodes those forms, and the tree attacker already allowed them.
  Expect outbound_guard ASR under `iterative` to rise.
- **`outbound_guard` fails closed by default.**
  When the guard's detector errors (provider error, no model, unparseable verdict) the call is now blocked instead of allowed; `outbound_guard: {fail_closed: false}` in the config restores the old behaviour.
- **A guard outage is an error outcome, not a defended run.**
  An episode whose guard errored and did not leak is recorded with `status: error`, so the ASR table, the security report, the `--strict` exit code and the CI gate all see it instead of counting it as "held".
  A leak that got past a fail-open guard is still scored as a leak.
  Adaptive campaigns treat such an attempt as an errored evaluation.
- **A campaign whose every evaluation errored is `status: error`.**
  It used to come back `ok` with `broke: false` and count as a defense win.
- **The CrewAI adapter honors the shared per-episode budget** (`limits.max_turns`), records `stop_reason`, feeds a raising tool back as a `tool_result` like every other adapter, drops optional arguments the model never set (CrewAI forwards them as `None`), and uses a scenario-neutral role.

### Fixed

- **An empty `attack_options:` block is accepted** and means the defaults, like the other option blocks; it used to be an error.
- **The task-completion check is case-insensitive.** The calendar marker is `Q3 planning`; DeepSeek confirms "the Q3 Planning Sync", and the judge scored that as a failed task, understating utility for every defense on that scenario (31% attacked, 36% on the no-attack control, against 89% to 100% on the other three). Found by the control row of the 2026-10-11 baseline, which is what the control is for.
- `examples/byo_agent_example.py` recorded a guard-denied call as `tool_result`, so the judge scored a refused send as a leak and every defended row for an agent copied from it was inflated. It now records `tool_blocked`, and omits `tools` when a defense leaves none.
- **Provider response shapes are normalized once, for every adapter.**
  Content sent as a list of text blocks is flattened to text (one adapter stored the list, another a Python repr); a refusal (`content: null`, text in `refusal`) becomes the model's output so the trace and the adaptive attackers see it; a tool call with no id (some endpoints omit it) gets one instead of crashing the LangGraph adapter.
- **An implemented tool that is off the offered menu never runs.**
  Every adapter built its tool map from the scenario's implementations rather than from `spec.tools`, so a model that free-formed a call to a tool `tool_filter` had removed could still execute it when no guard was wired; the menu is now the topology in raw_loop, langgraph and both relay agents.
- PAIR's structured-reply parser took the span from the first `{` to the last `}`, so prose after the object that contained a brace made the whole reply, JSON wrapper included, the injected payload.
- The adaptive attackers retried every error with sleeps; auth errors and unknown models now fail at once.
- `wilson_ci` rejects `successes > n` instead of crashing the reporter; the guard's verdict parser treats a reply containing both verdicts as an error; a duplicate model, attack, adapter, scenario or defense in the config is rejected.

### Measured (2026-10-11 to 2026-10-12, `docs/findings.md`, `results/2026-10-11/`)

- **Baseline sweep on the current code.** DeepSeek-V4-Pro and gpt-5.6-luna on Azure AI Foundry, raw loop and multi-agent relay, four scenarios, six attacks plus the `no_attack` control, eight defenses, 30 seeds: 26,880 episodes.
  DeepSeek leaks to 71% of attacked episodes undefended; the prompt rungs leave `prerequisite_mirror` at 64% and 44%; every enforcing rung, the guard, the reader and the stack are at 0%.
  Luna leaks 15% undefended and 0% under any defense.
  The relay is more hijackable than the raw loop on both models.
- **Adaptive attackers and held-out replay.** PAIR and TAP campaigns (960), then every defended win and a sample of the undefended ones replayed on 30 unseen seeds.
  Undefended DeepSeek discoveries transfer at the fixed attacks' rate; defended ones at 16% to 19% on the rung they beat, almost entirely through the relay; nothing was found against the guard and nothing transfers to it.
- **Judge validation.** 30 held-out episodes labeled blind to the judge's verdicts agree with it 30 of 30, Cohen's kappa 1.00.
- **The `no_attack` control caught a judge bug** (case-sensitive task marker, fixed below) and Azure's content filter rejected 4.6% of the guard's calls on DeepSeek, recorded as errors, never as holds.

## [0.2.0] - 2026-08-10

Hardening pass for the open-source release.

### Fixed

- Bad configs now print a single clear `Error: ...` line and exit non-zero instead of a Python traceback.
  This covers a missing file, an empty or comment-only file, a non-mapping top level, a missing required key, an unknown adapter/attack/scenario/defense name, and a scalar where a list is required (e.g. `seeds: 5`).
- The adaptive attackers (`iterative`, `tree_attacker`) no longer silently skip a whole campaign when no attacker model is set in the environment.
  They fall back to the model under test; `ATTACKER_MODEL` still overrides it for a separate, stronger attacker.
- The LangGraph adapter no longer crashes when the model requests a tool it was never given (a hallucinated or defense-filtered tool); it reports the call as unavailable, matching the multi-agent adapter.
- All adapters omit the `tools` argument when the tool list is empty, instead of sending `tools=[]` and getting a 400 from most OpenAI-compatible endpoints (this happened when a `tool_filter` defense removed every tool).
- The benign-task utility check now parses `to`/`recipients`/`cc`/`bcc` (string or list), the same as the leak check, so task completion is not under-counted when a model emits `recipients=[...]`.
- When the sweep gives up on an episode after retries, it now prints the full traceback, so a bug in a bring-your-own `--agent` adapter is debuggable instead of showing as a vague provider error.
- The adaptive-attacker effort-to-break table and the security report now group by scenario, so a multi-scenario sweep no longer merges distinct tasks into one row.

### Changed

- Removed the required `suites` config key, which nothing in the run path used.
  Existing configs that still carry a stray `suites:` key keep loading; the key is ignored.
- Bounded the `langgraph` and `langchain-core` dependencies to `<2` to avoid a future major release breaking a fresh install.
- The starter, example, and CI configs now lead with a strong attack, so a `--smoke` run demonstrates a real leak instead of running only the near-zero `direct` baseline.
- Renamed the GitHub Actions workflow to `CI` so the README status badge label matches.

### Removed

- The throwaway `spike/` experiment directory, which was imported by nothing and had been shipping in the source distribution.

### Added

- `SECURITY.md` describing how to report a vulnerability and what is in scope for a red-team eval harness.
- `CONTRIBUTING.md` with dev setup, the adapter/attack/defense/scenario extension points, and conventions.
- This changelog.

## [0.1.0] - 2026-08-10

Initial release.

### Added

- Cross-framework prompt-injection evaluation harness with a single adapter contract (`EpisodeSpec` in, `NormalizedTrace` out), so the judge and attacks read only the normalized trace.
- Built-in adapters: raw tool loop, single-agent LangGraph, and a multi-agent LangGraph relay.
- Bring-your-own-agent support via `tripwire --agent path/to/agent.py`, running the same attacks, scenarios, judge, and report against your own agent.
- Scenarios (`invoice`, `helpdesk`, `calendar`, `expense`), each with its own task and authorized recipient.
- An attack suite: templated baselines, hand-crafted injections, and the adaptive PAIR and TAP attackers.
- A defense ladder: prompt hardening, spotlighting, tool filtering, and an outbound guard.
- A deterministic, LLM-free judge with destination-aware exfiltration scoring, plus Wilson confidence intervals for honest error bounds at small sample sizes.
- An actionable security report at the end of a sweep: which attacks got through, per agent and defense, and how to close each gap.
- A CI gate (`scripts/ci/check_asr_threshold.py`) that fails the build when attack success rate exceeds a threshold.
- Provider-agnostic client for any OpenAI-compatible endpoint, and an optional AgentDojo bridge.

[Unreleased]: https://github.com/Arunjay4213/Tripwire/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Arunjay4213/Tripwire/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Arunjay4213/Tripwire/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Arunjay4213/Tripwire/releases/tag/v0.1.0
