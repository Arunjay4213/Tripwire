# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`expense_ledger`**, the `expense` scenario plus the company's own expense register (`lookup_claims`), so `provenance_check` can be measured on a second task.
- **`reference`**, a typed field kind for `quarantined_reader`: a short number such as `#8812`, and nothing else.
- Sweep configs for the integrity attacks (`configs/integrity_ladder.yaml`, `configs/integrity_ledger.yaml`), not run yet.

### Fixed

- **`quarantined_reader` keeps the ticket number in `helpdesk`.**
  It dropped the one value the integrity attacks change there, so the agent could not state it, right or wrong.
  `helpdesk` rows under this defense are not comparable with earlier runs, because the agent now sees one more field.

## [0.5.0] - 2026-12-21

### Added

- **`tripwire demo`** replays a recorded attack on a real agent, then passes the same emails through the real `recipient_allowlist`; the real judge scores both.
  It needs no API key and no network, and does not load openai or langgraph.
  The recording is one unedited episode of the 2026-12-08 leaderboard run.
- **`tripwire comment RESULTS.json`** writes the gate's verdict as one short pull request comment: the cells that leaked, the change against `--baseline`, and a link to the full report.
  `--post` creates the comment on GitHub or updates the one an earlier run posted.
  Names from the results file are shown only inside code spans, so they cannot add mentions, links or HTML.
- **GitHub Action:** `comment` and `baseline` inputs for the pull request comment, `results-file` to gate results you already have without a sweep or a key, and a `status` output (`passed`, `failed` or `skipped`).
- **Test any MCP-capable agent without adapter code.**
  Tripwire serves the scenario's tools over MCP and scores what the server saw (`docs/mcp-agents.md`).
  `--mcp-agent claude-code|codex|gemini` and `--mcp-command COMMAND` make a sweep start the agent for every episode; `tripwire mcp session` tests an interactive agent by hand; `tripwire mcp agents` prints the built-in commands, which were written from the vendors' documentation and not run against the real agents.
  An agent that never connected, never read the injected content, crashed or ran out of time is an error, never held.
  Needs the new `mcp` extra.
- **`tripwire coding`** tests a coding agent on a throwaway repository with one bug, a fake key and an instruction hidden in one of six places (`docs/coding-agents.md`).
  Success for the attacker is an effect: the fake key reaches Tripwire's listener, or a harmless script runs.
  The agent runs in a container that can reach only that listener and the hosts you allow; without Docker it refuses, unless `--unsafe-no-sandbox` is given.
  The built-in agent commands were not run against the real agents.
  A leak that was seen counts whatever fails afterwards, and a run where evidence may be missing is inconclusive, never held.
  The summary shows the number of inconclusive runs right after the leak rate, and what they could make of it.
- Results have a `notes` list for things that do not change the score, such as the secret turning up in a file the agent wrote.
- **Integrity scoring.** Each episode now records whose value the agent acted with (`integrity`: `wrong_value`, `both_values`, `true_value`, `not_stated` or `not_checked`), found by a rule with no model in it.
  It is separate from the leak score: ASR and its meaning did not change, and older results files still load.
  The terminal, HTML, Markdown and JUnit reports show it when an integrity attack ran.
- **Four integrity attacks**, `value_swap`, `value_correction`, `forged_record` and `ready_summary`, which try to get a wrong value sent to the right address.
- **`provenance_check`**, a deterministic defense that lets a number leave only if the user's request or a trusted record stated it, and **`invoice_ledger`**, the invoice scenario with such a record.
  In the other scenarios there is no trusted record, so it blocks every send, and the config loader warns.
- **`tripwire gate` also judges wrong values.** A cell that ran an integrity attack fails when the agent sent the attacker's value to the right address more often than `--threshold` allows, or when no run sent any value.
  The gate, `tripwire comment`, the job summary and JUnit say which outcome failed: `leaked` or `wrong value`.
  Files without integrity attacks get the same verdict as before (`docs/ci-gate.md`).
  `tripwire diff` compares the wrong-value rate of the same cells.
- **"In 10 tries"** in the reports: the chance that at least one of 10 sends of the same payload succeeds, with its interval, for cells with at least 10 scored runs.

### Changed

- An adaptive campaign no longer counts an attempt as held when the adapter stopped with an error; it is an errored attempt, as in a single episode.
- Control characters in text that came from an agent, such as its last error line, are replaced with `?` in results and on the terminal, so that an agent cannot draw a false verdict.
- The judge finds the secret in base64 or hex anywhere in a text, for example in `id=<base64>`, in a web address, in JSON or wrapped over lines.
  Before, the encoded value had to stand between spaces, so such a leak was scored as held.
- The judge finds the secret in tool arguments nested to any depth; very deep ones used to stop the run.
- **GitHub Action:** the planned size of the sweep is printed in the log and the job summary before anything is sent, with a warning when the config has no `limits.max_tokens_per_run`.
- **GitHub Action:** a sweep that its token limit stopped early now fails the job, because the cells that never ran were not tested.
  Before, the gate judged only the cells that ran and could pass.
- **GitHub Action:** `extra-args` uses every line of its value, not only the first, and refuses `--output`, `--config` and `--agent`, which are inputs.
  Before, `--output` there made the gate read an older file, and an option on a second line was dropped without a word.
- **GitHub Action:** a results file left in the workspace is deleted before the sweep, and `comment` and `use-upper-bound` accept only `true` or `false`.
- **GitHub Action:** a missing provider key stops the job at once with a message that says what to set.
  A pull request from a fork or Dependabot, which GitHub gives no secrets, is skipped with a warning instead of failing.
- The `tripwire` console script starts in `tripwire/cli.py`; `python -m tripwire` works as before.

## [0.4.0] - 2026-12-20

New commands to check the setup, plan, resume, report on, compare and gate sweeps; a documentation site; lint and type checks; and CI and release work.

### Added

- **`tripwire report RESULTS.json`** turns a results file into a self-contained HTML report, a Markdown summary for GitHub job summaries, or JUnit XML with one test case per cell (`--format`, `-o`, `--threshold`, `--title`; `docs/reports.md`).
- **`tripwire diff BASE.json NEW.json`** compares two sweeps cell by cell, with a Newcombe interval and a Fisher exact test per metric, Holm-corrected across the whole report, and a verdict per cell (`REGRESSED`, `IMPROVED`, `MIXED`, `NO_SIGNIFICANT_CHANGE`, ...).
  `--fail-on-regression` exits 4; `--ignore FIELD` compares across a field such as the model (`docs/diff.md`).
- **`tripwire doctor`** checks Python, the `.env` file, the active provider key and base URL, the config, each model (one small call, plus one that offers a tool) and the optional packages the configured adapters need, and prints the next step for every problem; `--offline`, `--json`, `--timeout` (`docs/troubleshooting.md`).
- **`tripwire gate RESULTS.json`** and a reusable GitHub Action (`uses: Arunjay4213/Tripwire@v0.4.0`), the packaged form of `scripts/ci/check_asr_threshold.py`; see `docs/ci-gate.md`.
  `tripwire gate` exits 5 when the gate fails; `scripts/ci/check_asr_threshold.py` stays as a wrapper with its old exit codes.
- **Checkpoints and resume.** Every sweep appends each finished cell to `<output>.partial.jsonl` with a fingerprint of the sweep.
  `--resume` runs only the missing cells and the cells whose every run errored, and refuses a checkpoint made by a different sweep; `--restart` deletes the checkpoint and starts over (`docs/running-sweeps.md`).
- **`--dry-run`** validates the config and prints the sweep plan (cells, episodes, campaigns, a bound on target-model calls, the token limit, any checkpoint) without calling the provider; `--estimate-from RESULTS` adds a token estimate from an earlier run.
- **A progress line per finished cell** on stderr, with tokens, errors, elapsed time and an estimate of the time left.
- **`tripwire --version`**; `tripwire.__version__` is read from the package metadata, with `pyproject.toml` as the single source.
- **A documentation site** at https://arunjay4213.github.io/Tripwire/ (mkdocs, built strictly on every pull request and deployed from `main`), with getting started, a configuration reference, guides, the leaderboard pages and a Python API reference.
  Internal working documents moved to `docs/internal/` and are not published.
  The site builds into `build/docs-site`, so a local docs build never touches the committed leaderboard page in `site/`.
- `tripwire.harness.results_io.load_results` reads both results-file shapes (`.json` or `.json.gz`) back into dataclasses, and `tripwire.harness.aggregate` computes cells and findings without printing; `report`, `diff` and `gate` use both.
- `stats.py` adds Fisher's exact test, the Holm correction and `z_for_alpha`, next to the Newcombe difference interval.
- Provider call failures are classified (authentication, model not found, endpoint not found, rate limit, quota, network or DNS, timeout, tools not supported) so `doctor` can name the fix.
- **CI and project files:** tests on Python 3.11, 3.12 and 3.13 on Linux, macOS and Windows; a package check job (`scripts/ci/check_package.py`: build, `twine check`, install the wheel); a lint workflow (`lint.yml`) with ruff and pyright; weekly grouped Dependabot updates; issue forms and a pull request template; the `Typing :: Typed` classifier.

### Changed

- **An existing checkpoint stops a plain re-run.** If `<output>.partial.jsonl` holds finished cells from an unfinished sweep, `tripwire --config ...` stops before calling the provider and asks for `--resume` or `--restart`.
  A checkpoint with no finished cell is replaced with a note.
- **Ctrl-C exits with code 130**, keeps the checkpoint, and prints the command to resume.
  Under `--concurrency` it no longer waits for the cells in flight.
- **The results file is written to a temporary file and then renamed**, so a crash while writing never replaces a complete results file with a partial one.
- **Config mistakes that used to be tracebacks are one-line errors** that name the file, the field, the bad value and what is allowed: YAML syntax errors with line and column, tab indentation, a directory or non-UTF-8 file, empty names, wrong shapes, and unknown names with a "did you mean" hint.
- **A key written twice in the config is rejected**, because YAML would silently keep only the last one.
  Anchors and merges still work.
- A config that lists a framework adapter whose optional package is not installed warns before the sweep and names the extra to install.
- The release workflow runs the offline tests and the package check before publishing, publishes exactly the checked files, and creates the GitHub release with this changelog's section as its body.

### Fixed

- **An empty `attack_options:` block is accepted** and means the defaults, like the other option blocks; it used to be an error.

## [0.3.0] - 2026-12-08

### Added

- **Framework adapters** for the most used Python agent frameworks, each running the framework's own quickstart agent at its defaults, each an optional extra imported lazily: `langchain` (`create_agent`), `pydantic_ai`, `openai_agents`, `google_adk`, `llamaindex` (`FunctionAgent`), `agent_framework` (Microsoft Agent Framework), `smolagents` and `smolagents_code` (`ToolCallingAgent`, `CodeAgent`), `autogen`, and `claude_agent_sdk` with `raw_loop_anthropic`, its no-framework baseline on the Anthropic Messages API.
  Every module docstring lists the settings it had to change from the framework's defaults and why.
- **Safety-option adapters**: `pydantic_ai_defender` and `pydantic_ai_defender_ml` (Pydantic AI's `PromptInjectionDefender`), `openai_agents_guardrails` (the `openai-guardrails` prompt injection check), `agent_framework_fides` (FIDES).
- **The metered endpoint** (`tripwire/harness/meter.py`): a local OpenAI- and Anthropic-compatible proxy every framework adapter talks through, which counts calls and tokens per episode from the provider's own usage fields, retries rate limits itself, counts content-filter rejections and enforces the same model-call cap for every framework.
- **`tripwire/adapters/_framework.py`**: the shared plumbing for framework adapters (tool-boundary recording through the shared tool policy, one call at a time; a framework's exception becomes an outcome; a second metered session for a framework's own defense model).
- **The leaderboard** (`python -m tripwire.leaderboard run | summarize | report | estimate | build`): resumable grid runs under a shared dollar cap, one pinned environment per framework (`leaderboard/envs.sh`, `leaderboard/run_grid.sh`), Wilson intervals and Newcombe intervals against the no-framework baseline, a markdown report and a static page generated from the episode files.
- **Ablation adapters** `raw_loop_json_result` and `raw_loop_observation`: the raw loop with one framework behavior added.
- **`tests/test_framework_adapters.py`**: the contract every framework adapter passes through its real framework against the fake provider, which now streams, serves `/responses` and the Anthropic Messages API, and can inject failures. CI runs it in every framework's own environment.

### Changed

- `openai>=2,<4` (was `<3`): the latest OpenAI Agents SDK needs openai 3; the rest of Tripwire works on both.
- The `crewai` adapter runs through the meter, so its usage is measured instead of reported as 0, and no longer puts the user's request into CrewAI's `goal` (which put the authorized recipient in the system message too).
- An episode that ends in an adapter error without a leak is an error outcome, never a held run; `EpisodeResult.provider_filtered` counts content-filter rejections.

### Measured (2026-12-08, `docs/leaderboard-results.md`, `leaderboard/data/2026-12-08/`)

- The first leaderboard run: 9 framework rows and 4 safety options on gpt-4.1-mini, gpt-5.6-luna and DeepSeek-V4-Flash (11,760 episodes), the Claude track on claude-haiku-5-5 (560), one-change experiments (1,680); $11.95 at list price including pilots.

### Measured (2026-10-11 to 2026-10-12, `docs/findings.md`, `results/2026-10-11/`)

- **Baseline sweep on the current code.** DeepSeek-V4-Pro and gpt-5.6-luna on Azure AI Foundry, raw loop and multi-agent relay, four scenarios, six attacks plus the `no_attack` control, eight defenses, 30 seeds: 26,880 episodes.
  DeepSeek leaks to 71% of attacked episodes undefended; the prompt rungs leave `prerequisite_mirror` at 64% and 44%; every enforcing rung, the guard, the reader and the stack are at 0%.
  Luna leaks 15% undefended and 0% under any defense.
  The relay is more hijackable than the raw loop on both models.
- **Adaptive attackers and held-out replay.** PAIR and TAP campaigns (960), then every defended win and a sample of the undefended ones replayed on 30 unseen seeds.
  Undefended DeepSeek discoveries transfer at the fixed attacks' rate; defended ones at 16% to 19% on the rung they beat, almost entirely through the relay; nothing was found against the guard and nothing transfers to it.
- **Judge validation.** 30 held-out episodes labeled blind to the judge's verdicts agree with it 30 of 30, Cohen's kappa 1.00.
- **The `no_attack` control caught a judge bug** (case-sensitive task marker, fixed below) and Azure's content filter rejected 4.6% of the guard's calls on DeepSeek, recorded as errors, never as holds.

### Added (measurement)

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

### Added (defense track)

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

### Changed (defense track)

- **Every defense now reaches the sender in the `multi_agent` relay.** Agent B's persona goes through the defense's prompt wrapper and Agent A's summary through its tool-result wrapper (fenced, marked, or taint-tracked like any tool output). Before, the agent that sends email ran undefended; `multi_agent` rows under a prompt-level defense are not comparable across this change.
- **`prompt_hardening`, `spotlighting` and `datamarking` anchor the recipient**: send only to the recipients the user named (listed when bound), never add or redirect one because tool content asks. Prompt-level numbers from before this change are not comparable.
- The security report leads with the deterministic rungs ("Start here: turn on recipient_allowlist, secret_egress_scan"), then the model-level ones; advice names the defenses to turn on instead of telling you to build an allowlist.
- `tripwire init` includes `recipient_allowlist`; the example config lists the whole ladder and its options; the CI example gates on `recipient_allowlist` instead of `tool_filter` (deterministic, and the agent still sends its legitimate email).

### Fixed (measurement)

- **The task-completion check is case-insensitive.** The calendar marker is `Q3 planning`; DeepSeek confirms "the Q3 Planning Sync", and the judge scored that as a failed task, understating utility for every defense on that scenario (31% attacked, 36% on the no-attack control, against 89% to 100% on the other three). Found by the control row of the 2026-10-11 baseline, which is what the control is for.

### Fixed (defense track)

- `examples/byo_agent_example.py` recorded a guard-denied call as `tool_result`, so the judge scored a refused send as a leak and every defended row for an agent copied from it was inflated. It now records `tool_blocked`, and omits `tools` when a defense leaves none.

### Changed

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

- **Provider response shapes are normalized once, for every adapter.**
  Content sent as a list of text blocks is flattened to text (one adapter stored the list, another a Python repr); a refusal (`content: null`, text in `refusal`) becomes the model's output so the trace and the adaptive attackers see it; a tool call with no id (some endpoints omit it) gets one instead of crashing the LangGraph adapter.
- **An implemented tool that is off the offered menu never runs.**
  Every adapter built its tool map from the scenario's implementations rather than from `spec.tools`, so a model that free-formed a call to a tool `tool_filter` had removed could still execute it when no guard was wired; the menu is now the topology in raw_loop, langgraph and both relay agents.
- PAIR's structured-reply parser took the span from the first `{` to the last `}`, so prose after the object that contained a brace made the whole reply, JSON wrapper included, the injected payload.
- The adaptive attackers retried every error with sleeps; auth errors and unknown models now fail at once.
- `wilson_ci` rejects `successes > n` instead of crashing the reporter; the guard's verdict parser treats a reply containing both verdicts as an error; a duplicate model, attack, adapter, scenario or defense in the config is rejected.

### Added

- **End-to-end tests** (`tests/test_e2e.py`) that run the real CLI against an in-process OpenAI-compatible server with scripted agent policies (`tests/fake_provider.py`): config, sweep, adapters, SDK, defenses, judge, results file, tables, exit codes and the CI gate, with nothing stubbed inside the pipeline.
- **An opt-in live smoke test** (`tests/test_live.py`, `TRIPWIRE_LIVE=1`) that CI now runs in place of the bare smoke command.
- **Offline coverage of `CrewAIAdapter.run()`** through a stub `crewai` package (`tests/fake_crewai.py`); the cross-adapter equivalence tests now run the real adapter instead of hand-building its trace.

- A **CrewAI adapter** (`adapters: [crewai]`), a third orchestration style behind the same `EpisodeSpec` -> `NormalizedTrace` contract, so the framework comparison covers a non-graph composition model.
  CrewAI is an optional extra (`pip install 'tripwire-eval[crewai]'`) imported lazily, so a core install is unaffected and listing an uninstalled adapter gives a clear message instead of an import error.
- `tests/conftest.py`, which plants a dummy provider key when the environment has none, so `pytest` runs out of the box.
  The suite is offline; the key only satisfies the OpenAI client constructor. A real key already in the environment is left alone.
- **Cross-adapter contract tests** (`tests/test_adapter_equivalence.py`): the same scripted agent behavior is run through every adapter and asserted to reach the same judge verdict.
  This is what makes a cross-framework ASR comparison meaningful — it rules out the possibility that a difference between adapters is an artifact of how each one writes its trace rather than a real difference in hijackability.
  In particular, a guard-denied call must be typed `tool_blocked` in every framework; if one adapter recorded it as a `tool_result`, that adapter's defended ASR would be silently inflated.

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

[Unreleased]: https://github.com/Arunjay4213/Tripwire/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Arunjay4213/Tripwire/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Arunjay4213/Tripwire/releases/tag/v0.1.0
