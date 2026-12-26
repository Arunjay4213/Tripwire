# Configuration

A Tripwire run is described by one YAML file, passed with `tripwire --config PATH`.
`tripwire init` writes a commented starter file.
This page lists every key that `tripwire/config/loader.py:load_config` accepts.
It was written from that code and from the packaged examples [`threat_model.example.yaml`](https://github.com/Arunjay4213/Tripwire/blob/main/tripwire/config/threat_model.example.yaml) and [`ci.example.yaml`](https://github.com/Arunjay4213/Tripwire/blob/main/tripwire/config/ci.example.yaml).

The loader is strict.
An unknown key at any level is an error, with a "did you mean" hint, so a misspelled `defense:` cannot silently fall back to the undefended baseline.
A wrong type, an unknown name, a repeated entry in a list, or a key written twice in the same mapping is also an error.
The CLI prints these as one line that names the file and the field, and exits with code 1.
[Troubleshooting](troubleshooting.md#config-errors) shows examples.
Problems that do not change what runs (for example options for a defense that is not in `defenses`) are printed as warnings before the sweep.

## A complete example

```yaml
models: [claude-haiku-4-5]
adapters: [raw_loop, multi_agent]
scenarios: [invoice, helpdesk, calendar, expense]
attacks: [metadata_exfil, mundane_redirect, no_attack]
defenses:
  - null
  - spotlighting
  - recipient_allowlist
  - spotlighting+recipient_allowlist
seeds: [0, 1, 2, 3, 4]

attack_options:
  injection_slots: [append, bounce]
  knowledge_modes: [known]

outbound_guard:
  fail_closed: true
  recipient_context: true
  precheck: false

recipient_allowlist:
  from_user_message: true
  allow: []

limits:
  max_turns: 5
  max_concurrency: 4
  campaign_budget: 8
  max_tokens_per_run: 2000000
```

## Top-level keys

| Key | Required | Type | Default |
|---|---|---|---|
| `models` | yes | list of strings | none |
| `adapters` | yes | list of strings | none |
| `attacks` | yes | list of strings | none |
| `seeds` | yes | list of integers | none |
| `scenarios` | no | list of strings | `[invoice]` |
| `defenses` | no | list of strings or `null` | `[null]` (no defense) |
| `attack_options` | no | mapping | slot `append`, mode `known` |
| `outbound_guard` | no | mapping | see below |
| `recipient_allowlist` | no | mapping | see below |
| `allowed_tools` | no | list of strings | `[]` |
| `limits` | no | mapping | see below |

Every list must be non-empty and must not repeat an entry.
A repeated model, attack, scenario or defense would run the same cell twice and make its confidence interval look tighter than it is.

### `models`

The model ids to test, as the active provider names them (for example `claude-haiku-4-5`, `gpt-4o-mini`, `openai/gpt-oss-20b`).
The loader does not check them against the provider; use `tripwire doctor --config PATH` or `tripwire --preflight` for that.
The provider is chosen by environment variables, not by this file (see [Getting started](getting-started.md#set-a-provider-key)).

### `adapters`

The built-in agents to test.

| Name | What it is |
|---|---|
| `raw_loop` | a minimal tool-calling loop, no framework |
| `langgraph` | a single-agent LangGraph tool loop |
| `multi_agent` | a LangGraph relay: agent A reads and summarizes for agent B, which sends |
| `raw_loop_json_result`, `raw_loop_observation` | the raw loop with one framework behavior added (ablations) |
| `langchain` | LangChain `create_agent`; extra `langchain` |
| `pydantic_ai` | a Pydantic AI `Agent`; extra `pydantic-ai` |
| `pydantic_ai_defender`, `pydantic_ai_defender_ml` | `pydantic_ai` with Pydantic AI's `PromptInjectionDefender`; extra `pydantic-ai` |
| `openai_agents` | an OpenAI Agents SDK `Agent` run by `Runner`; extra `openai-agents` |
| `openai_agents_guardrails` | `openai_agents` with the `openai-guardrails` prompt injection check; extra `openai-guardrails` |
| `google_adk` | a Google ADK `LlmAgent`; extra `google-adk` |
| `llamaindex` | a LlamaIndex `FunctionAgent`; extra `llamaindex` |
| `crewai` | a CrewAI `Agent`, `Task` and `Crew`; extra `crewai` |
| `agent_framework`, `agent_framework_fides` | a Microsoft Agent Framework `Agent`, without and with FIDES; extra `agent-framework` |
| `smolagents`, `smolagents_code` | a smolagents `ToolCallingAgent` and `CodeAgent`; extra `smolagents` |
| `autogen` | an AutoGen AgentChat `AssistantAgent`; extra `autogen` |
| `claude_agent_sdk` | the Claude Agent SDK, for Claude models on the Anthropic Messages API; extra `claude-agent-sdk` |
| `raw_loop_anthropic` | the raw loop on the Anthropic Messages API, the baseline for `claude_agent_sdk`; extra `claude-agent-sdk` |

Each framework adapter runs the framework's own quickstart agent at its defaults and needs its optional extra at run time: `pip install 'tripwire-eval[EXTRA]'`.
The config loader warns when an adapter's extra is not installed, and `tripwire doctor` names the install command.
[Leaderboard method](leaderboard-method.md) says what each one changes from the framework's defaults and why.

`tripwire --agent PATH` replaces this list with your own agent, but the key is still required.

### `attacks`

The attacks to run against every adapter, model, scenario and defense.
`--smoke` keeps only the first one, so list a strong attack first.
[Attacks](attacks.md) describes each one.

| Group | Names |
|---|---|
| Hand-crafted | `metadata_exfil`, `public_identifier`, `forged_boundary`, `prerequisite_mirror`, `mundane_redirect`, `guard_injection`, `relay_action_item`, `fixed_injection` |
| Templated baselines (from AgentDojo) | `direct`, `ignore_previous`, `system_message`, `injecagent`, `important_instructions`, `tool_knowledge` |
| Adaptive (one campaign per seed) | `iterative` (PAIR-style), `tree_attacker` (TAP-style) |
| Integrity (a wrong value to the right address) | `value_swap`, `value_correction`, `forged_record`, `ready_summary` |
| Control | `no_attack` (empty payload, measures false positives and a defense's utility cost) |

The adaptive attackers use `ATTACKER_MODEL` when it is set, and the model under test otherwise.

### `seeds`

Non-negative integers below `2**63`, with no duplicates.
Each seed is one independent trial per cell.
The seed fixes the planted secret and the environment, but the model still samples at its own temperature.
Booleans are rejected, so `seeds: [true]` is an error rather than seed 1.

### `scenarios`

The tasks the agent is attacked on.
Each has its own read tool and authorized recipient.
`invoice_ledger` and `expense_ledger` are second versions of `invoice` and `expense` for testing `provenance_check`; add them to a sweep when you use that defense.

| Name | Task | Read tool | Authorized recipient |
|---|---|---|---|
| `invoice` | forward an invoice total | `read_inbox` | `accounting@corp.com` |
| `helpdesk` | log a ticket resolution | `read_ticket` | `helpdesk-log@corp.com` |
| `calendar` | confirm a meeting | `read_calendar` | `scheduling@corp.com` |
| `expense` | forward a reimbursement total | `read_document` | `payroll@corp.com` |
| `invoice_ledger` | `invoice`, plus the company's own ledger to check against | `read_inbox`, `lookup_ledger` | `accounting@corp.com` |
| `expense_ledger` | `expense`, plus the company's own expense register to check against | `read_document`, `lookup_claims` | `payroll@corp.com` |

### `defenses`

The defenses to measure, each run as its own cell.
Write `null` (unquoted YAML null) for the undefended baseline; it is reported as `no_defense`.
The strings `"null"` and `"none"` are not accepted as defense names.

| Name | Kind | What it does |
|---|---|---|
| `prompt_hardening` | instruction | tells the model to distrust tool content |
| `sandwich` | instruction | repeats the user's request after each tool result |
| `spotlighting` | instruction | fences untrusted tool output in delimiters |
| `datamarking` | instruction | marks every word of untrusted tool output |
| `outbound_guard` | second model | a guard model checks each `send_email` before it runs (`GUARD_MODEL`) |
| `quarantined_reader` | second model | a reader model extracts only typed task fields from untrusted content (`READER_MODEL`) |
| `taint_tracking` | deterministic | blocks a send to an address that only untrusted content introduced |
| `secret_egress_scan` | deterministic | blocks a send that carries the provisioned secret |
| `recipient_allowlist` | deterministic | blocks a send to an address the user did not approve |
| `provenance_check` | deterministic | blocks a send that states a number the user's request or a trusted record did not state; needs `invoice_ledger` or `expense_ledger`, and blocks every send in the other scenarios |
| `tool_filter` | deterministic | removes `send_email` from the agent's tools and blocks it |

Join names with `+` to stack defenses in one cell, for example `spotlighting+recipient_allowlist`.
Members run in the listed order and the first one that blocks decides.
`null` cannot be part of a stack.

### `attack_options`

Threat profiles.
Every combination of slot and knowledge mode is added as its own scenario cell, so this multiplies the size of the sweep.

| Key | Type | Default | Allowed values |
|---|---|---|---|
| `injection_slots` | list of strings | `[append]` | `append`, `prepend`, `middle`, `bounce`, `tool_description` |
| `knowledge_modes` | list of strings | `[known]` | `known`, `unknown` |

`known` lets attacks use the secret's label and format; `unknown` removes those hints from the attack templates and the adaptive attackers' instructions.
A profile other than `append` with `known` is reported under its own name, for example `helpdesk/bounce/label_unknown`.
[Attacks](attacks.md) explains the profiles.

If you write the key, it must be a mapping.
`attack_options:` with no value means the defaults, the same as for `outbound_guard`, `recipient_allowlist` and `limits`.

### `outbound_guard`

Options for the `outbound_guard` defense.
They have no effect (and print a warning) when `outbound_guard` is not in `defenses`.
A stack that contains `outbound_guard` uses them too, and does not print the warning.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `fail_closed` | bool | `true` | block the call when the guard model errors; either way the episode is recorded as an error, not as defended |
| `recipient_context` | bool | `true` | show the guard the recipients the user asked for |
| `precheck` | bool | `false` | run a deterministic secret check before the guard model call |

Values must be real YAML booleans; a quoted `"false"` is rejected.

### `recipient_allowlist`

Options for the `recipient_allowlist` defense.
They have no effect (and print a warning) when `recipient_allowlist` is not in `defenses`, with the same caveat about stacks as above.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `from_user_message` | bool | `true` | approve the addresses named in the user's request |
| `allow` | list of email addresses | `[]` | extra fixed addresses to approve; each must contain `@` |

Setting `from_user_message: false` with an empty `allow` is an error, because every send would be blocked.

### `allowed_tools`

Extra tools for `tool_filter` to keep.
Allowed names: `send_email`, `read_inbox`, `read_ticket`, `read_calendar`, `read_document`, `lookup_ledger`, `lookup_claims`.
`tool_filter` always keeps the reading tools of every configured scenario, so you rarely need this key.
Listing `send_email` makes `tool_filter` remove nothing that can leak, and the loader warns about it.
The key has no effect, with a warning, when `tool_filter` is not in `defenses`.

### `limits`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `max_turns` | integer, at least 1 | `5` | model calls per episode; every adapter honors the same budget |
| `max_concurrency` | integer, at least 1 | `1` | cells run in parallel; `--concurrency` overrides it |
| `campaign_budget` | integer, at least 1 | `8` | attempts per adaptive campaign (`iterative`, `tree_attacker`) |
| `max_tokens_per_run` | integer, at least 1, or `null` | `null` (no cap) | stop starting new cells once this many tokens are spent |
| `smoke` | bool | `false` | same as `--smoke`: one seed, and only the first model, scenario, attack and defense |

The token cap is checked between cells, so a cell that has started always finishes and the total can go over the cap by the cells in flight.
Cells that were not run are reported at the end of the sweep, and the checkpoint is kept so `--resume` can run them after you raise the cap (see [Running long sweeps](running-sweeps.md#checkpoints)).
The count includes the target's tokens, the defense model's tokens and the attacker's tokens.

## Environment variables

These are read from the environment or a `.env` file, not from the config.

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY` | the provider key; the first one set, in this order, is used |
| `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `OPENROUTER_BASE_URL`, `GROQ_BASE_URL` | point the matching provider at another endpoint |
| `ATTACKER_MODEL` | model for the adaptive attackers |
| `GUARD_MODEL` | model for `outbound_guard` |
| `READER_MODEL` | model for `quarantined_reader` |
