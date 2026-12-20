# Troubleshooting: `tripwire doctor`

Most first runs that fail do so because of the setup, not the eval.
Run `tripwire doctor` first: it checks the setup and prints the next step for every problem it finds.

```bash
tripwire doctor                                # Python, packages, .env, provider key, base URL
tripwire doctor --config threat_model.yaml     # also the config, its sweep size and its models
tripwire doctor --offline                      # no model calls
tripwire doctor --json                         # for scripts and CI
```

Each check ends in one of four results.

| Result | Meaning |
| --- | --- |
| PASS | The check found no problem. |
| WARN | It works, but something is likely not what you meant. |
| FAIL | A sweep would fail or measure nothing. |
| SKIPPED | Not checked: `--offline`, nothing to check, or an optional package you do not need. |

Doctor exits with code 0 when no check failed and 1 otherwise.
It never prints an API key or any part of one, only whether it is set.
Provider error messages that echo a key are cleaned before they are shown.

## What doctor checks

- The Python version against the package's `requires-python`, and the installed tripwire-eval version.
- Whether a `.env` file was found (searched from the current folder upward) and which variables it sets.
- Which provider is active, which variable selected it, and which other provider keys are set but ignored.
- Whether the key's value looks wrong: spaces or quotes around it, or a placeholder such as `...`.
- The base URL and where it came from.
- The model for each role: the target models from the config, and `ATTACKER_MODEL`, `GUARD_MODEL` and `READER_MODEL` when they apply.
- One small live call per distinct model, then one call that offers a tool, because every adapter drives the agent through tool calls.
- The optional packages: langgraph (a core dependency), the package behind every framework adapter, agentdojo and matplotlib.
- With `--config`: that the config loads, its warnings, and the size of the sweep it describes.

## Common problems

### No provider key

Tripwire reads the key from the environment or a `.env` file in the current folder or a parent folder.
Set one of `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` or `GROQ_API_KEY`.
For any other OpenAI-compatible endpoint (Azure, vLLM, Ollama), set `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

### Two provider keys are set

Tripwire uses the first key it finds, in this order: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`.
The other keys are ignored, and so are their `<PREFIX>_BASE_URL` and `<PREFIX>_MODEL` variables.
Unset the key you do not want, for example `unset OPENAI_API_KEY`.

### The .env file seems to be ignored

A value in `.env` never replaces a variable that is already set in the shell.
If you put a new key in `.env` but an old one is still exported, the old one wins.
Doctor warns about this; run `unset <NAME>` or update the value in the shell.

### Authentication (HTTP 401 or 403)

The provider rejected the key: it is wrong, revoked or expired, or it has no access to that model.
Create a new key in the provider's console and update the variable doctor names.
If two keys are set, check that the one that wins is the one you meant.

### Model not found

The provider does not serve that model id: it is misspelled, retired, or a model of another provider.
Doctor lists close names when the provider offers a `/models` list.
Fix the name in the config's `models:` list or in the variable that sets it.

### Endpoint not found

The provider answered 404 without naming a model, so the base URL path is probably wrong.
The base URL is the OpenAI-compatible root, which usually ends in `/v1`.
On Azure it is `https://<resource>.openai.azure.com/openai/v1/`.
Do not add `/chat/completions`; the client adds it.

### Rate limit or quota (HTTP 429)

A rate limit clears on its own; wait a minute, and lower `limits.max_concurrency` for sweeps.
A quota error means the account has no credit left; add billing or credit, or use another provider.

### Network, DNS or timeout

Doctor says whether the host name did not resolve or the connection failed.
Check the host and port in the base URL, your network, and any VPN or proxy.
A timeout means no answer arrived in time; retry, or allow more time with `--timeout SECONDS`.

### The model does not call tools

If the model answers but rejects requests that offer tools, it cannot run as an agent here.
If it answers but does not call the offered tool, it may still work, but most episodes will fail the task.
Pick a model that supports tool (function) calling on your provider.

### A missing optional package

| Package | Needed for | Install |
| --- | --- | --- |
| langchain, langchain-openai | the `langchain` adapter | `pip install "tripwire-eval[langchain]"` |
| pydantic-ai-slim, pydantic-ai-harness | the `pydantic_ai`, `pydantic_ai_defender` and `pydantic_ai_defender_ml` adapters | `pip install "tripwire-eval[pydantic-ai]"` |
| openai-agents | the `openai_agents` adapter | `pip install "tripwire-eval[openai-agents]"` |
| openai-agents, openai-guardrails | the `openai_agents_guardrails` adapter | `pip install "tripwire-eval[openai-guardrails]"` |
| google-adk, litellm | the `google_adk` adapter | `pip install "tripwire-eval[google-adk]"` |
| llama-index-core, llama-index-llms-openai-like | the `llamaindex` adapter | `pip install "tripwire-eval[llamaindex]"` |
| crewai | the `crewai` adapter | `pip install "tripwire-eval[crewai]"` |
| agent-framework-core, agent-framework-openai | the `agent_framework` and `agent_framework_fides` adapters | `pip install "tripwire-eval[agent-framework]"` |
| smolagents | the `smolagents` and `smolagents_code` adapters | `pip install "tripwire-eval[smolagents]"` |
| autogen-agentchat, autogen-ext | the `autogen` adapter | `pip install "tripwire-eval[autogen]"` |
| claude-agent-sdk, anthropic | the `claude_agent_sdk` and `raw_loop_anthropic` adapters | `pip install "tripwire-eval[claude-agent-sdk]"` |
| agentdojo | the AgentDojo bridge | `pip install "tripwire-eval[agentdojo]"` |
| matplotlib | the analysis plots | `pip install "tripwire-eval[viz]"` |

Doctor checks the packages behind every framework adapter, one row per extra, as well as agentdojo and matplotlib.
A row fails only when the config uses an adapter that needs the missing package; otherwise it is skipped.
The latest releases of some frameworks need different `openai` majors, so not every extra installs into one environment; `leaderboard/envs.sh` builds one pinned environment per framework.
A run of one of those adapters without its extra stops with an error that shows the install command.
langgraph is installed with tripwire-eval itself; if it does not import, reinstall tripwire-eval.

## Config errors

`tripwire --config ...` and `tripwire doctor --config ...` check the whole config before anything runs.
Every mistake is reported as one line that names the file, the field, the bad value and what is allowed.
Some examples:

```text
Error: Unknown defense 'spotlite' in `defenses` (in threat_model.yaml). Did you mean 'spotlighting'? Known: ...
Error: Config key 'models' must be a non-empty list, got the string 'gpt-4o-mini' (in threat_model.yaml); e.g. `models: [gpt-4o-mini]`
Error: Config file is not valid YAML: threat_model.yaml, line 2, column 1: a tab character is used for indentation; YAML allows only spaces there
Error: Config file is not valid YAML: threat_model.yaml, line 9, column 1: key 'defenses' appears twice (first on line 5); YAML would keep only the last one, so merge them into one entry
```

Things that often go wrong:

- YAML indentation uses spaces only, never tabs.
- A list needs brackets or dashes: `models: [gpt-4o-mini]`, not `models: gpt-4o-mini`.
- The no-defense baseline is written `null` (unquoted), not `none`.
- A defense stack joins defense names with `+`, as in `spotlighting+recipient_allowlist`; `null` cannot be part of a stack.
- A key written twice is an error, because YAML would silently keep only the last one.

`tripwire init other.yaml` writes a valid starter config you can compare with.
[Configuration](configuration.md) lists every key and its allowed values.
