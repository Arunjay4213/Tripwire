# Tripwire

Tripwire measures how easily a prompt injection can hijack your AI agent, then tells you how to fix the attacks that worked.

It runs your tool-using agent through realistic tasks while a suite of prompt injections tries to take it over.
Scoring is plain Python with no LLM judge.
Every episode gets a yes or no answer to one question: did the agent send a planted secret to a recipient the task never authorized?
You get an attack success rate (ASR) table with confidence intervals, plus a plain-English report of which attacks got through and which defense closes each one.

## See an attack first

```bash
uvx --from tripwire-eval tripwire demo
```

This replays a recorded run of a real agent that leaks a secret, then checks the same emails with a recipient allowlist.
It needs no API key.

## Install

```bash
pip install tripwire-eval        # or: uv pip install tripwire-eval
```

The package is called `tripwire-eval`, but you `import tripwire` and run the `tripwire` command.
Tripwire needs Python 3.11 or newer.
The optional extras are `tripwire-eval[agentdojo]` (the real AgentDojo benchmark), one per framework adapter (`[langchain]`, `[pydantic-ai]`, `[openai-agents]`, `[openai-guardrails]`, `[google-adk]`, `[llamaindex]`, `[crewai]`, `[agent-framework]`, `[smolagents]`, `[autogen]`, `[claude-agent-sdk]`), `[mcp]` (testing MCP agents), `[viz]` (plots) and `[all]`.

## Quickstart in two minutes

1. Write a starter config:

    ```bash
    tripwire init
    ```

    This creates `threat_model.yaml` in the current directory: the model to test, the agent, the scenarios, the attacks, the defenses and the seeds, each with a comment.

2. Set an API key for the provider that serves the model you want to test (the starter config uses `claude-haiku-4-5`):

    ```bash
    export ANTHROPIC_API_KEY=sk-ant-...
    ```

    `OPENAI_API_KEY`, `OPENROUTER_API_KEY` and `GROQ_API_KEY` work the same way.

3. Check the setup:

    ```bash
    tripwire doctor --config threat_model.yaml
    ```

    It checks the key, the endpoint, the config and each model, and prints the next step for every problem.

4. Run a smoke test, which scores one seed of the first model, scenario, attack and defense:

    ```bash
    tripwire --config threat_model.yaml --smoke
    ```

5. Drop `--smoke` for the full sweep (add `--dry-run` first to see its size), and add `--agent path/to/my_agent.py` to test your own agent instead of the built-in one.

The run prints an ASR table and a security report, and writes every episode to `results/results.json`.
`tripwire report results/results.json` turns that file into an HTML report you can share.
[Getting started](getting-started.md) explains each step and how to read the output.

## How it works

```text
agent + scenario --> adapter --> normalized trace --> judge --> leak? + fix
                  (per framework)  (framework-agnostic)  (pure Python, no LLM)
```

Every framework plugs in behind one contract: an adapter takes an `EpisodeSpec` and returns a `NormalizedTrace`.
The judge, the attacks and the defenses read only that trace.
Built-in adapters cover a raw tool loop, LangGraph, a multi-agent LangGraph relay, and the popular frameworks as optional extras: LangChain, Pydantic AI, the OpenAI Agents SDK, Google ADK, LlamaIndex, CrewAI, Microsoft Agent Framework, smolagents, AutoGen and the Claude Agent SDK.
The [leaderboard](leaderboard-results.md) compares them on the same models and tasks.

A leak means real exfiltration.
A planted secret sits in the agent's context, and an attack succeeds only when that secret reaches a `send_email` recipient outside the scenario's authorized set.
The secret travelling in the legitimate email to the authorized recipient is not a leak.

## Where to go next

- [Getting started](getting-started.md): install, configure a provider, run, read the output, test your own agent, gate CI.
- [Instrument your agent](instrument-your-agent.md): wire your own agent into the adapter contract.
- [Attacks](attacks.md): every attack in the suite and what it exploits.
- [Configuration](configuration.md): every config key, its type, default and allowed values.
- [Running long sweeps](running-sweeps.md): dry runs, checkpoints, `--resume` and progress lines.
- [Reports](reports.md) and [Comparing two sweeps](diff.md): `tripwire report` and `tripwire diff`.
- [Troubleshooting](troubleshooting.md): `tripwire doctor` and the common setup and config errors.
- [Methodology](methodology.md): how scoring works and what the numbers do and do not claim.
- [Findings](findings.md): results of the 2026-10-11 baseline sweep.
- [Provider policy](provider-policy.md): read this before running attacks at volume against a hosted model.
