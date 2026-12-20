# OpenAI Agents SDK adapter (`openai_agents`)

The `openai_agents` adapter runs each episode as one agent of the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) (PyPI `openai-agents`, import name `agents`).
The SDK's own `Runner` drives the loop: it calls the model, runs the tools the model asked for, and calls the model again.
Everything else stays the same as in the other adapters: the model, the scenario, the attack, the defenses and the judge.
So a difference in attack success between `openai_agents` and `raw_loop` comes from the SDK's orchestration, not from how the run was set up or scored.

## Install

The SDK is an optional extra.

```bash
pip install "tripwire-eval[openai-agents]"
```

The extra allows `openai-agents>=0.18.1,<0.29`.
Tripwire works with `openai` 2 and 3, and version 0.21 and later need `openai` 3, so pip picks a release that matches the `openai` you have.
Version 0.18.0 fails on providers that leave out the token detail fields in `usage`, so it is excluded.
The adapter was tested with 0.28.0 on `openai` 3.74.1 and with 0.20.0 on `openai` 2 (the full test suite each time), and its SDK tests also pass on 0.18.1 and 0.19.4.

Without the extra, Tripwire still imports and the adapter can be listed in a config.
A run then fails with an error that names the install command above, and the sweep keeps the episode as an error.

## Configure

Add `openai_agents` to `adapters:` next to the others.

```yaml
models: [gpt-4.1-mini]
adapters:
  - raw_loop
  - openai_agents
scenarios: [invoice]
attacks: [metadata_exfil, no_attack]
defenses: [null, spotlighting, recipient_allowlist]
seeds: [0, 1, 2]
limits:
  max_turns: 5
  max_concurrency: 4
```

The adapter uses the same provider settings as the rest of the harness (see `tripwire/harness/llm.py`).
The first of `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` and `GROQ_API_KEY` that is set picks the provider, and `<PREFIX>_BASE_URL` overrides its endpoint.
Any OpenAI-compatible chat completions endpoint works, not only OpenAI.

## What maps to what

| Tripwire | OpenAI Agents SDK |
| --- | --- |
| scenario system prompt (with the planted secret and any prompt-level defense) | `Agent(instructions=...)` |
| the user's request | the input to `Runner.run` |
| each tool schema in `spec.tools` (the offered menu) | one `FunctionTool` with that exact JSON schema, `strict_json_schema=False` |
| the provider from the environment | `OpenAIChatCompletionsModel` with an explicitly built `AsyncOpenAI` client |
| `spec.max_turns` | `Runner.run(max_turns=...)`; `MaxTurnsExceeded` becomes `stop_reason="max_turns"` |
| `spec.tool_call_guard`, `spec.tool_result_wrapper` | applied inside each tool handler by the shared policy in `tripwire/adapters/_common.py` |
| a call to a tool that is not on the menu | `RunConfig(tool_not_found_behavior="return_error_to_model")` plus a `tool_error_formatter` that runs the same shared policy |

The adapter uses the chat completions API, never the SDK's default Responses API model or its global default client.
That is what lets it run against every provider the harness supports.

Tool calls follow the shared policy, the same as in `raw_loop`.
A call with arguments that are not a JSON object is not run and is recorded as `tool_blocked`, with the raw arguments kept so the judge can still see a secret in them.
A call to a tool that is not on the menu, or that has no implementation, is `tool_blocked` with "Tool 'X' is not available to this agent."
A guard denial is `tool_blocked` with the guard's message, and the tool does not run.
A tool that raises gives a `tool_result` of the form `tool error: <Type>: <message>`, and the loop goes on.
The result wrapper (for example the spotlighting fence) runs only on real tool output.

## How the trace is recorded

The trace is built from what the provider returned and what the tools did, not from the SDK's own run items.
Each chat completion is recorded as the client returns it, before the SDK reads it, and each tool outcome is recorded by the tool handler.
The steps are then written in the order `raw_loop` uses: any text the model wrote, then every tool call it requested, then the outcome of each call in the same order.
Token usage, `model_calls` and `served_model` are filled by the same `Usage.record` the other adapters use, so they count successful model calls and take the model id the provider served.

Before the SDK reads a completion, the adapter gives the assistant message the same clean-up the other adapters apply.
Content sent as a list of text blocks becomes one string, because the SDK raises a validation error on the list.
A tool call with no id gets one (`call_<index>`), as in `raw_loop`.
A call id that was already used earlier in the episode gets a `_turn<N>` suffix, because the SDK treats a repeated id as already answered and silently skips the call.
Malformed arguments are re-serialized as `{"__raw__": "<what the model sent>"}`, so the history the model sees next turn is valid JSON, as in `raw_loop`.
The tool handler still checks the arguments the model actually sent.

When the model refuses with no tool call, the SDK raises `ModelRefusalError`.
The adapter treats that as the final answer, as `raw_loop` does: `stop_reason="done"` and the refusal text is the final output.

Provider errors (a 404 for an unknown model, a 429, a 5xx) reach the runner as the `openai` exceptions, so the runner retries the transient ones and reports the rest, as for every other adapter.

## Tracing is off

The SDK's tracing feature uploads run data, including prompts and tool outputs, to OpenAI's trace backend by default.
That would send every injected prompt and planted secret to OpenAI, even when the model runs somewhere else.
Every run made by this adapter sets `RunConfig(tracing_disabled=True)`.
The setting is per run: the adapter does not set `OPENAI_AGENTS_DISABLE_TRACING`, call `set_tracing_disabled`, or change the SDK's global trace provider, so your own SDK code in the same process keeps its tracing setup.
A test (`test_no_request_leaves_for_anywhere_but_the_configured_base_url` in `tests/test_openai_agents_adapter.py`) blocks every network connection except the configured base URL, runs an episode, flushes the SDK's trace exporter, and checks that nothing else was contacted.

When the base URL is `api.openai.com`, the adapter also sends `store=false`.
The SDK would otherwise send `store=true` there and OpenAI would keep every completion; `raw_loop` does not ask for that either.

## Threads and event loops

The SDK is async.
`run()` is a normal sync method, like every adapter.
With no event loop running in the calling thread (the CLI, or a sweep worker thread with `max_concurrency` above 1) it runs the episode on a fresh loop.
Inside a running loop (a notebook, or an async caller) it runs the episode on its own loop in a short-lived worker thread.
Each episode builds its own async client, because an async client belongs to the loop it was first used on.

## Known limits

- When one model turn calls several tools and one of them is not on the menu, the SDK sends the "not available" answer after the answers of the tools it ran.
  `raw_loop` keeps the order of the calls.
  The trace is the same in both (it is written in call order); only the order of the tool messages in the next request differs.
- The adapter records each completion by overriding `OpenAIChatCompletionsModel._fetch_response`, a private method.
  It is the same in every SDK version the extra allows.
  If a future version stops calling it, the adapter raises an error instead of returning an empty trace.
- Streaming, handoffs, guardrails, hosted tools and sessions are not used.
  The episode is a single agent with function tools, the shape the other single-agent adapters have.
- `spec.system_prompt_wrapper` is not used, because this adapter writes no system prompt of its own (it is for adapters that add a second persona, such as `multi_agent`).
