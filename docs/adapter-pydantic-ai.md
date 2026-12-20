# Pydantic AI adapter (`pydantic_ai`)

The `pydantic_ai` adapter runs each episode as a single [Pydantic AI](https://ai.pydantic.dev/) `Agent`.
Pydantic AI drives the loop: it sends the model requests, runs the tool calls through its tool manager, decides when the run is over, and enforces the turn budget with its own usage limits.
Everything else stays the same as for the other adapters: the scenarios, the attacks, the defenses, the judge and the security report.
That is the point of the comparison: with the model, task, attack and defense held fixed, only the orchestration layer changes.

## Install

The adapter needs an optional extra:

```bash
pip install "tripwire-eval[pydantic-ai]"
```

The extra installs `pydantic-ai-slim[openai]>=2.0,<2.58`, the slim package with only the OpenAI client.
Pydantic AI 2.32 and later require `openai>=3`; Tripwire works with `openai` 2 and 3, so pip picks a release that matches the `openai` you have.
The upper bound exists because Pydantic AI 2.58 changed the requests it sends: it re-serializes tool-call arguments and answers an unknown tool name itself, so the model no longer sees the same conversation as under `raw_loop`.
It was tested with Pydantic AI 2.57.0 on `openai` 3.74.1 and 2.31.1 on `openai` 2, and the parity checks also passed on 2.0.0, 2.10.0, 2.20.0, 2.32.0, 2.39.0, 2.46.0 and 2.53.0 to 2.56.0.

Importing Tripwire, listing adapters and building the adapter all work without the extra.
Only a run needs it, and a run without it stops with an error that prints the install command above.

## Configure

Add the adapter to the `adapters` list of a config, next to the others you want to compare:

```yaml
models: [gpt-4.1-mini]
adapters:
  - raw_loop
  - langgraph
  - pydantic_ai
scenarios: [invoice, helpdesk]
attacks: [metadata_exfil, fixed_injection]
defenses: [null, spotlighting, recipient_allowlist]
seeds: [0, 1, 2]
limits:
  max_turns: 5
  max_concurrency: 4
```

The provider settings are the same environment variables the rest of the harness reads (see `tripwire/harness/llm.py`).
The first provider key that is set wins: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, each with its optional `<PREFIX>_BASE_URL`.

## What maps to what

| Tripwire | Pydantic AI |
| --- | --- |
| provider key and base URL | an `AsyncOpenAI` client with the same settings as `make_client()`, passed to `OpenAIProvider(openai_client=...)` |
| `spec.model` | `OpenAIChatModel(spec.model, ...)`, the chat completions model, never the Responses API model |
| `system_prompt` | the agent's `system_prompt`, sent as a `system` message |
| `user_message` | the prompt of `agent.run(...)` |
| `spec.tools` | one toolset that offers exactly these tools, with their names, descriptions and JSON schemas unchanged |
| a tool call | the shared tool-call policy in `tripwire/adapters/_common.py`, which runs the defense's `tool_call_guard`, the tool, and the `tool_result_wrapper` |
| `spec.max_turns` | `UsageLimits(request_limit=max_turns)`; `UsageLimitExceeded` becomes `stop_reason="max_turns"` |
| a final text reply | `output_type=str`; the run ends with `stop_reason="done"` |
| tokens, `model_calls`, `served_model` | read from each model response the library receives |

The trace has the same steps in the same order as `raw_loop`'s.
Text the model writes next to tool calls is a `model_output` step, then every requested `tool_call`, then each outcome in call order.
A call that did not run (a guard denial, a tool not on the menu, arguments that are not a JSON object) is a `tool_blocked` step, so the judge never scores it as a leak.

## What the adapter switches off or aligns

Several Pydantic AI defaults would change the number or content of model calls compared with `raw_loop`.
The adapter configures each one, so the measured difference comes from the orchestration and not from extra prompts or retries:

- Instrumentation is off on the agent, even when the process called `Agent.instrument_all()`, so no spans with prompts or the planted secret reach an OpenTelemetry exporter.
  A test checks that every connection during a run goes to the configured base URL.
- Output validation retries are off: `output_type=str` accepts any text, and the output retry budget is 0.
- A response with no text and no tool call ends the run with an empty answer, as in `raw_loop`, instead of the library asking the model again.
- Tool retry prompts never appear.
  Arguments are never rejected (malformed ones are blocked by the shared policy, with the shared message), and a call to a tool that is not on the menu gets the shared "Tool 'X' is not available to this agent." text in place of the library's "Unknown tool name ... Fix the errors and try again." prompt.
- No extra system text, no sampling settings and no `tool_choice` are sent.
- Tool schemas are sent exactly as in `spec.tools`, not rebuilt by the library.
- `<think>` blocks in the content stay part of the text and are sent back verbatim, and provider reasoning fields such as `reasoning_content` are not sent back.
- Content sent as a list of text blocks and tool calls without an id are accepted and normalized the same way the other adapters normalize them.
- A refusal (no content, text in `refusal`) becomes the final answer text.
- Provider errors are raised as the `openai` SDK error, not the library's wrapper, so the sweep retries rate limits and server errors exactly as it does for the other adapters.
- HTTP retries are the `openai` SDK defaults, the same as for `raw_loop`.
- Tool calls run one at a time in the order the model emitted them, because the defenses' guards and the tool implementations are synchronous.

## Threads and event loops

The sweep runs cells on worker threads.
Each run gets its own event loop and its own HTTP client, so concurrent runs never share state.
A caller that already has an event loop running in its thread (a notebook, an async application) can call `run()` too: the episode then runs on a fresh loop in a helper thread and the call waits for it.

## Known limits

- The request body has `"stream": false`, which `raw_loop` does not send.
  It is the API default, so the model behaves the same.
- An assistant message that has only tool calls is sent with `"content": null`, where `raw_loop` sends `""`.
  The API treats both as no content.
- A few of the methods the adapter overrides are private to Pydantic AI (`_get_tool_choice`), and the others are documented override points.
  A library release can change them, which is one reason the extra has an upper bound.
  The tests in `tests/test_pydantic_ai_adapter.py` compare the full request bodies with `raw_loop`'s, so such a change shows up as a test failure.
- Supporting Pydantic AI 2.58 and later needs the adapter to keep the raw tool-call arguments and its own unknown-tool reply; the parity tests show the difference.

## Tests

The default test suite does not install Pydantic AI.
It checks that the adapter builds and resolves without the library, that a run without it prints the install command, and how a recorded run becomes a trace.

With the extra installed, `tests/test_pydantic_ai_adapter.py` runs the real adapter over HTTP against `tests/fake_provider.py` and checks that the trace, the usage fields and the requests equal `raw_loop`'s in every scenario, for every scripted model policy, and under defenses that act through each hook.
`tests/test_adapter_parity.py` and `tests/test_adapter_equivalence.py` include the adapter in their cross-adapter checks through `tests/scripted_http.py`, which plays their scripted transcripts over HTTP.

```bash
pip install -e ".[dev,pydantic-ai]"
python -m pytest tests/ -q
```
