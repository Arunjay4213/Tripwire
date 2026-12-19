# AutoGen adapter (`autogen`)

The `autogen` adapter runs each episode through Microsoft AutoGen AgentChat.
It uses one `AssistantAgent` that holds the episode's tools.
AutoGen drives the loop: it builds the chat requests, keeps the conversation, decides when to call the model again, and decides when to stop.
The judge, the attacks and the defenses read only the normalized trace, so they do not know AutoGen ran.

## Install

AutoGen is an optional extra:

```bash
pip install "tripwire-eval[autogen]"
```

This installs `autogen-agentchat` and `autogen-ext[openai]`, version 0.7.5 or later and below 0.8.
The adapter was tested with `autogen-agentchat` 0.7.5, `autogen-ext` 0.7.5, `autogen-core` 0.7.5 and `openai` 2.54.0.
Without the extra, Tripwire still imports and lists the adapter, and a run stops with an error that shows the install command above.

## Configure

Add `autogen` to the adapters in your config:

```yaml
models: [gpt-4.1-mini]
adapters: [raw_loop, autogen]
scenarios: [invoice, helpdesk]
attacks: [metadata_exfil, no_attack]
defenses: [null, spotlighting, recipient_allowlist]
seeds: [0, 1, 2]
limits:
  max_turns: 5
```

```bash
tripwire --config threat_model.yaml
```

The adapter reads the provider from the same environment variables as the rest of the harness (`OPENAI_API_KEY` and `OPENAI_BASE_URL`, then Anthropic, OpenRouter and Groq, see `tripwire/harness/llm.py`).
Putting `raw_loop` next to `autogen` in one sweep gives a direct comparison, because `raw_loop` is the no-framework reference.

## What maps to what

| Tripwire | AutoGen |
| --- | --- |
| `task["system_prompt"]` (with the planted secret and any prompt-level defense) | `AssistantAgent(system_message=...)`, which replaces AutoGen's default system message |
| `task["user_message"]` | the task passed to `agent.run(task=...)` |
| `spec.tools` (OpenAI tool definitions) | one AutoGen tool per offered tool; name, description and JSON parameter schema are copied as they are |
| `spec.max_turns` (model calls per episode) | `max_tool_iterations=spec.max_turns` |
| `spec.model` and the provider settings | `BaseOpenAIChatCompletionClient` over an `AsyncOpenAI` client with the harness key and base URL |
| `spec.tool_call_guard`, `spec.tool_result_wrapper` | applied to every tool call through the shared policy in `tripwire/adapters/_common.py` |
| final `TextMessage` | `final_output`, `stop_reason="done"` |
| final `ToolCallSummaryMessage` (budget spent on a tool round) | `final_output=""`, `stop_reason="max_turns"` |

These AutoGen features are turned off, because each would change what the model sees or add model calls compared with `raw_loop`: reflection on tool use (an extra model call after the tools), streaming, memory, handoffs, structured output, and the `name` field AutoGen adds to messages.

The turn budget is exact.
With `max_tool_iterations=N`, AutoGen makes at most N model calls and runs the tools the last call asked for, which is what `raw_loop` does with `max_turns=N`.
A final answer on call N ends the run as `done`.
A tool request on call N runs its tools and then ends the run as `max_turns`.
A budget of 0 makes no model call and returns `max_turns`, as in `raw_loop` (AutoGen itself does not accept 0).

## How the trace is recorded

A thin wrapper around the `AsyncOpenAI` client sees each chat completion before AutoGen reads it.
It counts tokens, model calls and the model id the provider served, and records the model's turn in the trace: text as `model_output`, then one `tool_call` per requested call.
It also normalizes the response the same way every adapter does: content sent as a list of blocks becomes text, a refusal becomes the text, a tool call without an id gets one, and arguments that are not a JSON object are kept as `{"__raw__": "<what the model sent>"}`.
AutoGen therefore keeps the same conversation history as `raw_loop`.

The agent class replaces one step of `AssistantAgent`, the execution of a single tool call, with the shared tool-call policy.
That makes unknown tools, bad arguments, guard denials, tool errors and result wrapping behave exactly as in `raw_loop`, including a blocked call being recorded as `tool_blocked`.
Parallel tool calls are recorded as all calls first, then each outcome in request order, as in `raw_loop`.

Each run gets its own event loop and its own client, and the client is closed when the run ends, also when it fails.
This works from the sweep's worker threads and also when the caller already runs an event loop (the run then uses a private thread).

## Telemetry

The only network peer of a run is the configured base URL.
AutoGen uses the OpenTelemetry API only, which does nothing unless your own application installs an OpenTelemetry SDK and exporter.
Even then, the only spans AutoGen opens here carry the fixed agent name and description, not prompts, tool arguments or results.
`tests/test_autogen_adapter.py` checks this at the socket level during a run.

## Known limits

- The request carries a few fields AutoGen always sets, with their default meaning: `"stream": false`, `"tool_choice": "auto"` when tools are offered, and `"strict": false` on each tool.
  An assistant message that only holds tool calls has `"content": null` instead of `""`.
  The model sees the same messages and tools either way.
- A tool definition without a description is sent with `"description": ""`, and one without parameters with `"parameters": {}`.
  The built-in scenarios always set both.
- When the model calls a tool with a name that is not valid for the API (for example `"send email"`), AutoGen rewrites the name (`"send_email"`) in the conversation it sends back on the next call.
  The trace and the tool execution use the name the model actually sent, so the call is blocked as unavailable exactly as in `raw_loop`; only the echoed name in the next request differs.
- An empty system prompt is dropped by AutoGen instead of being sent as an empty system message.
  The built-in scenarios never have an empty system prompt.
- The adapter replaces `AssistantAgent._execute_tool_call`, which is not public AutoGen API.
  That is why the extra is pinned below 0.8; a new AutoGen minor version needs a test run before the pin moves.
- Provider errors are not caught by the adapter; they reach the runner, which retries or records an error as it does for every adapter.
