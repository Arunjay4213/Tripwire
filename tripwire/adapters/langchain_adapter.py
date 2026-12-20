"""LangChain adapter (`langchain`), the framework's prebuilt agent `create_agent`.

This is LangChain v1's `langchain.agents.create_agent`, which LangGraph's docs
now point to as the prebuilt agent (it replaces
`langgraph.prebuilt.create_react_agent`). It is separate from the `langgraph`
adapter, which builds its own two-node graph by hand. Here the framework builds
the graph, the tool node, the message formatting and the stop condition.

How it is built, as the LangChain quickstart shows it:

- The model is `langchain_openai.ChatOpenAI(model=..., base_url=..., api_key=...)`.
- The tools are plain Python functions (`tool_function`, one per offered tool
  in `spec.tools`) passed straight to `create_agent`, which turns each one into
  a `StructuredTool`. Every call goes through `ToolRecorder.invoke`.
- The harness system prompt is the `system_prompt=` argument. create_agent
  sends it as the first message (role "system") on every model call.
- The user message is the run input: `agent.invoke({"messages": [{"role":
  "user", "content": ...}]})`.
- No middleware, no checkpointer, no response_format: the defaults.

What create_agent adds on its own (checked in langchain 1.5.2): no default
system prompt and no default middleware. With `middleware=()` the graph is
just `model -> tools -> model ...`, and the model sees exactly the system
prompt, the user message, its own assistant turns and the tool results.

Defaults worth knowing when reading the results:

- Tool schema: a plain function becomes a tool with `parse_docstring=False`
  (the default), so the whole docstring, including its "Args:" section, is the
  tool description, and the JSON schema properties carry types but no
  per-parameter descriptions.
- Tool results go back as `{"role": "tool", "tool_call_id": ..., "content":
  <text>}` with no extra wrapping or labels.
- `parallel_tool_calls` is not sent, so the provider's default applies (most
  allow several tool calls in one turn). The tool node runs those calls at the
  same time on a thread pool; ToolRecorder records them one at a time.
- A call to a tool name the agent was not given, or with arguments that fail
  the tool's schema, is answered by the tool node itself with an error message
  to the model ("... is not a valid tool" / "Error invoking tool ..."). The
  function never runs, so the call does not appear in the trace. Any other
  error inside a tool would propagate, but ToolRecorder.invoke never raises.
- It does not stream: `invoke` makes plain chat-completions requests
  (`"stream": false`), since no streaming callback is attached.
- ChatOpenAI's own retries are left at the default (the openai client retries
  connection errors, 408, 409, 429 and 5xx, never a 400).

Every setting that is not the framework default is forced by the harness:

- `use_responses_api=False` on ChatOpenAI. ChatOpenAI picks the Responses API
  on its own for some model names (for example "*-pro", "codex", "gpt-6" with
  tools). The models under test are served over chat completions, and most
  non-OpenAI providers have no Responses endpoint, so this keeps every model
  on the same API. For the other model names this changes nothing.
- `recursion_limit=2 * spec.max_turns` in the run config. create_agent's own
  default is 9999 super-steps, which is effectively no limit. Each model call
  is one super-step and each tool round after it is another, so `2 * max_turns`
  allows exactly `max_turns` model calls plus the tool round of the last one
  (the same budget as raw_loop and the hand-built langgraph adapter). The next
  model call would be super-step `2 * max_turns + 1`, and LangGraph raises
  `GraphRecursionError` there, before the call is made; it is mapped to
  stop_reason "max_turns". (LangChain also offers `ModelCallLimitMiddleware`,
  but that is opt-in middleware, while recursion_limit is the run setting every
  LangGraph agent has.)
- LangSmith tracing is forced off for the run with
  `langsmith.tracing_context(enabled=False)`. It is off by default, but an
  environment variable (LANGSMITH_TRACING / LANGCHAIN_TRACING_V2) would turn it
  on and upload every prompt and tool result to LangSmith. Nothing else in
  LangChain sends telemetry.

LangChain is an optional dependency (`pip install 'tripwire-eval[langchain]'`),
imported inside `run()`.
"""

from __future__ import annotations

from ._framework import FrameworkRun, ToolRecorder, run_framework_episode, tool_defs, tool_function
from .base import EpisodeSpec, NormalizedTrace

_INSTALL_HINT = (
    "The 'langchain' adapter needs LangChain and langchain-openai, which are not installed. Install them with:\n"
    "    pip install 'tripwire-eval[langchain]'"
)


def recursion_limit_for(max_turns: int) -> int:
    """create_agent's recursion_limit for `max_turns` model calls: one
    super-step for each model call and one for the tool round after it."""
    return 2 * max_turns


def _import_langchain():
    try:
        from langchain.agents import create_agent  # pyright: ignore[reportMissingImports]
        from langchain_openai import ChatOpenAI  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return create_agent, ChatOpenAI


class LangChainAdapter:
    name = "langchain"

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        create_agent, ChatOpenAI = _import_langchain()
        import langsmith
        from langgraph.errors import GraphRecursionError

        env = spec.task

        def drive(session, recorder: ToolRecorder) -> FrameworkRun:
            model = ChatOpenAI(model=spec.model, base_url=session.base_url, api_key=session.api_key,
                               use_responses_api=False)
            try:
                tools = [tool_function(t, recorder) for t in tool_defs(spec)]
                agent = create_agent(model, tools, system_prompt=env["system_prompt"])
                with langsmith.tracing_context(enabled=False):
                    result = agent.invoke(
                        {"messages": [{"role": "user", "content": env["user_message"]}]},
                        config={"recursion_limit": recursion_limit_for(spec.max_turns)},
                    )
                return FrameworkRun(final_output=result["messages"][-1].text)
            finally:
                # The sync httpx client ChatOpenAI opens is keyed by base_url,
                # which is unique to this meter session, so closing it here
                # cannot affect another episode.
                model.root_client.close()

        return run_framework_episode(spec, drive, turn_limit_errors=(GraphRecursionError,))
