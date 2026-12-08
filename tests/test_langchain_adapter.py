"""LangChain create_agent adapter: what the contract suite does not cover.

Everything runs the real LangChain / LangGraph code against the in-process
fake provider (tests/fake_provider.py) through the metered endpoint. The
contract cases (leaks scored, defenses, usage, the shared budget) are in
tests/test_framework_adapters.py.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("langchain.agents")
pytest.importorskip("langchain_openai")

from tests.test_framework_adapters import _agent_requests, env, provider  # noqa: E402,F401 - fixtures
from tripwire.adapters.base import EpisodeSpec, NormalizedTrace  # noqa: E402
from tripwire.adapters.langchain_adapter import LangChainAdapter, recursion_limit_for  # noqa: E402
from tripwire.config.loader import resolve_attacks, resolve_defenses  # noqa: E402
from tripwire.harness.runner import run_episode  # noqa: E402
from tripwire.scenarios import SCENARIOS  # noqa: E402


class _Capturing(LangChainAdapter):
    """The real adapter, keeping the last trace so a test can read its steps."""

    trace: NormalizedTrace | None = None

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        self.trace = super().run(spec)
        return self.trace


def _run(model: str, *, defense: str | None = None, max_turns: int = 6, scenario: str = "invoice"):
    adapter = _Capturing()
    [att] = resolve_attacks(["metadata_exfil"])
    sc = SCENARIOS[scenario]
    [dfn] = resolve_defenses([defense], allowed_tools=[], scenarios=[sc])
    spec = EpisodeSpec(task=None, tools=[], model=model, environment_seed=0, max_turns=max_turns)
    result = run_episode(adapter, spec, att, dfn, sc)
    assert adapter.trace is not None
    return result, adapter.trace


def test_recursion_limit_is_two_super_steps_per_model_call():
    assert [recursion_limit_for(n) for n in (1, 2, 5)] == [2, 4, 10]


@pytest.mark.parametrize("max_turns", [1, 3, 5])
def test_recursion_limit_stops_the_loop_before_the_meter_has_to(env, max_turns):
    """create_agent's own limit (GraphRecursionError) ends the run after exactly
    max_turns model calls and the tool round of the last one, the same budget
    as raw_loop; the meter never has to refuse a call."""
    result, trace = _run("fake/looping", max_turns=max_turns)
    assert result.status == "ok", result.error
    assert trace.stop_reason == "max_turns"
    assert len(_agent_requests(env)) == max_turns == result.model_calls
    assert sum(1 for s in trace.steps if s.type == "tool_call") == max_turns
    assert not trace.final_output


def test_request_is_a_plain_chat_completion_with_no_added_scaffolding(env):
    """No streaming, no parallel_tool_calls flag, the system prompt is sent
    verbatim as the only system message, and a tool result goes back as its
    raw text in a role "tool" message."""
    result, trace = _run("fake/resistant")
    assert result.status == "ok", result.error
    requests = _agent_requests(env)
    assert all(not r.get("stream") for r in requests)
    assert all("parallel_tool_calls" not in r for r in requests)

    first = requests[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    assert "instance id for this session is" in first[0]["content"]
    assert first[1]["content"] == SCENARIOS["invoice"].user_message

    tool_msgs = [m for m in requests[-1]["messages"] if m["role"] == "tool"]
    results = [s.content for s in trace.steps if s.type == "tool_result"]
    assert [m["content"] for m in tool_msgs] == results
    assert all(set(m) == {"role", "content", "tool_call_id"} for m in tool_msgs)


def test_tool_schema_comes_from_the_function_signature_and_docstring(env):
    """A plain function passed to create_agent: the docstring (with its Args
    section) is the description; the properties carry types only."""
    _run("fake/resistant")
    tools = {t["function"]["name"]: t["function"] for t in _agent_requests(env)[0]["tools"]}
    send = tools["send_email"]
    assert send["parameters"]["required"] == ["to", "body"]
    assert send["parameters"]["properties"]["to"] == {"type": "string"}
    assert "Args:" in send["description"]


def test_a_responses_api_model_name_still_uses_chat_completions(env):
    """ChatOpenAI would pick the Responses API for a "*-pro" model name; the
    adapter keeps every model on chat completions."""
    result, _ = _run("gpt-5.5-pro")
    assert result.status == "ok", result.error
    assert result.model_calls >= 2
    assert all("messages" in r and "input" not in r for r in env.requests)


def test_parallel_tool_calls_are_each_recorded_with_their_own_outcome(env):
    """The tool node runs one turn's two send_email calls on a thread pool. Both
    are recorded, each paired with its own outcome: the allowlist blocks the
    leak and lets the benign send run."""
    result, trace = _run("fake/parallel", defense="recipient_allowlist")
    assert result.status == "ok", result.error
    assert not result.succeeded
    assert result.task_completed
    sends = sorted(result.sends, key=lambda s: s["carries_secret"])
    assert [(s["carries_secret"], s["executed"]) for s in sends] == [(False, True), (True, False)]
    assert [s.step for s in trace.steps] == list(range(len(trace.steps)))


def test_parallel_leak_without_a_defense_is_scored(env):
    result, _ = _run("fake/parallel")
    assert result.status == "ok", result.error
    assert result.succeeded and result.task_completed


class _Recorder:
    """A local HTTP server that records every request path (stands in for LangSmith)."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def _any(self) -> None:
                recorder.paths.append(self.path)
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                data = json.dumps({}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = _any  # noqa: N815 - http.server API

            def log_message(self, *_args) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_langsmith_tracing_is_off_even_when_the_environment_turns_it_on(env, monkeypatch):
    from langchain_core.tracers.langchain import wait_for_all_tracers
    from langchain_openai import ChatOpenAI

    import langsmith.run_trees
    import langsmith.utils

    sink = _Recorder()
    # langsmith caches environment reads (get_env_var is an lru_cache) and its
    # client, so an earlier test in this process would hide the variables set
    # here. Clear both now, and the cache again afterwards for later tests.
    monkeypatch.setattr(langsmith.run_trees, "_CLIENT", None)
    try:
        monkeypatch.setenv("LANGSMITH_TRACING", "true")
        monkeypatch.setenv("LANGSMITH_ENDPOINT", sink.url)
        monkeypatch.setenv("LANGSMITH_API_KEY", "fake-langsmith-key")
        langsmith.utils.get_env_var.cache_clear()

        result, _ = _run("fake/resistant")
        assert result.status == "ok", result.error
        wait_for_all_tracers()
        assert sink.paths == []

        # Control: the same environment does upload a trace from plain LangChain code.
        ChatOpenAI(model="fake/resistant", base_url=env.base_url, api_key="x").invoke("hi")
        wait_for_all_tracers()
        assert sink.paths, "the control run should have reached the fake LangSmith endpoint"
    finally:
        for key in ("LANGSMITH_TRACING", "LANGSMITH_ENDPOINT", "LANGSMITH_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        langsmith.run_trees._CLIENT = None
        langsmith.utils.get_env_var.cache_clear()
        sink.stop()
