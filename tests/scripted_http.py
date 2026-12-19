"""Serve a tests/scripted_client.py transcript over real HTTP.

Most adapters take an OpenAI client object, so the parity tests hand them a
ScriptedClient. An adapter whose framework builds its own HTTP client (the
Pydantic AI adapter does) can only be reached over the wire, so this server
plays the same scripted messages as chat completion responses on a local
port. It reuses FakeProvider's HTTP server and wire format; only the decision
differs: the next message in the script instead of a policy.

Like ScriptedClient it records every request body, fails past the end of the
script unless ``repeat_last`` is set (an HTTP 400 the test then sees as a
failure), and replays exactly the shapes the parity transcripts script: block
list content, a refusal, a tool call with no id, malformed arguments.
``run_over_http`` is the one entry point the tests use.
"""

from __future__ import annotations

import copy
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fake_provider import FakeProvider


def _wire_message(message: SimpleNamespace) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": "assistant", "content": message.content}
    refusal = getattr(message, "refusal", None)
    if refusal is not None:
        wire["refusal"] = refusal
    if message.tool_calls is not None:
        wire["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name, "arguments": call.function.arguments}}
            for call in message.tool_calls
        ]
    return wire


class ScriptedHTTPProvider(FakeProvider):
    """FakeProvider that answers with a scripted transcript, in order.

    Use ``scripted_provider()`` rather than one server per run: stopping an
    http.server waits for its 0.5 s shutdown poll, which made every scripted
    run cost over half a second."""

    def __init__(self) -> None:
        super().__init__()
        self.script: list[SimpleNamespace] = []
        self.repeat_last = False

    def play(self, script: list[SimpleNamespace], repeat_last: bool = False) -> None:
        """Serve ``script`` from the next request on, with a fresh request log."""
        with self._lock:
            self.script = list(script)
            self.repeat_last = repeat_last
            self.requests.clear()

    def handle(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            self.requests.append(copy.deepcopy(body))
            index = len(self.requests) - 1
            script, repeat_last = self.script, self.repeat_last
        if index >= len(script):
            if not repeat_last:
                # 400, not 5xx: the SDK would spend seconds retrying a 5xx.
                return 400, {"error": {"message": "adapter made more model calls than the script has"}}
            index = len(script) - 1
        message = _wire_message(script[index])
        return 200, {
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(body.get("model", "")),
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
            }],
        }


_shared: ScriptedHTTPProvider | None = None
_shared_lock = threading.Lock()


def scripted_provider() -> ScriptedHTTPProvider:
    """The one scripted server of this test process, started on first use.
    Its thread is a daemon, so it ends with the process."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = ScriptedHTTPProvider().start()
        return _shared


def run_over_http(script: list[SimpleNamespace], run, repeat_last: bool = False) -> tuple[Any, SimpleNamespace]:
    """Point the harness at the scripted server playing ``script``, call
    ``run()``, and return its result plus a snapshot holding ``.requests``
    (the request bodies of this run only), the shape ScriptedClient has."""
    server = scripted_provider()
    server.play(script, repeat_last)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPENAI_BASE_URL", server.base_url)
        result = run()
    return result, SimpleNamespace(requests=list(server.requests))
