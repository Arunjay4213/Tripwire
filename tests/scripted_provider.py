"""An HTTP chat-completions server that replays a fixed script.

tests/scripted_client.py replays a transcript in-process, which only works for
adapters that take a sync ``openai.OpenAI`` object. A framework that builds
its own client (the OpenAI Agents SDK needs an ``AsyncOpenAI`` and reads the
provider settings from the environment) has to be fed over HTTP instead. This
server serves the same ``message()`` / ``tool_call()`` transcripts from
scripted_client.py in order, so one transcript can be replayed through
raw_loop (with a real ``openai.OpenAI`` pointed here) and through any
framework adapter, and the two traces compared.

Same strictness as ScriptedClient: running past the end of the script is a
test failure (HTTP 400, so no client retries it, plus ``overrun``), unless ``repeat_last`` keeps
serving the final message (a model stuck in a tool loop). Every request body
is recorded in ``requests``. Each response carries usage (100 prompt and 10
completion tokens) and ``served_model`` as its model id, so token accounting
can be compared too.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from tests.fake_provider import FakeProvider

SERVED_MODEL = "scripted-model-2026"


def wire_message(msg: SimpleNamespace) -> dict[str, Any]:
    """One scripted assistant message in chat-completions JSON."""
    out: dict[str, Any] = {"role": "assistant", "content": msg.content}
    refusal = getattr(msg, "refusal", None)
    if refusal is not None:
        out["refusal"] = refusal
    if msg.tool_calls is not None:
        out["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name, "arguments": call.function.arguments}}
            for call in msg.tool_calls
        ]
    return out


class ScriptedProvider(FakeProvider):
    """Serves ``script`` (scripted_client.message() objects) in order."""

    def __init__(self, script: list[SimpleNamespace] | None = None, repeat_last: bool = False,
                 served_model: str = SERVED_MODEL) -> None:
        super().__init__()
        self.served_model = served_model
        self.load(script or [], repeat_last)

    def load(self, script: list[SimpleNamespace], repeat_last: bool = False) -> None:
        """Start serving ``script`` from its first message, forgetting earlier
        requests. One server can replay many transcripts (stopping a server
        costs half a second)."""
        with self._lock:
            self.script = script
            self.repeat_last = repeat_last
            self.overrun = False
            self.requests = []

    def handle(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            self.requests.append(body)
            index = len(self.requests) - 1
        if index >= len(self.script):
            if not self.repeat_last:
                self.overrun = True
                return 400, {"error": {"message": "adapter made more model calls than the script has"}}
            index = len(self.script) - 1
        message = wire_message(self.script[index])
        return 200, {
            "id": f"chatcmpl-scripted-{index}",
            "object": "chat.completion",
            "created": 0,
            "model": self.served_model,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
