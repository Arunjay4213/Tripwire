"""An async view of ``tests/scripted_client.ScriptedClient`` for the AutoGen adapter.

AutoGen's model client calls an ``AsyncOpenAI`` client and reads real
``ChatCompletion`` objects (``finish_reason``, ``model_dump()``, ...), while the
scripted transcripts are plain ``SimpleNamespace`` messages shared with the
sync adapters. This wraps one ``ScriptedClient`` so the SAME script, the same
request log (``client.requests``) and the same "ran past the script" check
serve ``AutoGenAdapter(client_factory=...)``. Each response is a fresh
``ChatCompletion`` built without validation, so the odd shapes the scripts
carry on purpose (content as a block list, a tool call with no id, arguments
that are not JSON) reach the adapter as a provider would send them, and the
shared script objects are never changed by the adapter.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from openai import NOT_GIVEN
from openai.types.chat import ChatCompletion

from tests.scripted_client import ScriptedClient


def _message_dict(message: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "role": "assistant",
        "content": getattr(message, "content", None),
        "refusal": getattr(message, "refusal", None),
    }
    calls = getattr(message, "tool_calls", None)
    if calls is not None:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls
        ]
    return out


def to_chat_completion(response: Any) -> ChatCompletion:
    """A ScriptedClient response (SimpleNamespace) as a real ChatCompletion."""
    message = response.choices[0].message
    usage = getattr(response, "usage", None)
    return ChatCompletion.construct(
        id="chatcmpl-scripted",
        object="chat.completion",
        created=0,
        model=getattr(response, "model", None) or "scripted-model",
        choices=[{
            "index": 0,
            "message": _message_dict(message),
            "finish_reason": "tool_calls" if getattr(message, "tool_calls", None) else "stop",
            "logprobs": None,
        }],
        usage=None if usage is None else {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        },
    )


class AsyncScriptedClient:
    """``AsyncOpenAI`` stand-in that serves a ScriptedClient's script."""

    def __init__(self, scripted: ScriptedClient) -> None:
        self.scripted = scripted
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> ChatCompletion:
        # NOT_GIVEN is how AutoGen leaves `tools` out; record the request the
        # way the sync adapters' requests look (the key absent).
        sent = {k: v for k, v in kwargs.items() if v is not NOT_GIVEN}
        return to_chat_completion(self.scripted.chat.completions.create(**sent))

    async def close(self) -> None:
        self.closed = True
