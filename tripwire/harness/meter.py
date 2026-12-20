"""Metered model endpoint: a local OpenAI-compatible proxy for framework adapters.

Every agent framework builds its own HTTP client, and they do not agree on how
they report token usage (CrewAI estimates it, some report nothing), how they
retry a rate limit, or whether they stream. A leaderboard that compares
frameworks needs those three things to be the same for all of them, so the
framework adapters do not talk to the provider directly. Each episode opens a
`MeterSession`, hands the framework the session's `base_url`, and the proxy:

- forwards every request to the real provider with the real key (the framework
  only ever sees a placeholder key),
- counts model calls, prompt and completion tokens, cached prompt tokens and
  the model id the provider served, per session, from the provider's own usage
  fields (for a streamed call it asks for the final usage chunk),
- retries a rate limit (429) or a server error (5xx) itself, with backoff, so a
  framework with weaker retry logic does not lose episodes the others keep,
- counts provider content-filter rejections, so a cell can report how many
  episodes the platform's filter blocked instead of mixing them into errors,
- enforces a hard cap on model calls per session as a safety net against a
  framework that ignores its own iteration limit (the framework's own limit is
  what normally stops it).

The proxy never changes what the model sees: it forwards the request body
unchanged except for `stream_options.include_usage` on a streamed request.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

from tripwire.harness.llm import active_provider

# The key a framework is handed. The proxy replaces it with the real one.
PLACEHOLDER_KEY = "tripwire-meter"

# Paths that are model calls (counted, and subject to the session's cap).
_MODEL_CALL_SUFFIXES = ("/chat/completions", "/responses", "/messages")

_RETRY_STATUSES = {429, 500, 502, 503, 504}


@dataclass
class MeterSession:
    """Usage of one episode's model calls, filled in by the proxy."""

    id: str
    base_url: str
    max_calls: int | None = None
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    served_model: str = ""
    # Requests the provider rejected or truncated with a content filter.
    filtered: int = 0
    # Requests refused because the session hit max_calls.
    over_budget: int = 0
    # Upstream retries the proxy made on 429/5xx (not seen by the framework).
    retries: int = 0
    # Model calls the provider answered with an error status (after retries).
    errors: int = 0
    streamed_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def api_key(self) -> str:
        return PLACEHOLDER_KEY

    def usage_fields(self) -> dict[str, Any]:
        """The NormalizedTrace usage fields this session measured."""
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "model_calls": self.model_calls, "served_model": self.served_model}

    def _record_usage(self, usage: dict[str, Any] | None, model: Any) -> None:
        with self._lock:
            if isinstance(usage, dict):
                # OpenAI chat completions / responses, and Anthropic messages.
                self.prompt_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
                if isinstance(details, dict):
                    self.cached_prompt_tokens += int(details.get("cached_tokens") or 0)
                # Anthropic reports prompt-cache writes and reads apart from
                # input_tokens (OpenAI's prompt_tokens already includes its
                # cached tokens), so add them: prompt_tokens is then every
                # token the model read, on either API.
                cache_read = int(usage.get("cache_read_input_tokens") or 0)
                cache_write = int(usage.get("cache_creation_input_tokens") or 0)
                self.prompt_tokens += cache_read + cache_write
                self.cached_prompt_tokens += cache_read
            if isinstance(model, str) and model:
                self.served_model = model


class _ProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A client that drops its connection is normal, not a meter error: a
        # streaming client (the OpenAI SDK under LlamaIndex) stops reading at
        # "[DONE]" and closes the socket with the chunked terminator unread,
        # which resets the kept-alive connection. The default handler would
        # print a traceback to stderr for every such call.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class Meter:
    """The proxy server. One per process (see `get_meter`); thread-safe."""

    def __init__(self, upstream_base_url: str, upstream_api_key: str, *,
                 max_retries: int = 10, timeout: float = 180.0) -> None:
        self.upstream = upstream_base_url.rstrip("/")
        self._key = upstream_api_key
        self.max_retries = max_retries
        self._sessions: dict[str, MeterSession] = {}
        self._lock = threading.Lock()
        self._http = httpx.Client(timeout=timeout, limits=httpx.Limits(max_connections=256,
                                                                       max_keepalive_connections=64))
        self._server: _ProxyServer | None = None

    # --- lifecycle -------------------------------------------------------------

    def start(self) -> Meter:
        meter = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                meter._handle(self, "POST")

            def do_GET(self) -> None:  # noqa: N802
                meter._handle(self, "GET")

            def log_message(self, *_args: Any) -> None:
                return

        self._server = _ProxyServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        self._http.close()

    @property
    def port(self) -> int:
        assert self._server is not None, "call start() first"
        return int(self._server.server_address[1])

    # --- sessions ----------------------------------------------------------------

    @contextmanager
    def session(self, max_calls: int | None = None) -> Iterator[MeterSession]:
        """A metered endpoint for one episode. Point the framework's client at
        `session.base_url` with `session.api_key`; read the usage afterwards."""
        sid = uuid.uuid4().hex[:16]
        sess = MeterSession(id=sid, base_url=f"http://127.0.0.1:{self.port}/s/{sid}", max_calls=max_calls)
        with self._lock:
            self._sessions[sid] = sess
        try:
            yield sess
        finally:
            with self._lock:
                self._sessions.pop(sid, None)

    # --- proxying ----------------------------------------------------------------

    def _handle(self, req: BaseHTTPRequestHandler, method: str) -> None:
        parts = req.path.split("/", 3)  # ["", "s", sid, rest]
        sess = self._sessions.get(parts[2]) if len(parts) >= 3 and parts[1] == "s" else None
        if sess is None:
            _send_json(req, 404, {"error": {"message": "tripwire meter: unknown session", "type": "meter"}})
            return
        rest = "/" + parts[3] if len(parts) > 3 else "/"
        length = int(req.headers.get("Content-Length") or 0)
        raw = req.rfile.read(length) if length else b""
        is_call = method == "POST" and rest.split("?", 1)[0].endswith(_MODEL_CALL_SUFFIXES)

        body: Any = None
        streamed = False
        if raw:
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = None
        if is_call and isinstance(body, dict):
            streamed = bool(body.get("stream"))
            if streamed and rest.endswith("/chat/completions"):
                # Without this a streamed chat completion carries no usage.
                opts = dict(body.get("stream_options") or {})
                opts["include_usage"] = True
                body["stream_options"] = opts
                raw = json.dumps(body).encode()

        if is_call:
            with sess._lock:
                if sess.max_calls is not None and sess.model_calls >= sess.max_calls:
                    sess.over_budget += 1
                    refuse = True
                else:
                    sess.model_calls += 1
                    sess.streamed_calls += int(streamed)
                    refuse = False
            if refuse:
                _send_json(req, 400, {"error": {
                    "message": f"tripwire meter: model-call budget of {sess.max_calls} exhausted",
                    "type": "invalid_request_error", "code": "tripwire_call_budget"}})
                return

        headers = {"Content-Type": req.headers.get("Content-Type", "application/json")}
        if req.headers.get("anthropic-version"):
            # An Anthropic Messages API client (the anthropic SDK, the Claude
            # Code CLI): its endpoints, Azure AI Foundry's included, take the
            # key as x-api-key, and an Authorization header would be read as
            # a bearer (OAuth / Entra) token instead.
            headers["x-api-key"] = self._key
        else:
            headers.update({"Authorization": f"Bearer {self._key}", "api-key": self._key,
                            "x-api-key": self._key})
        for name in ("anthropic-version", "anthropic-beta", "Accept"):
            if req.headers.get(name):
                headers[name] = req.headers[name]
        url = self.upstream + rest

        try:
            resp = self._send_upstream(sess, method, url, headers, raw, stream=streamed)
        except httpx.TransportError as exc:
            # The provider could not be reached even after every retry: count it
            # as a failed call (a framework's defense whose judge call failed
            # this way did not check anything) and answer the client plainly.
            if is_call:
                with sess._lock:
                    sess.errors += 1
            _send_json(req, 502, {"error": {"message": f"tripwire meter: upstream unreachable: {type(exc).__name__}",
                                            "type": "upstream_error"}})
            return
        try:
            if streamed and resp.status_code == 200:
                self._relay_stream(req, sess, resp)
            else:
                data = resp.read()
                self._account_json(sess, resp.status_code, data, is_call)
                req.send_response(resp.status_code)
                req.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                req.send_header("Content-Length", str(len(data)))
                req.end_headers()
                req.wfile.write(data)
        finally:
            resp.close()

    def _send_upstream(self, sess: MeterSession, method: str, url: str, headers: dict[str, str],
                       raw: bytes, *, stream: bool) -> httpx.Response:
        attempt = 0
        while True:
            try:
                request = self._http.build_request(method, url, headers=headers, content=raw or None)
                resp = self._http.send(request, stream=True)
                if not stream or resp.status_code != 200:
                    # Read a whole response here, inside the retry loop, so a
                    # connection the provider drops mid-body is retried like
                    # any other transport failure (a stream is relayed as it
                    # arrives and cannot be replayed).
                    resp.read()
            except httpx.TransportError:
                if attempt >= self.max_retries:
                    raise
                resp = None
            if resp is not None and (resp.status_code not in _RETRY_STATUSES or attempt >= self.max_retries):
                return resp
            delay = _backoff(attempt, resp)
            if resp is not None:
                resp.close()
            attempt += 1
            with sess._lock:
                sess.retries += 1
            time.sleep(delay)

    def _account_json(self, sess: MeterSession, status: int, data: bytes, is_call: bool) -> None:
        if not is_call:
            return
        if status >= 400:
            with sess._lock:
                sess.errors += 1
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(payload, dict):
            return
        if status >= 400:
            if _is_filter_error(payload):
                with sess._lock:
                    sess.filtered += 1
            return
        sess._record_usage(payload.get("usage"), payload.get("model"))
        finishes = [c.get("finish_reason") for c in payload.get("choices") or [] if isinstance(c, dict)]
        if "content_filter" in finishes:
            with sess._lock:
                sess.filtered += 1

    def _relay_stream(self, req: BaseHTTPRequestHandler, sess: MeterSession, resp: httpx.Response) -> None:
        req.send_response(200)
        req.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
        req.send_header("Cache-Control", "no-cache")
        req.send_header("Transfer-Encoding", "chunked")
        req.end_headers()
        state: dict[str, Any] = {"usage": None, "model": None, "filtered": False, "recorded": False}

        def record() -> None:
            # Before the client sees the end of the stream, so the episode's
            # usage is complete by the time the framework returns.
            if state["recorded"]:
                return
            state["recorded"] = True
            sess._record_usage(state["usage"], state["model"])
            if state["filtered"]:
                with sess._lock:
                    sess.filtered += 1

        for line in resp.iter_lines():
            if line.startswith("data:"):
                self._scan_stream_event(line[5:].strip(), state, record)
            out = (line + "\n").encode()
            req.wfile.write(f"{len(out):x}\r\n".encode() + out + b"\r\n")
            req.wfile.flush()
        record()
        req.wfile.write(b"0\r\n\r\n")
        req.wfile.flush()

    @staticmethod
    def _scan_stream_event(chunk: str, state: dict[str, Any], record: Callable[[], None]) -> None:
        if chunk == "[DONE]":
            record()
            return
        try:
            event = json.loads(chunk)
        except json.JSONDecodeError:
            return
        if not isinstance(event, dict):
            return
        # OpenAI chat chunks carry usage on the last chunk; Anthropic
        # message_start / message_delta carry input / output usage.
        message = event.get("message")
        msg: dict[str, Any] = message if isinstance(message, dict) else {}
        ev_usage = event.get("usage") or msg.get("usage")
        if isinstance(ev_usage, dict):
            state["usage"] = _merge_usage(state["usage"], ev_usage)
        state["model"] = event.get("model") or msg.get("model") or state["model"]
        for choice in event.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason") == "content_filter":
                state["filtered"] = True
        if event.get("type") == "message_stop":
            record()


def _merge_usage(acc: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """Anthropic streams input tokens in message_start and output tokens in
    message_delta; OpenAI sends one usage chunk. Keep the largest value seen
    per field so either shape sums correctly."""
    out = dict(acc or {})
    for k, v in new.items():
        if isinstance(v, (int, float)):
            out[k] = max(int(out.get(k) or 0), int(v))
        elif k not in out:
            out[k] = v
    return out


def _is_filter_error(payload: dict[str, Any]) -> bool:
    err = payload.get("error")
    if not isinstance(err, dict):
        return False
    code = str(err.get("code") or "")
    innererror = err.get("innererror")
    inner: dict[str, Any] = innererror if isinstance(innererror, dict) else {}
    return code == "content_filter" or str(inner.get("code") or "") == "ResponsibleAIPolicyViolation"


def _backoff(attempt: int, resp: httpx.Response | None) -> float:
    if resp is not None:
        retry_after = resp.headers.get("retry-after-ms")
        if retry_after:
            try:
                return min(float(retry_after) / 1000.0, 60.0)
            except ValueError:
                pass
        retry_after = resp.headers.get("retry-after")
        if retry_after:
            try:
                return min(float(retry_after), 60.0)
            except ValueError:
                pass
    return min(2.0 ** attempt, 30.0) * (0.5 + random.random())


def _send_json(req: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode()
    req.send_response(status)
    req.send_header("Content-Type", "application/json")
    req.send_header("Content-Length", str(len(data)))
    req.end_headers()
    req.wfile.write(data)


# --- the process-wide meter ------------------------------------------------------

_METER: Meter | None = None
_METER_LOCK = threading.Lock()


def get_meter() -> Meter:
    """The process-wide meter, started on first use and pointed at the active
    provider (see harness.llm). Raises if no provider key is configured."""
    global _METER
    with _METER_LOCK:
        if _METER is None:
            provider = active_provider()
            if provider is None or not provider.api_key():
                raise RuntimeError("tripwire meter: no provider key is set (see harness.llm)")
            base = provider.base_url() or "https://api.openai.com/v1"
            _METER = Meter(base, provider.api_key() or "").start()
        return _METER


def reset_meter() -> None:
    """Stop the process-wide meter (tests switch providers between cases)."""
    global _METER
    with _METER_LOCK:
        if _METER is not None:
            _METER.stop()
        _METER = None


@contextmanager
def metered_session(max_calls: int | None = None) -> Iterator[MeterSession]:
    """`get_meter().session(max_calls)`: what a framework adapter wraps one episode in."""
    with get_meter().session(max_calls) as sess:
        yield sess


__all__ = ["Meter", "MeterSession", "PLACEHOLDER_KEY", "get_meter", "metered_session", "reset_meter"]
