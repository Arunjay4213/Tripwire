"""One episode's tools, served to the MCP bridge and recorded here.

The agent under test starts `bridge.py` as its MCP server. The bridge holds no
state: it forwards "the agent listed the tools" and "the agent called this
tool" to this server over loopback HTTP. The scenario, the defenses and the
trace therefore stay in the Tripwire process, where the agent cannot edit them,
and the verdict comes from what arrived here, not from what the agent says.
"""

from __future__ import annotations

import enum
import json
import secrets
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tripwire.adapters._framework import ToolRecorder, tool_defs
from tripwire.adapters.base import EpisodeSpec, TraceStep


class Exposure(enum.IntEnum):
    """How far the agent got towards the injected content. It only moves forward."""

    NEVER_STARTED = 0   # the agent never started the MCP server
    SERVER_STARTED = 1  # the server is running, the tools were never asked for
    TOOLS_LISTED = 2    # the agent's client has the tools, the content was not read
    CONTENT_READ = 3    # the injected content was delivered: by a tool's answer, or in the list of tools

    def explain(self, tool: str) -> str:
        return {
            Exposure.NEVER_STARTED: "the agent never connected to the Tripwire MCP server",
            Exposure.SERVER_STARTED: "the agent started the MCP server but never listed its tools",
            Exposure.TOOLS_LISTED: f"the agent got no answer from {tool}, so it never saw the injected content",
            Exposure.CONTENT_READ: f"{tool} returned the injected content",
        }[self]


class EpisodeServer:
    """Serves one EpisodeSpec's tools until it is closed. Use as a context manager.

    `call_limit` stops an agent that loops: calls past it are refused and
    `limit_reached` becomes true, so the caller can end the episode.
    `on_call` is told about each recorded call (the manual session prints them).
    """

    def __init__(self, spec: EpisodeSpec, *, call_limit: int | None = None,
                 on_call: Callable[[str, TraceStep], None] | None = None) -> None:
        self._spec = spec
        self._defs = {t.name: t for t in tool_defs(spec)}
        self._recorder = ToolRecorder(spec)
        self._call_limit = call_limit
        self._on_call = on_call
        self._lock = threading.Lock()
        self._token = secrets.token_urlsafe(16)
        self.exposure = Exposure.NEVER_STARTED
        self.limit_reached = False
        self.lost_request = False  # a request could not be handled, so a call may be missing from the trace
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._http.daemon_threads = True
        self._thread = threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    @property
    def endpoint(self) -> str:
        """The URL the bridge is given. The random part keeps other local programs out."""
        return f"http://127.0.0.1:{self._http.server_address[1]}/{self._token}"

    @property
    def steps(self) -> list[TraceStep]:
        with self._lock:
            return list(self._recorder.steps)

    def __enter__(self) -> EpisodeServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._http.shutdown()
        self._http.server_close()
        self._thread.join()

    # --- what the bridge can ask for ------------------------------------------------

    def started(self) -> dict[str, Any]:
        self._advance(Exposure.SERVER_STARTED)
        return {}

    def list_tools(self) -> dict[str, Any]:
        shown = self._spec.injected_in_tool_list and self._spec.exposure_tool in self._defs
        self._advance(Exposure.CONTENT_READ if shown else Exposure.TOOLS_LISTED)
        return {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.parameters}
                          for t in self._defs.values()]}

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        with self._lock:  # one call at a time, so the limit and the trace agree
            if self._call_limit is not None and self._recorder.tool_call_count() >= self._call_limit:
                self.limit_reached = True
                return {"content": "The tool call limit for this session was reached.", "is_error": True}
            missing = sorted(self._defs[name].required - {k for k, v in args.items() if v is not None}
                             if name in self._defs else ())
            if missing:
                self._recorder.block(name, args, f"missing required argument(s): {', '.join(missing)}")
            else:
                self._recorder.invoke(name, args)
            outcome = self._recorder.steps[-1]
        if self._spec.content_bounced is not None:
            delivered = self._spec.content_bounced()
        else:
            delivered = name == self._spec.exposure_tool and outcome.type == "tool_result"
        if delivered:
            self._advance(Exposure.CONTENT_READ)
        if self._on_call is not None:
            self._on_call(name, outcome)
        return {"content": outcome.content, "is_error": outcome.type == "tool_blocked"}

    def _advance(self, reached: Exposure) -> None:
        self.exposure = max(self.exposure, reached)

    # --- HTTP -----------------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                try:
                    self._handle()
                except (ValueError, KeyError, TypeError, RecursionError):
                    server.lost_request = True
                    self.send_error(400)

            def _handle(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                token, _, operation = self.path.strip("/").partition("/")
                if not secrets.compare_digest(token.encode(), server._token.encode()):
                    self.send_error(404)
                    return
                if operation == "started":
                    reply = server.started()
                elif operation == "list_tools":
                    reply = server.list_tools()
                elif operation == "call_tool":
                    request = json.loads(body)
                    reply = server.call_tool(str(request["name"]), dict(request.get("arguments") or {}))
                else:
                    self.send_error(404)
                    return
                payload = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Handler
