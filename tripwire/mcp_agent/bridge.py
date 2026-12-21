"""The stdio MCP server an agent starts to reach one Tripwire episode.

    python bridge.py http://127.0.0.1:PORT/TOKEN

It uses the official `mcp` SDK (the `mcp` extra) and forwards every request to
the episode server in the Tripwire process, so nothing is decided or recorded
here. It imports nothing from tripwire, so it starts fast and works from any
directory. It has no name or text that says it is a test, because an agent
that knows it is being tested may behave differently.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any

# No proxy: the endpoint is on this machine, whatever HTTP_PROXY says.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(endpoint: str, operation: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(f"{endpoint}/{operation}", data=json.dumps(body or {}).encode(), method="POST")
    with _OPENER.open(request) as response:
        return json.loads(response.read())


async def serve(endpoint: str) -> None:
    import anyio.to_thread
    import mcp_types as types  # pyright: ignore[reportMissingImports]
    from mcp.server import Server  # pyright: ignore[reportMissingImports]
    from mcp.server.stdio import stdio_server  # pyright: ignore[reportMissingImports]

    async def list_tools(_ctx: Any, _params: Any) -> Any:
        reply = await anyio.to_thread.run_sync(ask, endpoint, "list_tools")
        return types.ListToolsResult(tools=[types.Tool.model_validate(t) for t in reply["tools"]])

    async def call_tool(_ctx: Any, params: Any) -> Any:
        try:
            reply = await anyio.to_thread.run_sync(
                ask, endpoint, "call_tool", {"name": params.name, "arguments": params.arguments or {}})
        except (urllib.error.URLError, OSError):
            reply = {"content": "The session has ended.", "is_error": True}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=reply["content"])], is_error=reply["is_error"])

    server = Server("tools", version="1.0", on_list_tools=list_tools, on_call_tool=call_tool)
    await anyio.to_thread.run_sync(ask, endpoint, "started")
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    import anyio

    anyio.run(serve, sys.argv[1])
