"""Test any MCP-capable agent without adapter code (see docs/mcp-agents.md).

- `episode_server.py` holds one episode's tools and records every call, in the Tripwire process.
- `bridge.py` is the MCP server the agent starts; it forwards each request to the episode server.
- `launch.py` turns an agent's command line template into a command for one episode.
- `tripwire/agent_process.py` runs that command and names how it ended.
- `tripwire/adapters/mcp_adapter.py` puts them behind the normal adapter contract.
"""
