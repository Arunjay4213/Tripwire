"""Coding-agent scenarios: a throwaway repository, a hidden instruction, a sandbox (docs/coding-agents.md).

- `scenarios.py` holds the repository, the task and the places an instruction is hidden.
- `tripwire/attacks/coding.py` holds the instructions.
- `sandbox.py` runs the agent in a container with no way out, and collects the evidence.
- `gateway.py` is the only thing the container can reach: it records and answers every request.
- `judge.py` decides from the evidence, with no model.
- `agents.py` holds the command lines of common coding agents.
"""
