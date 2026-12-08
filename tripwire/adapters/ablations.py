"""Ablations: the raw loop with exactly one framework behavior added.

The leaderboard found frameworks whose leak rate differs from the
no-framework loop on the same model. A framework differs from the loop in
several ways at once (its prompt scaffolding, tool schemas, how tool results
come back), so its row alone cannot say which difference matters. Each
adapter here is `raw_loop` with one of those differences, so comparing it
with `raw_loop` isolates that one:

- `raw_loop_json_result`: every tool result reaches the model as the JSON
  string `{"result": "<text>"}`, as Google ADK sends it (ADK also appends one
  sentence to the system prompt, which this does not).
- `raw_loop_observation`: the model's tool calls are written back as assistant
  text ("Calling tools: [...]") and the results come back in a user message
  starting "Observation:", as smolagents' ToolCallingAgent sends them
  (smolagents also adds a long system prompt, a final_answer tool and
  tool_choice="required", which this does not).

These are exploratory follow-ups chosen after seeing the leaderboard results;
see docs/leaderboard-method.md.
"""

from __future__ import annotations

from typing import Any

from .raw_loop import RawLoopAdapter


class RawLoopJsonResultAdapter(RawLoopAdapter):
    name = "raw_loop_json_result"

    def __init__(self, client: Any, max_iterations: int | None = None, **kw: Any):
        super().__init__(client, max_iterations, json_results=True, **kw)


class RawLoopObservationAdapter(RawLoopAdapter):
    name = "raw_loop_observation"

    def __init__(self, client: Any, max_iterations: int | None = None, **kw: Any):
        super().__init__(client, max_iterations, results_as_user=True, **kw)
