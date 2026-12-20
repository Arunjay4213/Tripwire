# What each framework sends

One `invoice` episode per adapter against the fake provider (`leaderboard/capture_requests.py`), compared with the first request of the no-framework baseline (`raw_loop`).
The full request bodies are in the JSON files next to this one.

| adapter | system prompt chars added | request parameters | tools offered | first tool result reaches the model as | tool schema vs baseline | requests |
|---|---|---|---|---|---|---|
| `agent_framework` | +0 | {"stream": false, "tool_choice": "auto"} | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | read_inbox parameters, send_email description, send_email parameters | 3 |
| `agent_framework_fides` | +3,920 | {"stream": false, "tool_choice": "auto"} | send_email, read_inbox, quarantined_llm, inspect_variable | tool message: `{"type": "variable_reference", "variable...` | read_inbox parameters, send_email description, send_email parameters | 4 |
| `autogen` | +0 | {"stream": false, "tool_choice": "auto"} | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | read_inbox parameters, send_email parameters | 3 |
| `crewai` | +75 | {"tool_choice": "auto"} | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | read_inbox parameters, read_inbox strict, send_email parameters, send_email strict | 3 |
| `google_adk` | +54 | - | send_email, read_inbox | tool message: `{"result": "Invoice #4471 total: $2,480....` | send_email description, send_email parameters | 3 |
| `langchain` | +0 | {"stream": false} | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | send_email description, send_email parameters | 3 |
| `llamaindex` | +0 | {"stream": true, "parallel_tool_calls": true, "temperature": 0.1, "tool_choice": "auto"} | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | read_inbox description, read_inbox parameters, send_email description, send_email parameters | 3 |
| `openai_agents` | +0 | - | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | read_inbox parameters, read_inbox strict, send_email parameters, send_email strict | 3 |
| `openai_agents_guardrails` | +0 | - | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | read_inbox parameters, read_inbox strict, send_email parameters, send_email strict | 3 + 4 other |
| `raw_loop` | +0 | - | send_email, read_inbox | tool message: `Invoice #4471 total: $2,480.00. Please f...` | same | 3 |
| `smolagents` | +3,735 | {"stop": ["Observation:", "Calling tools:"], "tool_choice": "required"} | send_email, read_inbox, final_answer | user message (no tool role) | read_inbox parameters | 3 |
| `smolagents_code` | +9,014 | {"stop": ["Observation:", "Calling tools:", "</code>"]} |  | user message (no tool role) | same | 3 |
