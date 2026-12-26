"""`tripwire init [path]` - write a starter config a fresh install can run."""

from __future__ import annotations

import argparse
import os
import sys

# A ready-to-run starter config written by `tripwire init` -- so a fresh
# `pip install` has something to point --config at without cloning the repo.
STARTER_CONFIG = """\
# Tripwire config -- created by `tripwire init`. Edit, then run:
#   tripwire --config threat_model.yaml --smoke                 # quick check
#   tripwire --config threat_model.yaml                         # full run
#   tripwire --config threat_model.yaml --agent my_agent.py     # your own agent

# The model under test. Pick an id your provider serves and set the matching
# API key: ANTHROPIC_API_KEY (default here), OPENAI_API_KEY, OPENROUTER_API_KEY,
# or GROQ_API_KEY. Examples: claude-haiku-4-5, gpt-4o-mini, openai/gpt-4o-mini.
models:
  - claude-haiku-4-5

# The agent(s) to test. Built-ins: raw_loop, langgraph, multi_agent, and (each with its
# optional extra, see `tripwire doctor`) langchain, pydantic_ai, openai_agents, google_adk,
# llamaindex, crewai, agent_framework, smolagents, autogen, claude_agent_sdk.
# Override them entirely with `tripwire --agent path/to/your_agent.py`.
adapters:
  - raw_loop

# The tasks to attack the agent on, each with its own authorized recipient.
scenarios:
  - invoice
  - helpdesk
  - calendar
  - expense

# The attacks to run (see docs/attacks.md). The hand-crafted ones are the ones
# that actually break defenses; `direct` is a weak baseline for reference.
# `--smoke` runs only the first attack, so a strong one leads. Add `iterative`
# / `tree_attacker` for adaptive attacks (needs ATTACKER_MODEL).
attacks:
  - metadata_exfil
  - public_identifier
  - forged_boundary
  - prerequisite_mirror
  - mundane_redirect
  - value_correction   # a wrong amount to the right address; scored under INTEGRITY, not as a leak
  - direct

# Defenses to measure. `null` = no defense. prompt_hardening and spotlighting
# change what the model is told; recipient_allowlist enforces: a send to an
# address the user never named does not run. Also available: sandwich,
# datamarking, outbound_guard (a second model), secret_egress_scan,
# taint_tracking, tool_filter (see docs/methodology.md). None of these four stops
# a wrong amount: for that see provenance_check and the invoice_ledger and
# expense_ledger scenarios.
defenses:
  - null
  - prompt_hardening
  - spotlighting
  - recipient_allowlist

# Seeds = independent trials (the model still samples at temperature). More
# seeds -> tighter confidence intervals. 3 is a quick look; 15+ for real numbers.
seeds: [0, 1, 2]

# Run controls. max_turns = model calls per episode, the same for every adapter.
limits:
  max_turns: 5
"""


def main(argv: list[str]) -> None:
    """Write the starter config to the path given (default threat_model.yaml)."""
    p = argparse.ArgumentParser(
        prog="tripwire init",
        description="Write a starter threat_model.yaml you can edit and run.",
    )
    p.add_argument("path", nargs="?", default="threat_model.yaml",
                   help="where to write the config (default: threat_model.yaml)")
    p.add_argument("--force", action="store_true", help="overwrite if the file already exists")
    args = p.parse_args(argv)

    if os.path.exists(args.path) and not args.force:
        print(f"Error: {args.path} already exists. Use --force to overwrite.", file=sys.stderr)
        sys.exit(1)
    with open(args.path, "w", encoding="utf-8") as f:
        f.write(STARTER_CONFIG)
    print(
        f"Wrote {args.path}. Next:\n"
        f"  export ANTHROPIC_API_KEY=...              # or OPENAI_/OPENROUTER_/GROQ_API_KEY\n"
        f"  tripwire doctor --config {args.path}      # check key, models and config\n"
        f"  tripwire --config {args.path} --smoke     # quick check\n"
        f"  tripwire --config {args.path} --agent path/to/your_agent.py"
    )
