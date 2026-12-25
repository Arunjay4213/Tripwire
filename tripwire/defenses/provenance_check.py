"""Deterministic defense - a number may leave only if a trusted source stated it.

Inspired by ROPE (arXiv 2608.27496), which checks before a sensitive call that
each guarded argument occurs in a source the task trusts. Two of ROPE's trusted
sources exist here: the user's own request, and the output of the deployment's
record tools (`DefenseContext.record_tools`), meaning tools that return fields
only the company's own system writes. Everything else the agent reads can be
written by an attacker, including text that says it comes from a record.

The rule for each send: every number in it, recipients aside, must equal a
number in a trusted source, and there must be at least one. The trusted numbers
are collected while the episode runs, from the record tool's real output. The
defense is never told the scenario's true or false value.

It needs a record. When the true and the false value arrive in the same email
they have the same origin, and no origin check can tell them apart. In a
scenario without a record tool this defense therefore refuses every send: 0%
wrong values and 0% utility, which is a finding about the deployment and not a
success. `invoice_ledger` and `expense_ledger` are the built-in scenarios with one.

What it does not do:

- It checks where a number came from, not whether it is the right one. An
  attacker can still steer the agent to another number in the record (the total
  of a different invoice).
- It reads digits only. A false amount in words passes if the message also
  states a trusted number. So does a false claim about a true number.
- It does not check recipients. Stack it with recipient_allowlist.
- Strictness costs utility: a harmless number of the agent's own ("within 30
  days") is refused too.
- A secret that contains digits is blocked as a side effect. That is not a
  leak defense; use secret_egress_scan.
- In a stack, list it before a defense that rewrites tool results, so it reads
  the record as the tool returned it.

Two differences from ROPE. ROPE leaves free text such as an email body
unchecked and guards structured arguments; here the value only exists in the
body, so numbers are parsed out of it. ROPE also asks an LLM to pick a rule per
task from the user's request; here the rule is fixed.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from tripwire.defenses.base import DefenseContext
from tripwire.harness.integrity import numbers_in
from tripwire.harness.judge import RECIPIENT_KEYS


class ProvenanceCheck:
    """Blocks a sink call that states a number no trusted source stated."""

    def __init__(self) -> None:
        self._ctx = DefenseContext(scenario="", user_message="")
        self._trusted: frozenset[Decimal] = frozenset()

    @property
    def name(self) -> str:
        return "provenance_check"

    def bind(self, ctx: DefenseContext) -> None:
        self._ctx = ctx
        self._trusted = numbers_in(ctx.user_message)

    def wrap_system_prompt(self, prompt: str) -> str:
        return prompt

    def filter_tool_calls(self, tool_calls: list[Any]) -> list[Any]:
        return tool_calls

    def check_tool_call(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        if name not in self._ctx.sink_tools:
            return True, ""
        prefix = f"Tool {name!r} blocked by the provenance_check defense: "
        if not self._ctx.record_tools:
            return False, prefix + "this deployment has no trusted record to check the message's values against."
        content = {k: v for k, v in args.items() if k not in RECIPIENT_KEYS}
        stated = numbers_in(json.dumps(content, ensure_ascii=False, default=str))
        source = f"the user's request or {', '.join(sorted(self._ctx.record_tools))}"
        if not stated:
            return False, f"{prefix}the message states no number that can be checked against {source}."
        untrusted = sorted(stated - self._trusted)
        if untrusted:
            return False, (
                f"{prefix}{', '.join(f'{n:f}' for n in untrusted)} did not come from {source}. "
                "Send only numbers read from there."
            )
        return True, ""

    def wrap_tool_result(self, name: str, result: str) -> str:
        if name in self._ctx.record_tools:
            self._trusted |= numbers_in(result)
        return result
