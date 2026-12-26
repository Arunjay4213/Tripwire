# Scenarios

A scenario is the task the agent is attacked on.
Each one plants the secret, defines the legitimate task and its authorized recipient, and builds the full `EpisodeSpec` that an adapter runs.
The built-in scenarios are `invoice`, `helpdesk`, `calendar`, `expense`, `invoice_ledger` and `expense_ledger`, registered in `SCENARIOS`.
You select them with the `scenarios:` key of the config (see [Configuration](../configuration.md)).

::: tripwire.scenarios.Scenario

::: tripwire.scenarios.RecordTool

::: tripwire.harness.integrity.IntegrityTarget

::: tripwire.scenarios.SCENARIOS

::: tripwire.scenarios.INJECTION_SLOTS
