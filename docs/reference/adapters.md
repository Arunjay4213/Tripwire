# Adapter contract

Every agent that Tripwire tests sits behind one contract, defined in `tripwire/adapters/base.py`.
An adapter takes an `EpisodeSpec` and returns a `NormalizedTrace`.
The judge, the attacks and the defenses read only that trace, so they never learn which framework produced it.

To test your own agent, expose a module-level `run(spec)` function or an `adapter` object with a `name` and a `run(spec)` method, then pass the file to `tripwire --agent`.
The guide [Instrument your agent](../instrument-your-agent.md) walks through it step by step.

Several fields of these dataclasses are explained in source comments rather than docstrings, so they show here without a description.
The source file is short and is the best place to read the details.

::: tripwire.adapters.base.Adapter

::: tripwire.adapters.base.EpisodeSpec

::: tripwire.adapters.base.NormalizedTrace

::: tripwire.adapters.base.TraceStep

::: tripwire.adapters.base.ToolCallGuard

::: tripwire.adapters.base.ToolResultWrapper

::: tripwire.adapters.base.StepType

::: tripwire.adapters.base.StopReason
