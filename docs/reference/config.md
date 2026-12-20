# Config loading

`load_config` reads a YAML config, validates every key, and returns a `TripwireConfig`.
The CLI calls it for `tripwire --config`.
Every key it accepts is listed in [Configuration](../configuration.md).
The `resolve_*` functions map names to objects and raise `ValueError` on an unknown name, with a "did you mean" hint.

::: tripwire.config.loader.load_config

::: tripwire.config.loader.TripwireConfig

::: tripwire.config.loader.resolve_attacks

::: tripwire.config.loader.resolve_scenarios

::: tripwire.config.loader.resolve_defenses

::: tripwire.config.loader.known_tool_names
