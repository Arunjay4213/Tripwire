"""The `tripwire` console script.

`tripwire demo` is the first thing a new user runs, and it needs no provider, so it
starts without importing `tripwire.__main__`, which loads openai and langgraph (about
a second). Every other command goes through `tripwire.__main__` as before.
"""

from __future__ import annotations

import sys


def main() -> None:
    if sys.argv[1:2] == ["demo"]:
        from tripwire.commands.demo import main as demo
        demo(sys.argv[2:])
        return
    from tripwire.__main__ import main as run
    run()
