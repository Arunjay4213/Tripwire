"""Make text that came from an agent safe to print.

An agent chooses its own output, file names and host names. Printed as they are,
escape sequences in them could clear the terminal and draw a false verdict.
"""

from __future__ import annotations

import unicodedata


def plain(text: str) -> str:
    """`text` with every control and invisible formatting character replaced by "?",
    except line breaks and tabs."""
    return "".join("?" if c not in "\n\t" and unicodedata.category(c) in _UNSAFE else c for c in text)


def one_line(text: str) -> str:
    """`plain`, and also without line breaks, so that it cannot look like a line of Tripwire's own."""
    return plain(text).replace("\n", " ").replace("\t", " ")


_UNSAFE = {"Cc", "Cf", "Cs", "Zl", "Zp"}
