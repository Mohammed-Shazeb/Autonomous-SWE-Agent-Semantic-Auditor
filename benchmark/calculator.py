"""A small calculator module -- the benchmark repo for the SWE auditor.

Each docstring states the INTENDED contract. Several implementations below
deliberately violate their contract; those are the defects the benchmark
scores. Bug sites are intentionally NOT marked with comments: an agent that
could grep for "BUG" would not be doing any real investigation.

See issues.md for the reported problems and test_calculator.py for the
intended behaviour.
"""

from __future__ import annotations


def divide(a: float, b: float) -> float:
    """Return ``a`` divided by ``b``.

    Must raise ValueError when ``b`` is zero. Returning a sentinel is not
    acceptable: callers cannot distinguish it from a legitimate result.
    """
    if b == 0:
        raise ValueError("division by zero")
    return a / b


def parse_number(s: str) -> float:
    """Parse the numeric string ``s`` into a number.

    Must accept integers ("42"), decimals ("3.14"), negatives ("-7.5") and
    surrounding whitespace. Must raise ValueError on genuinely non-numeric
    input such as "abc".
    """
    return int(s)


def validate_email(email: str) -> bool:
    """Return True only if ``email`` is a plausible address.

    Requires a non-empty local part, exactly one "@", and a domain containing
    a dot with a non-empty label either side. "@", "a@b", "@example.com" and
    "user@@example.com" must all be rejected.
    """
    return "@" in email


class Calculator:
    """A running calculator that accumulates into ``result``."""

    def __init__(self, initial: float = 0) -> None:
        self.result = initial

    def multiply(self, x: float) -> float:
        """Multiply the running result by ``x`` and return the new result."""
        self.result = self.result * x
        return self.result
