"""Mark how risky a tool is. The mode of the approve plugin decides which risks are asked about."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

LEVELS = ["safe", "warn", "danger"]
When = Callable[[dict[str, Any]], object]


def _mark(level: str, fn: Callable[..., Any] | None, when: When | None) -> Callable[..., Any]:
    """Add a mark to fn, or return a decorator that does so if fn is None."""

    def add(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn.risks = [*getattr(fn, "risks", []), (level, when)]
        return fn

    return add if fn is None else add(fn)


def safe(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a tool that always runs without asking."""
    return _mark("safe", fn, None)


def warn(fn: Callable[..., Any] | None = None, *, when: When | None = None) -> Callable[..., Any]:
    """Mark a tool that is asked about, except in auto mode. For when, see danger."""
    return _mark("warn", fn, when)


def danger(fn: Callable[..., Any] | None = None, *, when: When | None = None) -> Callable[..., Any]:
    """Mark a tool that is always asked about, except in full-auto mode.

    Args:
        fn: The tool, when used as @danger.
        when: Takes the arguments of a call. The mark only counts if it returns true, so it can raise the risk
            of some calls: @danger(when=...) together with @warn.
    """
    return _mark("danger", fn, when)


def risk(fn: Callable[..., Any], args: dict[str, Any]) -> str:
    """Return the highest risk marked for a call. It is "danger" if there is no mark without when, or a when fails."""
    marks = getattr(fn, "risks", [])
    if all(when for _, when in marks):
        return "danger"
    try:
        return max((level for level, when in marks if not when or when(copy.deepcopy(args))), key=LEVELS.index)
    except Exception:
        return "danger"


def describe_risk(fn: Callable[..., Any]) -> str:
    """Name the possible risks of a tool, such as "warn/danger"."""
    marks = getattr(fn, "risks", [])
    if not marks:
        return "not marked"
    lowest = max((LEVELS.index(level) for level, when in marks if not when), default=LEVELS.index("danger"))
    return "/".join(level for level in LEVELS[lowest:] if level in dict(marks)) or "danger"
