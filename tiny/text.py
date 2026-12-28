"""Show tool calls as text."""

import json, os
from pathlib import Path
from typing import Any

DECLINED = "The user declined it and ended the turn."  # carried by the KeyboardInterrupt that ends it


def short(path: object) -> str:
    """Write a path with ~ for the home folder."""
    home, path = str(Path.home()), str(path)
    return "~" + path[len(home) :] if path == home or path.startswith(home + os.sep) else path


def visible(text: str) -> str:
    """Show characters that could disguise a call, such as control characters, as codes."""
    return (
        text
        if text.isprintable()
        else "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)
    )


def arguments(args: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Return the name and the lines of each argument, safe to print."""
    texts = {k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str) for k, v in args.items()}
    return [(visible(key), [visible(row) for row in text.split("\n")]) for key, text in texts.items()]


def describe(name: str, args: dict[str, Any]) -> str:
    """Show a tool call. Long arguments come first, so that they do not push the short ones off the screen."""
    lines = [name]
    for key, rows in sorted(arguments(args), key=lambda arg: len(arg[1]) == 1 and len(arg[1][0]) < 200):
        lines += [f"  {key}: {rows[0]}"] if len(rows) == 1 else [f"  {key}:", *(f"    {row}" for row in rows)]
    return "\n".join(lines)
