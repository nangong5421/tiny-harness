"""Save chats as files, and read them again."""

from __future__ import annotations

import contextlib, json, os, time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .core import Message, Plugin

CHATS = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state", "tiny", "chats")


def make_log(path: Path, about: dict[str, Any], written: int = 0) -> tuple[Plugin, Callable[[list[Message], str], str]]:
    """Save a chat as JSON lines: first about, then every message, as soon as the next step starts.

    Args:
        path: File to create when there is something to save.
        about: What to write in the first line.
        written: Number of messages in the file that the chat continues.

    Returns:
        A plugin that saves. Put it first, so that it sees the messages before other plugins change them.
        A function to call after each turn with the history and the note. It returns the note, or why saving failed.
    """
    details, problem = {}, ""

    def write(lines: list[dict[str, Any]]) -> None:
        nonlocal problem
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            new = not path.exists()
            with open(
                os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600),
                "a",
                encoding="utf-8",
                errors="backslashreplace",
            ) as f:
                for line in [about, *lines] if new else lines:
                    f.write(
                        json.dumps(
                            {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **line}, ensure_ascii=False, default=str
                        )
                        + "\n"
                    )
        except OSError as e:
            problem = f"[the chat is not saved] {type(e).__name__}: {e}"

    def before_model(messages: list[Message]) -> None:
        nonlocal written
        if messages[written:]:
            write([{**m, **details.pop(i, {})} for i, m in enumerate(messages[written:], written)])
        written = len(messages)

    def after_model(reply: Message) -> None:
        details[written] = {k: reply[k] for k in ("finish_reason", "usage") if k in reply}  # run() leaves these out

    def end_turn(history: list[Message], note: str) -> str:
        before_model(history)  # also forgets the messages of a dropped turn, which stay in the file
        if note:
            write([{"note": note, "messages": len(history)}])  # read_chat leaves out the ones after that
        details.clear()
        return note or problem

    return {"before_model": before_model, "after_model": after_model}, end_turn


def read_chat(name: str) -> tuple[Path, list[Message]]:
    """Read a chat that make_log saved. Return its file and its history.

    Args:
        name: The file, or "last" for the latest chat that was started in this folder.
    """
    path = Path(name).expanduser()
    if name == "last":
        for path in sorted(CHATS.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            with open(path, encoding="utf-8") as f, contextlib.suppress(ValueError):  # empty if the disk was full
                if json.loads(f.readline()).get("folder") == os.getcwd():
                    break
        else:
            raise ValueError("no chat was started in this folder")
    with open(path, encoding="utf-8") as f:
        about, *lines = map(json.loads, f)
    if not isinstance(about, dict) or "folder" not in about:
        raise ValueError(f"{path} is not a chat that tiny saved")
    history = []
    for line in lines:
        if "role" in line:
            history.append({k: v for k, v in line.items() if k not in ("time", "finish_reason", "usage")})
        else:
            del history[line.get("messages", len(history)) :]
    return path, history
