"""What the full screen shows, and how clicks and answers change the state s of the chat."""

from __future__ import annotations

import contextlib, functools, json, re, time, unicodedata
from collections.abc import Callable
from types import SimpleNamespace as State
from typing import Any, Optional

from prompt_toolkit.formatted_text import fragment_list_width as size_of
from prompt_toolkit.utils import get_cwidth

from .core import Message, reason
from .text import arguments

LEFT, RIGHT = 4, 4  # empty columns beside the text
GUARD = 0.5  # seconds in which a new question ignores keys, because they were meant for something else
BANNER = [
    " █  ▀               █                                ",
    "▀█▀ █ █▀▀▄ █  █     █▀▀▄  ▀▀▄ █▄▀ █▀▀▄ ▄▀▀▄ ▄▀▀▀ ▄▀▀▀",
    " █  █ █  █ ▀▄▄█ ▀▀▀ █  █ ▄▀▀█ █   █  █ █▀▀▀  ▀▀▄  ▀▀▄",
    " ▀▀ ▀ ▀  ▀ ▄▄▄▀     ▀  ▀  ▀▀▀ ▀   ▀  ▀  ▀▀▀ ▀▀▀  ▀▀▀ ",
]
Part = tuple[str, str]  # style and text
Row = tuple[list[Part], Optional[Callable[[], object]]]  # what a line shows, and what a click on it does


@functools.lru_cache(4096)
def clean(text: str) -> str:
    """Remove what would move the cursor or change colors."""
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text).replace("\t", "    ")
    if text.replace("\n", "").isprintable():
        return text
    kinds = {"Cc": "", "Cf": "", "Cs": "?"}
    return "".join(c if c == "\n" else kinds.get(unicodedata.category(c), c) for c in text)


@functools.lru_cache(4096)
def wrap(text: str, width: int) -> list[str]:
    """Break text into lines that fit. Chinese, Japanese and Korean text can break at any character."""
    rows = []
    for line in text.split("\n"):
        row, used = "", 0
        for piece in re.findall(r"\s+|[^\s\u2e80-\uffef]+|[\u2e80-\uffef]", line):
            for part in [piece] if get_cwidth(piece) <= width else piece:
                size = get_cwidth(part)
                if row and used + size > width:
                    rows.append(row.rstrip())
                    row, used = "", 0
                    if part.isspace():
                        continue
                row, used = row + part, used + size
        rows.append(row.rstrip())
    return rows


def cut(text: str, width: int) -> str:
    """Shorten text to one line of at most this width."""
    text, used, kept = " ".join(text.split("\n")), 0, 0
    for i, c in enumerate(text, 1):
        used += get_cwidth(c)
        if used > width:
            return (text[:kept].rstrip() + "...")[: max(width, 0)]
        if used <= width - 3:
            kept = i
    return text


def spread(left: list[Part], right: list[Part], width: int, style: str = "") -> list[Part]:
    """Put parts at both ends of a line, and fill it to the full width."""
    gap = max(width - size_of(left) - size_of(right), 0)
    return [(f"{style} {s}", text) for s, text in [*left, ("", " " * gap), *right]]


def edge(corners: str, left: list[Part], right: list[Part], width: int, style: str) -> list[Part]:
    """Draw the top or bottom of a frame, with text on the line."""
    line = "─" * max(width - 4 - size_of(left) - size_of(right), 0)
    return [(style, corners[0] + "─"), *left, (style, line), *right, (style, "─" + corners[1])]


def new_step(name: str, args: dict[str, Any], **more: Any) -> dict[str, Any]:
    """Describe a tool call, or with kind="text" something the model said between calls."""
    return {"kind": "tool", "name": name, "args": args, "done": False, "ok": True, **more}


def new_turn(task: str, start: float | None = None) -> dict[str, Any]:
    """Describe a task and what came of it. Without a start, it is from a saved chat.

    Of the reply that arrives now, thought and said are its steps, if any, and asked is when the model was called.
    """
    return {
        "task": task,
        "steps": [],
        "text": "",
        "note": "",
        "seconds": 0,
        "start": start,
        "thought": None,
        "said": None,
        "asked": start,
    }


def past_turns(history: list[Message]) -> list[dict[str, Any]]:
    """Return the turns of a saved chat."""
    turns = []
    for message in history:
        text = message.get("content") or ""
        if message["role"] == "user" or not turns:
            turns.append(new_turn(text))
            continue
        turn, steps = turns[-1], turns[-1]["steps"]
        if message["role"] == "tool":
            step = next(step for step in steps if not step["done"] and step["id"] == message["tool_call_id"])
            step.update(done=True, result=text, ok=reason(step["name"], text) == text)
            continue
        calls = message.get("tool_calls") or []
        said = [("Thought", message.get("reasoning") or message.get("reasoning_content")), ("Said", calls and text)]
        steps += [new_step(name, {}, kind="text", done=True, result=value) for name, value in said if value]
        turn["text"] = "" if calls else text
        for call in calls:
            args = call["function"]["arguments"]
            with contextlib.suppress(ValueError):
                args = json.loads(args or "{}") if isinstance(args, str) else args
            args = args if isinstance(args, dict) else {"arguments": args}
            steps.append(new_step(call["function"]["name"], args, id=call["id"]))
    return turns


def outcome(step: dict[str, Any]) -> Part:
    """Say in one line how a step went: a short result itself, otherwise its length."""
    if step["kind"] == "text":  # only the start, because a thought can be long and is drawn while it grows
        lines = clean(step["result"][:1000]).split("\n")
        return "class:dim", " ".join(line for line in lines if line.strip()) if step["done"] else "open to read all"
    text = clean(step.get("result", "")).strip()
    if step.get("answer") not in (None, True):
        return "class:dim", f"You said no: {clean(step['answer'])}" if step["answer"] else "You said no"
    if "later" in step:
        answer = step["later"].get("answer")
        return (
            ("class:warn", "waiting for your answer")
            if answer is None
            else ("class:dim", "you said yes, see below" if answer is True else "You said no")
        )
    if not step["done"]:
        return "class:dim", "stopped" if step.get("stopped") else "running"
    if not step["ok"]:
        return "class:danger", reason(step["name"], text)
    lines = [line for line in text.split("\n") if line.strip()]
    return "class:dim", "  ".join(lines) if len(lines) < 3 else f"{len(text.splitlines())} lines"


def headline(step: dict[str, Any]) -> str:
    """Return the first argument of a call, on one line."""
    return " ".join(rows[0]) if (rows := [r for _, r in arguments(step["args"])]) else ""


def content(step: dict[str, Any], width: int) -> list[Part]:
    """Return everything about a step, for the popup."""
    args, parts = arguments(step["args"]), []
    waits = step["kind"] == "tool" and not step["done"]
    if len(args) > 1 or get_cwidth(headline(step)) > width // 2 or waits or any(len(r) > 1 for _, r in args):
        parts = [*call_rows(step["args"], width), ("", "")]
    result = step.get("result", "")
    style = "" if step["ok"] or not step["done"] else "class:danger"
    parts += [(style, row) for row in wrap(clean(result).strip("\n") or ("(no output)" if step["done"] else ""), width)]
    if step.get("printed"):
        parts += [("", ""), ("class:dim", "Printed by the tool")]
        parts += [("", row) for row in wrap(clean(step["printed"]), width)]
    return parts


def call_rows(args: dict[str, Any], width: int) -> list[Part]:
    """Return the arguments of a call, in full."""
    parts = []
    for key, rows in arguments(args):
        if len(rows) == 1 and get_cwidth(f"{key}: {rows[0]}") <= width:
            parts.append(("", f"{key}: {rows[0]}"))
        else:
            parts += [("class:dim", f"{key}:"), *(("", f"  {r}") for row in rows for r in wrap(row, width - 2))]
    return parts


def intro(width: int, height: int) -> list[Row]:
    """Draw the opening screen: the name in a frame, large if there is room."""
    name = [[("class:bright", "tiny"), ("class:accent", "-"), ("class:bright", "harness")]]
    if width >= len(BANNER[0]) + 6 and height >= len(BANNER) + 4:
        name = [
            [],
            *(
                [
                    ("class:bright", line[:16]),
                    ("class:accent" if i == 2 else "class:bright", line[16:19]),
                    ("class:bright", line[19:]),
                ]
                for i, line in enumerate(BANNER)
            ),
            [],
        ]
    if height < 3:  # no room for the frame
        return [(spread([("", " " * LEFT), *name[0]], [], width), None)]
    rows = [edge("╭╮", [], [], width, "class:line")]
    for parts in name:
        left = (width - 2 - size_of(parts)) // 2
        rows.append(spread([("class:line", "│"), ("", " " * left), *parts], [("class:line", "│")], width))
    return [(parts, None) for parts in [*rows, edge("╰╯", [], [], width, "class:line")]]


@functools.lru_cache(4096)
def bold(text: str) -> str:
    """Replace the ** around bold text with a character that has no width. Code stays as it is."""
    code, strong = r"```[\s\S]*?(?:```|$)|`[^`\n]*`", r"(?<![A-Za-z0-9*])\*\*(?=[^\s*])([^\n]*?[^\s*])\*\*(?!\*)"
    return re.sub(f"{code}|{strong}", lambda m: f"\0{m[1]}\0" if m[1] else m[0], text)


def turn_rows(s: State, index: int, width: int) -> list[tuple[list[Part], list[Part], str, tuple | None]]:
    """Return the lines of a turn: the task, the steps, the answer.

    Each line has a left part, a right part and a style. A line that can be selected also has its place.
    """
    turn, inner, rows = s.turns[index], width - LEFT - RIGHT, []
    steps = list(turn["steps"])
    add = lambda parts, right=(), style="", place=None: rows.append((parts, right, style, place))
    for i, line in enumerate(wrap(clean(turn["task"]), inner)):
        add([("class:accent", "  > " if i == 0 else "    "), ("", line)], style="class:band")
    add([])
    if steps:
        place, tools = (index, None), [step for step in steps if step["kind"] == "tool"]
        failed = sum(step["done"] and not step["ok"] and not {"answer", "later"} & set(step) for step in tools)
        name = f"{len(tools)} tool{'s' * (len(tools) != 1)}" if tools else "thought"
        add(
            [
                ("class:dim", f"  {'-' if s.open == index else '+'} {name}"),
                ("class:danger", f", {failed} failed" if failed else ""),
            ],
            [("class:dim", f"{turn['seconds']:.1f}s" if turn["seconds"] else "")],
            "class:selected" if s.selected == place else "",
            place,
        )
    if steps and s.open == index:
        names = min(max(get_cwidth(step["name"]) for step in steps), 20)
        heads = min(max(get_cwidth(headline(step)) for step in steps), max(inner // 3, 8))
        for i, step in enumerate(steps):
            place, (style, text) = (index, i), outcome(step)
            seconds = f"  {step['seconds']:.1f}s" if step.get("seconds", 0) >= 1 else ""
            fit = lambda text, size: (short := cut(text, size)) + " " * (size - get_cwidth(short) + 2)
            left = [("", " " * LEFT + fit(step["name"], names) + (fit(headline(step), heads) if heads else ""))]
            left.append((style, cut(text, width - RIGHT - size_of(left) - len(seconds))))
            add(left, [("class:dim", seconds)], "class:selected" if s.selected == place else "", place)
    if steps:
        add([])
    for i, step in enumerate(steps):
        if step["kind"] == "text" and not step["done"]:  # the end of a thought that goes on
            for line in wrap(clean("\n".join(step["result"].rstrip().rsplit("\n", 3)[-3:])), inner)[-3:]:
                add([("class:dim", " " * LEFT + line)], place=(index, i))
            add([])
    failed = "] " in turn["note"]  # the error comes after it
    for style, text in [
        ("class:answer", bold(clean(turn["text"]))),
        ("class:danger" if failed else "class:warn", clean(turn["note"])),
    ]:
        if text.strip():
            strong = False
            for line in wrap(text.strip(), inner):
                pieces = line.split("\0")
                add(
                    [
                        ("", " " * LEFT),
                        *(("class:bright" if strong ^ i % 2 else style, piece) for i, piece in enumerate(pieces)),
                    ]
                )
                strong ^= len(pieces) % 2 == 0
            add([])
    return rows


def transcript(s: State, width: int, height: int) -> list[Row]:
    """Return the lines of the chat that are on screen. It follows new text, unless the user scrolled up."""
    if not s.turns:
        lines = [line for text in s.vague for line in wrap(text, max(width - LEFT - RIGHT, 1))]
        if len(lines) > (room := max(height - 1, 1)):
            lines = [*lines[: room - 1], cut("and more, start with --verbose to see all", width - LEFT - RIGHT)]
        notes = [(spread([("class:warn", " " * LEFT + line)], [], width), None) for line in lines]
        return [*intro(width, height - len(notes)), *notes][:height]
    rows = [row for i in range(len(s.turns)) for row in turn_rows(s, i, width)]
    for item in list(s.queued):  # sent, but the model has not seen them yet
        rows.append(([("class:dim", "  > " + cut(clean(item["task"]), width - LEFT - RIGHT))], (), "class:band", None))
    last = max(len(rows) - height, 0)
    places = [place for *_, place in rows]
    if s.reveal and s.selected in places:
        at, top = places.index(s.selected), last if s.top is None else s.top
        s.top = min(max(top, at - height + 1), at)
    s.reveal = False
    if s.top is not None:
        s.top = max(s.top, 0)
        if s.top >= last:
            s.top = None
    top = last if s.top is None else s.top
    s.places, s.last = list(dict.fromkeys(place for place in places if place)), last
    return [
        (spread(left, [*right, ("", " " * RIGHT)], width, style), place and functools.partial(activate, s, place))
        for left, right, style, place in rows[top : top + height]
    ]


def popup(s: State, width: int, height: int) -> list[Row]:
    """Return the lines of the window that shows one step."""
    step = s.popup
    inner, room = width - 12, max(height - 4, 1)
    parts = content(step, inner)
    s.offset = min(max(s.offset, 0), max(len(parts) - room, 0))
    shown = parts[s.offset : s.offset + room]
    bar = round(room * room / len(parts)) if len(parts) > room else 0
    start = round(s.offset / max(len(parts) - room, 1) * (room - bar))
    count = f" {s.offset + 1}-{s.offset + len(shown)} of {len(parts)} lines " if bar else f" {len(parts)} lines "
    title = cut(f"{step['name']} {headline(step)}".strip(), inner - 8)
    margin = lambda parts, click=None: ([("", "  "), *parts, ("", "  ")], click)
    side = lambda parts: margin([("class:dim", "│"), *spread(parts, [], width - 6), ("class:dim", "│")])
    rows = [
        margin(
            edge("╭╮", [("class:bright", f" {title} ")], [("", " [x] ")], width - 4, "class:dim"),
            lambda: close_popup(s),
        ),
        side([]),
    ]
    for i in range(room):
        mark = "┃" if bar and start <= i < start + bar else " "
        rows.append(side(spread([("", "   "), *shown[i : i + 1]], [("class:dim", mark), ("", " ")], width - 6)))
    bottom = [("class:dim", count)] if len(parts) > 1 else []
    return [*rows, side([]), margin(edge("╰╯", [], bottom, width - 4, "class:dim"))]


def frame(s: State) -> str:
    """Return the style of the frame around the question."""
    return f"class:{s.question['level']}" if s.question else ""


def on_no(s: State) -> bool:
    """Say whether the last option of the question is selected, which has a text field."""
    return s.question is not None and s.option == len(s.question["options"])


def question(s: State, width: int, room: int) -> list[Row]:
    """Return the lines of the question, except the last option, which has a text field."""
    q, inner = s.question, width - LEFT - RIGHT
    style = frame(s)
    parts = call_rows(q["step"]["args"], inner) or [("class:dim", "(no arguments)")]
    limit = max(room - len(q["options"]) - 4, 2)
    limit = limit if q["level"] == "danger" else min(limit, 8)  # show as much as possible of what can do harm
    side = lambda parts, back="", click=None: (
        [(style, "│"), ("", " "), *spread(parts, [], width - 4, back), ("", " "), (style, "│")],
        click,
    )
    rows = [
        (
            edge("╭╮", [("class:bright", f" Run {q['step']['name']}? ")], [(style, f" {q['level']} ")], width, style),
            None,
        ),
        side([]),
    ]
    hidden = len(parts) - limit + 1 if len(parts) > limit else 0
    rows += [side([("", "  "), part]) for part in (parts[: limit - 1] if hidden else parts)]
    if hidden:
        rows.append(
            side(
                [("", "  "), ("class:warn", f"{hidden} more lines"), ("class:dim", "  Ctrl+F read all")],
                click=lambda: open_popup(s, q["step"]),
            )
        )
    rows.append(side([]))
    for i, text in enumerate(q["options"]):
        on = s.option == i
        rows.append(
            side(
                [("class:dim", f"  {i + 1}  "), ("class:bright" if on else "", cut(text, width - 10))],
                "class:selected" if on else "",
                lambda i=i: choose(s, i, click=True),
            )
        )
    return rows


def activate(s: State, place: tuple) -> None:
    """Fold or unfold a turn, or open a step."""
    index, step = place
    s.selected = place if s.focus == "steps" else None
    if step is None:
        s.open, s.reveal = (None if s.open == index else index), s.focus == "steps"
    else:
        open_popup(s, s.turns[index]["steps"][step])


def open_popup(s: State, step: dict[str, Any]) -> None:
    s.popup, s.offset = step, 0
    s.refocus()


def close_popup(s: State) -> None:
    s.popup = None
    s.refocus()


def choose(s: State, option: int, click: bool = False) -> None:
    """Select an option of the question. A click on the selected one confirms it."""
    if time.monotonic() - s.question["asked"] < GUARD:
        return
    if click and option == s.option:
        return decide(s)
    s.option, s.focus = option, "question"
    s.refocus()


def show_question(s: State, focus: bool = True) -> None:
    """Show the first question that waits, if any. Without focus it takes one line, so the chat stays visible."""
    s.question = s.waiting[0] if s.waiting else None
    s.reply.reset()
    if s.question:
        s.option = 0 if s.question["level"] == "warn" else len(s.question["options"])
        s.question["asked"] = time.monotonic()
    s.focus, s.selected = "question" if s.question and focus else "input", None
    s.refocus()


def decide(s: State) -> None:
    """Answer the question with the selected option."""
    q = s.question
    if time.monotonic() - q["asked"] < GUARD or not s.fits:  # the user cannot have seen it
        return
    if on_no(s):
        q["answer"] = s.reply.text.strip() or False
    else:
        q["answer"] = True
        if s.option == 1:
            s.always.add(q["step"]["name"])
    s.waiting.remove(q)
    if q["later"]:
        name = q["step"]["name"]
        if q["answer"] is True:
            s.submit(f"Yes, run {name}.", q["step"])
        elif q["answer"]:
            s.submit(f"No, do not run {name}: {q['answer']}")
        else:  # nothing to continue with, so the model hears it with the next message
            s.refused.append(f"No, do not run {name}.")
    show_question(s)
    q["decided"].set()


def help_line(s: State) -> list[Part]:
    """List the keys that work now."""
    if s.hint and time.monotonic() - s.hint[1] < 2:
        return [("", " " * LEFT + s.hint[0])]
    if s.popup:
        keys = [("Up/Down", "scroll"), ("y", "copy"), ("Esc", "close")]
    elif s.focus == "question":
        keys = [(f"1-{len(s.question['options']) + 1}", "choose"), ("Enter", "confirm"), ("Tab", "write a message")]
        keys += [("Ctrl+C", "stop")] if s.running else []
    elif s.focus == "steps":
        keys = [("Up/Down", "step"), ("Enter", "open"), ("Tab", "type")]
    else:
        keys = [("Enter", "send")] + ([("Ctrl+C", "stop")] if s.running else [])
        keys += [("Tab", "answer")] if s.question else [("Tab", "steps")] if s.places else []
        keys += [("Shift+Tab", "ask or auto")] if s.mode != "full-auto" else []
        keys += [] if s.running else [("Ctrl+D", "leave")]
    return [("", " " * LEFT), *(part for key, what in keys for part in [("", key), ("class:dim", f" {what}   ")])]
