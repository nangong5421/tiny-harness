"""The full-screen chat. Needs prompt_toolkit, which the rest of tiny does not."""

from __future__ import annotations

import _thread, base64, collections, contextlib, functools, io, json, os, queue, shutil, signal, subprocess, sys, threading, time
from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace as State
from typing import Any

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.input import create_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, DynamicContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.processors import AfterInput, ConditionalProcessor
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.styles import Style

from .core import Message, Model, Plugin, Tool
from .plugins import approve
from .risk import risk
from .schema import JSON
from .text import DECLINED, short, visible
from .view import (
    GUARD,
    LEFT,
    RIGHT,
    Part,
    Row,
    activate,
    call_rows,
    choose,
    close_popup,
    cut,
    decide,
    edge,
    frame,
    headline,
    help_line,
    new_step,
    new_turn,
    on_no,
    open_popup,
    past_turns,
    popup,
    question,
    show_question,
    spread,
    transcript,
    wrap,
)

# Orange marks where the user types. Yellow and red mark risk and failure.
STYLE = Style.from_dict(
    {
        "screen": "#c8c8c8 bg:#141414",
        "bright": "#ffffff bold",
        "answer": "#ffffff",
        "dim": "#949494",
        "line": "#5c5c5c",
        "accent": "#ff7a3d",
        "warn": "#e0af68",
        "danger": "#f7768e",
        "band": "bg:#262626",
        "selected": "bg:#383838",
    }
)
WAITING = (
    "Waiting for the user's answer. This call is kept and runs when they agree, so do not repeat it. "
    "Answer their message meanwhile."
)


def copy(s: State, text: str) -> None:
    """Copy text. Without a copy command, ask the terminal, which may ignore it."""
    if shutil.which("pbcopy") and "SSH_CONNECTION" not in os.environ:
        subprocess.run(["pbcopy"], input=text.encode(errors="replace"))
        done = "copied"
    else:
        s.app.output.write_raw(f"\x1b]52;c;{base64.b64encode(text.encode(errors='replace')).decode()}\a")
        s.app.output.flush()
        done = "sent to the terminal's clipboard"
    s.hint = done, time.monotonic()


def interrupt() -> None:
    """Raise KeyboardInterrupt in the main thread, also if it waits for the server or a command."""
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:  # Windows
        _thread.interrupt_main()


def make_keys(
    s: State, submit: Callable[[str], None], scroll: Callable[[int], None], switch_mode: Callable[[], None]
) -> KeyBindings:
    """Connect the keys. Each part of the screen has its own."""
    keys = KeyBindings()
    asking = Condition(lambda: s.focus == "question")
    in_popup = Condition(lambda: s.popup is not None)
    at_question = asking & ~in_popup
    early = at_question & Condition(lambda: time.monotonic() - s.question["asked"] < GUARD)
    in_steps = Condition(lambda: s.focus == "steps") & ~asking & ~in_popup
    in_input = has_focus(s.input)
    reply_empty = Condition(lambda: not on_no(s) or not s.reply.text)

    @keys.add("c-c", eager=True)
    def _(event):
        if s.running:
            interrupt()
        elif s.input.text:
            s.input.reset()
        else:
            s.hint = "press Ctrl+D to leave", time.monotonic()

    @keys.add("c-d", filter=Condition(lambda: s.running or not s.input.text))
    def _(event):
        event.app.exit()

    @keys.add("enter", filter=in_input)
    def _(event):
        task = s.input.text.strip()
        if task:
            s.input.reset(append_to_history=True)
            submit(task)

    @keys.add("escape", "enter", filter=in_input)
    def _(event):
        s.input.insert_text("\n")

    @keys.add("s-tab", filter=~asking & ~in_popup)
    def _(event):
        switch_mode()

    @keys.add("tab", filter=at_question)
    def _(event):
        s.focus = "input"
        s.refocus()

    @keys.add("tab", filter=in_input)
    def _(event):
        if s.question:
            show_question(s)
        elif s.places:
            s.focus, s.reveal = "steps", True
            inside = [place for place in s.places if place[0] == s.open and place[1] is not None]
            s.selected = (inside or s.places)[-1]
            s.refocus()

    @keys.add("tab", filter=in_steps)
    @keys.add("escape", filter=in_steps, eager=True)
    def _(event):
        s.focus, s.selected = "input", None
        s.refocus()

    def move(key: str, by: int) -> None:
        @keys.add(key, filter=in_steps)
        def _(event):
            at = s.places.index(s.selected) if s.selected in s.places else len(s.places) - 1
            s.selected, s.reveal = s.places[min(max(at + by, 0), len(s.places) - 1)], True

        @keys.add(key, filter=in_popup)
        def _(event):
            s.offset += by

        @keys.add(key, filter=at_question)
        def _(event):
            choose(s, min(max(s.option + by, 0), len(s.question["options"])))

    move("up", -1)
    move("down", 1)

    @keys.add("enter", filter=in_steps)
    def _(event):
        if s.selected:
            activate(s, s.selected)

    @keys.add("pageup")
    @keys.add("pagedown")
    def _(event):
        page = max(event.app.output.get_size().rows - 8, 1)
        scroll(-page if event.key_sequence[0].key == Keys.PageUp else page)

    @keys.add("escape", filter=in_popup, eager=True)
    def _(event):
        close_popup(s)

    @keys.add("y", filter=in_popup)
    def _(event):
        call = "\n".join(text for _, text in call_rows(s.popup["args"], 10**6))
        copy(s, s.popup.get("result") or call)

    @keys.add("c-f", filter=at_question)
    def _(event):
        open_popup(s, s.question["step"])

    @keys.add("enter", filter=at_question)
    def _(event):
        decide(s)

    for digit in "123":

        @keys.add(digit, filter=at_question & reply_empty)
        def _(event):
            if int(event.data) <= len(s.question["options"]) + 1:
                choose(s, int(event.data) - 1)

    @keys.add(Keys.Any, filter=early, eager=True)
    @keys.add(Keys.BracketedPaste, filter=early, eager=True)
    def _(event):
        pass

    return keys


def make_app(s: State, submit: Callable[[str], None]) -> Application:
    """Lay out the screen."""
    s.input, s.reply = Buffer(multiline=True), Buffer(multiline=False)
    width = lambda: s.app.output.get_size().columns

    def clickable(rows: Callable[[], list[Row]], **options: Any) -> FormattedTextControl:
        def handler(click):
            def handle(event):
                if event.event_type in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
                    scroll(-3 if event.event_type == MouseEventType.SCROLL_UP else 3)
                elif event.event_type == MouseEventType.MOUSE_UP and click:
                    click()
                else:
                    return NotImplemented

            return handle

        def fragments():
            lines = [
                [(style, text, handle) for style, text in parts]
                for parts, click in rows()
                for handle in [handler(click)]
            ]
            return [part for i, line in enumerate(lines) for part in ([("", "\n")] if i else []) + line]

        return FormattedTextControl(fragments, show_cursor=False, **options)

    def scroll(lines: int) -> None:
        if s.popup:
            s.offset += lines
        elif s.turns:
            s.top = (s.last if s.top is None else s.top) + lines

    def placeholder(text: str | Callable[[], str], buffer: Buffer) -> ConditionalProcessor:
        return ConditionalProcessor(AfterInput(text, "class:dim"), Condition(lambda: not buffer.text))

    # Sizes. The chat gets what the other parts leave.
    def has_input() -> bool:  # a question needs the space more
        return s.focus != "question" or s.app.output.get_size().rows >= 20

    def has_status() -> bool:
        return s.running and (not s.question or s.question["later"])

    def input_height() -> int:
        return min(max(len(wrap(s.input.text + "x", max(width() - 8, 1))), 1), 6)

    def body_height() -> int:
        size = s.app.output.get_size()
        rest = 5 + input_height() if has_input() else 3
        rest += has_status() + (s.question is not None and s.focus != "question")
        return max(size.rows - rest, 1)

    drawn = [None, []]  # number of the frame, and the rows of its question

    def question_rows() -> list[Row]:
        if drawn[0] != s.app.render_counter:
            rows = question(s, width(), body_height() - 4) if s.focus == "question" else []
            s.fits = len(rows) + 4 <= body_height() and width() >= 40
            drawn[:] = s.app.render_counter, rows
        return drawn[1]

    def chat_height() -> int:
        return max(body_height() - (len(question_rows()) + 4 if s.focus == "question" else 0), 0)

    def header() -> list[Part]:
        size = f" of {s.context / 1000:g}k" if s.context else ""
        used = f"{s.used / 1000:.1f}k{size} tokens" if s.used else ""
        room = width() - LEFT - RIGHT - len(used) - 2
        left, right = " " * LEFT + cut(visible(short(os.getcwd())), room), used + " " * RIGHT
        return spread([("class:dim", left)], [("class:dim", right)], width())

    def status() -> list[Row]:
        left = [("", " " * LEFT + s.busy), ("class:dim", f" {time.monotonic() - s.since:.0f}s")]
        return [(spread(left, [("", "[stop]" + " " * RIGHT)], width()), stop)]

    def question_line() -> list[Row]:
        q, room = s.question, width() - LEFT - RIGHT
        if not q:
            return []
        more = f" and {len(s.waiting) - 1} more" if len(s.waiting) > 1 else ""
        text = cut(f"Run {q['step']['name']}? {headline(q['step'])}", room - len(more) - 14) + more
        return [
            (
                spread(
                    [("class:" + q["level"], " " * LEFT + text)], [("class:dim", "Tab answer" + " " * RIGHT)], width()
                ),
                lambda: show_question(s),
            )
        ]

    def below_input() -> list[Row]:
        style = {"ask": "class:dim", "auto": "class:warn", "full-auto": "class:danger"}[s.mode]
        label = [("class:dim", f" {cut(visible(s.name), max(width() - 24, 3))}, "), (style, f"{s.mode} ")]
        return [(edge("╰╯", [], label, width(), "class:line"), switch_mode)]

    def question_end() -> list[Row]:
        return [([(frame(s), "│" + " " * (width() - 2) + "│")], None), (edge("╰╯", [], [], width(), frame(s)), None)]

    def option_no() -> list[Row]:
        number = len(s.question["options"]) + 1 if s.question else 0
        return [
            (
                [("class:dim", f"  {number}  "), ("class:bright" if on_no(s) else "", "No, ")],
                lambda: choose(s, number - 1, click=bool(s.reply.text)),
            )
        ]

    def stop() -> None:
        if s.running:
            interrupt()

    def switch_mode() -> None:
        if s.mode != "full-auto":
            s.mode = "auto" if s.mode == "ask" else "ask"

    text = lambda rows, **options: Window(clickable(rows), **options)
    line = lambda parts, **options: Window(FormattedTextControl(parts, show_cursor=False), **options)
    side = lambda: line(lambda: [(frame(s), "│")], width=1)
    bar = lambda: Window(width=1, char="│", style="class:line")
    keys_line = lambda: line(lambda: help_line(s), height=1)
    chosen = lambda: "class:selected" if on_no(s) else ""
    asking = Condition(lambda: s.focus == "question")
    prompt = lambda: [("class:line" if s.focus == "question" else "class:accent", " > ")]
    answers = clickable(lambda: transcript(s, width(), chat_height()), focusable=True)
    detail = clickable(lambda: popup(s, width(), s.app.output.get_size().rows - 2) if s.popup else [], focusable=True)
    reply_hint = placeholder("stop here, or type what to do instead", s.reply)
    input_hint = placeholder(lambda: "" if s.turns else "Type a task", s.input)
    panel = HSplit(
        [
            text(question_rows, height=lambda: len(question_rows())),
            VSplit(
                [
                    side(),
                    Window(width=1),
                    text(option_no, width=9, style=chosen),
                    Window(BufferControl(s.reply, input_processors=[reply_hint]), style=chosen),
                    Window(width=1),
                    side(),
                ],
                height=1,
            ),
            text(question_end, height=3),
        ]
    )
    entry = HSplit(
        [
            line(lambda: edge("╭╮", [], [], width(), "class:line"), height=1),
            VSplit(
                [
                    bar(),
                    line(prompt, width=3),
                    Window(BufferControl(s.input, focus_on_click=True, input_processors=[input_hint]), wrap_lines=True),
                    Window(width=3),
                    bar(),
                ],
                height=input_height,
            ),
            text(below_input, height=1),
        ]
    )
    main = HSplit(
        [
            line(header, height=2),
            Window(answers),
            ConditionalContainer(panel, asking),
            ConditionalContainer(text(question_line, height=1), ~asking & Condition(lambda: s.question is not None)),
            ConditionalContainer(text(status, height=1), Condition(has_status)),
            ConditionalContainer(entry, Condition(has_input)),
            keys_line(),
        ],
        style="class:screen",
    )
    window = HSplit([line(header, height=1), Window(detail), keys_line()], style="class:screen")

    def refocus() -> None:
        """Give the keyboard to the part that is in use."""
        if s.popup:
            target = detail
        elif s.focus == "question":
            target = s.reply if on_no(s) else answers
        else:
            target = answers if s.focus == "steps" else s.input
        s.app.layout.focus(target)
        s.app.invalidate()

    s.refocus = refocus

    def follow_focus(app: Application) -> None:
        if app.layout.has_focus(s.input):  # by a click
            s.focus = "input"

    true_color = os.environ.get("COLORTERM") in ("truecolor", "24bit")
    s.app = Application(
        Layout(DynamicContainer(lambda: window if s.popup else main), focused_element=s.input),
        key_bindings=make_keys(s, submit, scroll, switch_mode),
        style=STYLE,
        full_screen=True,
        mouse_support=True,
        refresh_interval=0.5,
        min_redraw_interval=0.03,
        input=create_input(sys.stdin),
        output=create_output(sys.stdout),
        color_depth=ColorDepth.DEPTH_24_BIT if true_color else None,
    )
    s.app.before_render += follow_focus
    s.app.ttimeoutlen = 0.05  # Esc reacts at once
    return s.app


def show_piece(s: State, field: str, piece: str) -> None:
    """Show a piece of the reply: thinking, or text. An empty text means that the model starts to write a tool call."""
    turn, step = s.turns[-1], s.turns[-1]["thought"]
    busy = "Thinking" if field == "thinking" else "Answering" if piece else "Writing a tool call"
    if field == "text":
        end_thought(turn)
        turn["text"] += piece
        if not piece and turn["text"].strip():
            turn["said"] = new_step("Said", {}, kind="text", done=True, result=turn["text"])
            turn["steps"].append(turn["said"])
            turn["text"] = ""
    elif step:
        step.update(done=False, result=step["result"] + piece)
    elif piece.strip():
        turn["thought"] = new_step("Thought", {}, kind="text", result=piece)
        turn["steps"].append(turn["thought"])
    if s.busy != busy:
        s.busy, s.since = busy, time.monotonic()
    s.app.invalidate()


def end_thought(turn: dict[str, Any]) -> None:
    """Fold the thought that arrives now, if any."""
    if turn["thought"] and not turn["thought"]["done"]:
        turn["thought"].update(done=True, seconds=time.monotonic() - turn["asked"])


def make_plugins(s: State, printed: dict[int, io.StringIO]) -> tuple[Plugin, Plugin]:
    """Return the plugin that approves calls, and the one that shows what happens. The second goes last.

    Args:
        s: State of the screen.
        printed: What was printed, by thread.
    """

    def begin(name: str, args: dict[str, Any], **more: Any) -> dict[str, Any]:
        step = new_step(name, args, start=time.monotonic(), **more)
        s.turns[-1]["steps"].append(step)
        s.busy, s.since = f"Running {name}", time.monotonic()
        s.app.invalidate()
        return step

    def ask(name: str, args: dict[str, Any]) -> bool | str:
        level = risk(s.table[name], args)
        if level == "warn" and name in s.always:
            begin(name, args)
            return True
        same = lambda q: q["step"]["name"] == name and q["step"]["args"] == args
        if any(map(same, list(s.waiting))):  # small models repeat a call that waits
            raise PermissionError(WAITING)
        options = ["Yes", f"Yes, and stop asking for {name}"] if level == "warn" else ["Yes, this once"]
        q = {
            "step": new_step(name, args),
            "level": level,
            "options": options,
            "decided": threading.Event(),
            "later": bool(s.queued),
        }

        def show():
            s.popup = None
            s.waiting.insert(0, q)  # the turn waits for the newest one
            show_question(s, focus=not s.input.text and not q["later"])

        def hide():
            if q in s.waiting:
                s.popup = None
                s.waiting.remove(q)
                show_question(s, focus=False)

        s.post(show)
        try:
            while not q["later"] and not q["decided"].wait(0.2):
                pass
        except BaseException:
            s.post(hide)
            raise
        if q["later"]:
            begin(name, args, later=q)
            raise PermissionError(WAITING)
        begin(name, args, **({} if q["answer"] is True else {"answer": q["answer"]}))
        if not q["answer"]:  # without a reason there is nothing to continue with
            raise KeyboardInterrupt(DECLINED)
        return q["answer"]

    def before_tool(name: str, args: dict[str, Any]) -> None:
        if (name, args) in s.approved:  # the user agreed after the turn went on
            s.approved.remove((name, args))
            begin(name, args)
        else:
            approve(s.table.values(), ask, s.mode, begin)["before_tool"](name, args)  # the mode can change

    before_tool.approves = set(s.table)

    def after_tool(name: str, args: dict[str, Any], result: str, ok: bool) -> None:
        steps = s.turns[-1]["steps"]
        step = next((step for step in steps if step["args"] is args and not step["done"]), None)
        step = step or begin(name, args)  # refused before it was approved
        text = printed.pop(threading.get_ident(), io.StringIO()).getvalue()
        step.update(done=True, ok=ok, result=result, printed=text, seconds=time.monotonic() - step["start"])
        running = [step["name"] for step in steps if not step["done"]]
        s.busy, s.since = f"Running {running[-1]}" if running else "Waiting for the model", time.monotonic()
        s.app.invalidate()

    def before_model(messages: list[Message]) -> None:
        turn = s.turns[-1]
        if turn["text"]:  # an answer that a before_finish hook sent back
            say(turn, turn["text"])
        turn.update(text="", thought=None, said=None, asked=time.monotonic())
        s.busy, s.since = "Waiting for the model", time.monotonic()

    def say(turn: dict[str, Any], text: str) -> None:
        turn["steps"].append(new_step("Said", {}, kind="text", done=True, result=text))

    def after_model(reply: Message) -> None:
        turn, text = s.turns[-1], reply.get("content") or ""
        end_thought(turn)
        if reply.get("tool_calls") and text.strip():
            if turn["said"]:
                turn["said"]["result"] = text  # a plugin can have changed it
            else:
                say(turn, text)
            text = ""
        elif turn["said"]:  # a plugin removed the calls or the text
            turn["steps"].remove(turn["said"])
        turn["text"] = text
        s.used = (reply.get("usage") or {}).get("total_tokens") or s.used
        s.app.invalidate()

    display = {"before_model": before_model, "after_model": after_model, "after_tool": after_tool}
    return {"before_tool": before_tool}, display


def chat(
    connect: Callable[..., Model],
    name: str,
    table: dict[str, Tool],
    before: list[Plugin],
    after: list[Plugin],
    turn: Callable[..., tuple[list[Message], str]],
    mode: str = "ask",
    context: int | None = None,
    history: list[Message] | None = None,
    vague: Sequence[str] = (),
) -> None:
    """Chat on the full screen until the user leaves.

    The agent runs in the main thread, so that Ctrl+C can stop it anywhere. The screen has its own thread.

    Args:
        connect: Takes on_text and on_thinking, and returns the model.
        name: Name of the model, to show.
        table: All tools by name, to approve.
        before: Plugins to run before the approval.
        after: Plugins to run after it.
        turn: Takes (task, model, plugins, history, inbox). Returns the new history, and a note if
            something went wrong.
        mode: Which tools run without asking, see approve.
        context: Context size of the server, to show.
        history: Messages of the chat to continue.
        vague: What tools do not tell the model, to show at the start.
    """
    past = past_turns(history or [])
    s = State(
        turns=past,
        open=len(past) - 1 if past else None,
        selected=None,
        places=[],
        top=None,
        last=0,
        reveal=False,
        focus="input",
        popup=None,
        offset=0,
        hint=None,
        used=0,
        running=False,
        busy="",
        since=0,
        # Questions: the one on screen, all that wait, and what the user answered after the turn went on.
        question=None,
        waiting=[],
        fits=False,
        option=0,
        always=set(),
        refused=[],
        approved=[],
        queued=[],  # messages the model has not seen yet
        table=table,
        name=name,
        mode=mode,
        context=context,
        vague=vague,
    )
    tasks, crashed, ready = queue.Queue(), [], threading.Event()
    printed = collections.defaultdict(io.StringIO)
    output = State(
        write=lambda text: printed[threading.get_ident()].write(text),
        flush=lambda: None,
        isatty=lambda: False,
        encoding="utf-8",
    )

    def submit(task: str, call: dict[str, Any] | None = None) -> None:
        """Send a message. With a call, that call runs before the model answers."""
        item = {"task": task, "call": call}
        if s.running:
            s.queued.append(item)
            for q in s.waiting:  # let the turn go on, so the model can answer
                q["later"] = True
                q["decided"].set()
        else:
            s.running, s.busy, s.since = True, "Waiting for the model", time.monotonic()
        tasks.put(item)

    s.submit = submit

    def start_turn(item: dict[str, Any]) -> str:
        """Show a message as a new turn. Return what to tell the model."""
        finish_turn()
        if item in s.queued:
            s.queued.remove(item)
        s.turns.append(new_turn(item["task"], time.monotonic()))
        s.open, s.top, s.selected, s.running = len(s.turns) - 1, None, None, True
        text = "\n\n".join([*s.refused, item["task"]])
        s.refused.clear()
        return text

    def finish_turn() -> None:
        for last in s.turns[-1:]:
            end_thought(last)
            for step in last["steps"]:
                step["stopped"] = not step["done"]
            if last["start"]:
                last["seconds"] = last["seconds"] or time.monotonic() - last["start"]

    def repeat(call: dict[str, Any]) -> Message:
        """Make the call again that waited for an answer, for the model."""
        s.approved = [(call["name"], call["args"])]
        args = {k: v for k, v in call["args"].items() if type(v) in JSON}  # other values are defaults, added again
        function = {"name": call["name"], "arguments": json.dumps(args)}
        return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": function}]}

    def read_messages(calls: list[dict[str, Any]]) -> Iterator[Message]:
        """Yield the calls to repeat first, once, and what the user sent during the turn."""
        while calls:
            yield repeat(calls.pop())
        while not tasks.empty() and tasks.queue[0]:  # None ends the chat
            item = tasks.get()
            yield {"role": "user", "content": start_turn(item)}
            if item["call"]:
                yield repeat(item["call"])

    def show_screen() -> None:
        try:
            app.run(pre_run=ready.set, handle_sigint=False)
        except BaseException as e:
            crashed.append(e)
        finally:
            ready.set()
            tasks.put(None)
            if s.running:
                interrupt()

    def post(action: Callable[[], None]) -> None:
        with contextlib.suppress(RuntimeError, AttributeError):  # the screen is closed
            app.loop.call_soon_threadsafe(action)

    app, s.post = make_app(s, submit), post
    model = connect(
        on_text=lambda piece: show_piece(s, "text", piece), on_thinking=lambda piece: show_piece(s, "thinking", piece)
    )
    approval, display = make_plugins(s, printed)
    plugins, history = [*before, approval, *after, display], history or []
    screen, stdin = threading.Thread(target=show_screen, daemon=True), sys.stdin
    with open(os.devnull) as nothing, contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        sys.stdin = nothing  # the screen reads the keyboard, so a tool must not
        try:
            screen.start()
            ready.wait()
            while True:
                try:
                    item = tasks.get()
                    if item is None:
                        break
                    calls = [item["call"]] if item["call"] else []
                    history, s.turns[-1]["note"] = turn(
                        start_turn(item), model, plugins, history, functools.partial(read_messages, calls)
                    )
                except KeyboardInterrupt:  # Ctrl+C just before the turn started, or as it ended
                    if not s.running:
                        continue
                finish_turn()
                s.running = not tasks.empty()
                if s.waiting and not s.running and not s.input.text:
                    s.post(lambda: show_question(s))  # ask again, now that the model has answered
                s.app.invalidate()
            screen.join()
        finally:
            sys.stdin = stdin
    if crashed:
        raise crashed[0]
