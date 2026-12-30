"""The full-screen chat."""

import contextlib, os, signal, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path

from .helpers import (
    ADD,
    END,
    OWN_MODEL,
    PING,
    STATE,
    add,
    assistant,
    calls,
    chat_with_file,
    results,
    roles,
    run_freely,
    serve,
    tool,
    user,
)

try:
    from tiny import ui, view
except ImportError:
    raise unittest.SkipTest("it needs prompt_toolkit") from None


def screen_state(**more):
    turn = {
        "task": "列出 files",
        "steps": [],
        "text": "答案 is long " * 20,
        "note": "",
        "seconds": 2,
        "start": None,
        "thought": None,
        "said": None,
        "asked": 0,
    }
    values = dict(
        turns=[turn],
        open=0,
        selected=None,
        places=[],
        top=None,
        last=0,
        reveal=False,
        focus="input",
        popup=None,
        offset=0,
        question=None,
        waiting=[],
        queued=[],
        refused=[],
        approved=[],
        fits=True,
        option=0,
        always=set(),
        table={"add": add},
        vague=[],
        mode="ask",
        refocus=lambda: None,
    )
    return ui.State(**values | more)


def tool_step(name="f", result="", ok=True, done=True, **more):
    return {"kind": "tool", "name": name, "args": {}, "done": done, "ok": ok, "result": result, **more}


def plain(parts):
    return "".join(text for _, text in parts)


def test_ui_text_fits_and_is_harmless():
    text = "中文 and English 混合 " * 9 + "x" * 50
    assert all(view.get_cwidth(row) <= 20 for row in view.wrap(text, 20)) and view.get_cwidth(view.cut(text, 20)) <= 20
    assert "".join(view.wrap(text, 20)).replace(" ", "") == text.replace(" ", "")
    assert view.clean("\x1b[31mred\x1b[0m\r\x07\u202e\ud83d\tend\n") == "red?    end\n"


def test_ui_says_how_a_step_went():
    for step, want in [
        (tool_step(result="hi\n"), "hi"),
        (tool_step(result="a\nb\nc"), "3 lines"),
        (tool_step(result="Error in f: OSError: gone", ok=False), "gone"),
        (tool_step(result="Error in f: KeyError: ", ok=False), "KeyError:"),
        (tool_step(ok=False, answer="use g"), "You said no: use g"),
        (tool_step(ok=False, answer=False), "You said no"),
        (tool_step(done=False), "running"),
        (tool_step(result="f was not run. Too late.", ok=False), "Too late."),
    ]:
        assert view.outcome(step)[1] == want, (step, view.outcome(step))


def test_ui_lines_fill_the_width():
    steps = [
        tool_step("讀取", "結果 " * 40, args={"path": "很長的路徑 " * 20}),
        tool_step("g", "Error in g: bad", False),
    ]
    for width in (40, 80, 131):
        s = screen_state()
        s.turns[0]["steps"] = steps
        s.popup, warn_q = steps[0], {"step": steps[0], "level": "warn", "options": ["Yes", "Yes, and stop"]}
        s.question = warn_q
        for rows in (view.transcript(s, width, 99), view.popup(s, width, 22), view.question(s, width, 20)):
            sizes = {view.size_of(parts) for parts, _ in rows}
            assert sizes == {width}, (width, sizes, [plain(parts) for parts, _ in rows])


def test_ui_folds_all_but_one_turn():
    s = screen_state()
    s.turns = [{**s.turns[0], "steps": [tool_step("first")]}, {**s.turns[0], "steps": [tool_step("second")]}]
    text = lambda: "\n".join(plain(parts) for parts, _ in view.transcript(s, 80, 99))
    assert "first" in text() and "second" not in text()
    view.activate(s, (1, None))
    assert "first" not in text() and "second" in text()
    view.activate(s, (1, 0))
    assert s.popup["name"] == "second"


def test_ui_question_says_what_it_hides():
    step = tool_step("f", args={"text": "\n".join(f"row {i}" for i in range(30))})
    for level, room, hidden in [("warn", 40, 24), ("danger", 40, 0), ("danger", 20, 17)]:
        s = screen_state(question={"step": step, "level": level, "options": ["Yes"]})
        text = "\n".join(plain(parts) for parts, _ in view.question(s, 80, room))
        shown = sum(f"row {i} " in text for i in range(30))
        assert shown == 30 - hidden and (f"{hidden} more lines" in text) == bool(hidden), (level, room, shown, text)


def test_ui_question_shows_all_that_fits():
    step = tool_step("f", args={"text": "\n".join("abcdefg")})  # with its name, 8 lines: the limit
    s = screen_state(question={"step": step, "level": "warn", "options": ["Yes"]})
    text = "\n".join(plain(parts) for parts, _ in view.question(s, 80, 40))
    assert "    g " in text and "more lines" not in text, text


def test_ui_keeps_thoughts_and_earlier_answers():
    nothing = lambda *args: None
    s = screen_state(app=ui.State(invalidate=nothing), post=nothing, used=0, busy="", since=0)
    s.turns[0]["text"] = ""
    display = ui.make_plugins(s, {})[1]

    def model(
        messages,
        tools,
        replies=iter(
            [{"content": "first", "tool_calls": calls(ADD)["tool_calls"]}, {"content": "second"}, {"content": "third"}]
        ),
    ):
        ui.show_piece(s, "thinking", "hm")
        return {"role": "assistant", **next(replies)}

    feedback = iter(["again", None])
    run_freely("t", model, [add], [{"before_finish": lambda history: next(feedback)}, display])
    assert [step["name"] for step in s.turns[0]["steps"]] == [
        "Thought",
        "Said",
        "add",
        "Thought",
        "Said",
        "Thought",
    ] and s.turns[0]["text"] == "third", s.turns


def test_ui_folds_thoughts_and_text_while_the_reply_arrives():
    nothing = lambda *args: None
    s = screen_state(app=ui.State(invalidate=nothing), post=nothing, used=0, busy="", since=0)
    s.turns[0]["text"] = ""
    display = ui.make_plugins(s, {})[1]
    lines = lambda: [(plain(parts), click) for parts, click in view.transcript(s, 80, 40)]
    shown = lambda: "\n".join(text for text, _ in lines())
    steps = lambda: [(step["name"], step["result"], step["done"]) for step in s.turns[0]["steps"]]
    display["before_model"]([])
    ui.show_piece(s, "thinking", "\n")  # some models send only this
    assert not steps() and "Thought" not in shown(), shown()
    thought = "".join(f"line {i}\n" for i in range(1, 13))
    for piece in thought.splitlines(keepends=True):
        ui.show_piece(s, "thinking", piece)
    assert steps() == [("Thought", thought, False)] and s.busy == "Thinking", steps()
    assert "line 12" in shown() and "line 10" in shown() and "line 9" not in shown(), shown()
    assert len(set(s.places)) == len(s.places) == 2, s.places  # the arrow keys stop at each place once
    for start in ("    Thought", "    line 12"):  # a click on either opens all of it
        next(click for text, click in lines() if text.startswith(start))()
        assert "line 1 " in "".join(plain(parts) for parts, _ in view.popup(s, 80, 40)), start
        s.popup = None
    ui.show_piece(s, "text", "Let me ")
    ui.show_piece(s, "text", "save it.")
    assert steps() == [("Thought", thought, True)] and s.busy == "Answering", steps()
    assert "line 12" not in shown() and "\n    Let me save it." in shown(), shown()
    ui.show_piece(s, "text", "")  # a tool call starts
    assert steps()[1:] == [("Said", "Let me save it.", True)] and s.busy == "Writing a tool call", steps()
    assert "\n    Let me save it." not in shown() and s.turns[0]["text"] == "", shown()
    display["after_model"]({"content": "Let me save it.", "tool_calls": calls(ADD)["tool_calls"]})
    assert [name for name, *_ in steps()] == ["Thought", "Said"], steps()


def test_ui_ignores_answers_to_an_unseen_question():
    for asked, fits, decided in [(0, True, False), (9, False, False), (9, True, True)]:
        q = {
            "step": tool_step("f"),
            "options": ["Yes"],
            "asked": time.monotonic() - asked,
            "later": False,
            "decided": threading.Event(),
        }
        s = screen_state(question=q, waiting=[q], fits=fits, reply=ui.Buffer())
        view.decide(s)
        assert q["decided"].is_set() == decided and (s.question is None) == decided, (asked, fits)


def test_ui_shows_bold_text():
    def answer(text, width=80):
        s = screen_state()
        s.turns[0]["text"] = text
        parts = [part for parts, *_ in view.turn_rows(s, 0, width) for part in parts]
        shown = lambda style: "".join(t for name, t in parts if name.split() == [style])
        return shown("class:answer"), shown("class:bright")

    assert answer("現在是：**2026年 5:17**。") == ("現在是：。", "2026年 5:17")
    assert answer("**a** b **c**") == (" b ", "ac")
    long = "很長的粗體" * 10
    assert answer(f"x **{long}** y", 40) == ("x  y", long)
    for text in ("**not closed", "2**3**4", "f(**a, **b)", "`**code**`", "```\n**code**\n```", "* * *", "****"):
        assert answer(text) == (text.replace("\n", ""), ""), (text, answer(text))


def test_ui_opens_with_the_name_in_a_frame():
    for width, height, lines in [
        (146, 22, 8),
        (80, 19, 8),
        (59, 8, 8),
        (58, 19, 3),
        (80, 7, 3),
        (20, 3, 3),
        (30, 2, 1),
    ]:
        rows = [plain(parts) for parts, _ in view.intro(width, height)]
        assert len(rows) == lines and {len(row) for row in rows} == {width}, (width, height, rows)
        if lines == 1:
            continue
        inside = [row[1:-1] for row in rows[1:-1] if row[1:-1].strip()]
        left = min(len(row) - len(row.lstrip()) for row in inside)
        right = min(len(row) - len(row.rstrip()) for row in inside)
        assert abs(left - right) <= 1, (width, left, right)


@contextlib.contextmanager
def terminal(url, source, *flags):
    """Run the full-screen chat. Yield functions that type text, and wait until the output contains something."""
    if os.name == "nt":
        raise unittest.SkipTest("it needs a Unix terminal")
    import fcntl, pty, select, struct, termios

    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "mine.py").write_text(source)
        main, side = pty.openpty()
        fcntl.ioctl(side, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        env = {k: v for k, v in os.environ.items() if k != "NO_COLOR"} | {"TERM": "xterm-256color"}
        p = subprocess.Popen(
            [sys.executable, "-m", "tiny", "m", "--tools", f"{folder}/mine.py", "--url", url, *flags],
            stdin=side,
            stdout=side,
            stderr=side,
            env=env,
            # Background shell jobs ignore SIGINT, and children inherit that.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )

        def wait_for(*texts, also=lambda: True, wait=0):
            seen, end = b"", time.time() + 10
            while not all(text.encode() in seen for text in texts) or not also():
                assert time.time() < end, (texts, seen[-3000:])
                if select.select([main], [], [], 0.1)[0]:
                    seen += os.read(main, 9999)
            time.sleep(wait)
            return seen.decode(errors="replace")

        try:
            opening = source == PING and "--resume" not in flags
            wait_for("\x1b[?1049h", "leave", *(["ping has no docstring"] if opening else []))
            yield lambda text: os.write(main, text.encode()), wait_for
            os.write(main, b"\x04")
            end = wait_for("\x1b[?1049l").split("\x1b[?1049l")[1]
            assert p.wait(10) == 0 and termios.tcgetattr(side)[3] & termios.ECHO
            while select.select([main], [], [], 0.1)[0]:
                end += os.read(main, 9999).decode(errors="replace")
            assert "Chat saved in" in end and "hi" not in end.replace(STATE, ""), (
                end
            )  # nothing else stays in the terminal
        finally:
            p.kill()
            p.wait()
            os.close(main)
            os.close(side)


def test_ui_chat_in_a_terminal():
    ping = calls(("ping", "{}"))
    url, got = serve(ping, ping, ping, END)
    with terminal(url, PING) as (write, wait_for):
        write("hi\r")
        for answer in ("1\r", "later\r", "\r"):  # yes, no with a reason, and just no, which ends the turn
            wait_for("this once", wait=view.GUARD + 0.3)
            write(answer)
        wait_for("said no]")
        assert len(got) == 3
        write("again\r")
        wait_for("ok", also=lambda: len(got) == 4)
    yes, reason, no = results(got[3]["messages"])
    assert yes == "pong" and reason.endswith("declined this call and replied: later"), (yes, reason)
    assert no == "ping was not run. The user declined it and ended the turn.", no


def test_ui_opens_with_what_a_tool_does_not_tell_the_model():
    s = screen_state(turns=[], vague=["check has no docstring, so the model may call it wrong"])
    for width, height in ((80, 18), (40, 18), (30, 6)):
        rows = [plain(parts) for parts, _ in view.transcript(s, width, height)]
        assert len(rows) <= height and {len(row) for row in rows} == {width}, rows
        assert "check has no docstring" in " ".join("".join(rows).split()), rows
    s.vague = [f"tool{i} has no docstring" for i in range(30)]
    for width, height in ((80, 18), (30, 6)):
        rows = [plain(parts) for parts, _ in view.transcript(s, width, height)]
        assert len(rows) == height and {len(row) for row in rows} == {width}, rows
        assert "tool0 " in "".join(rows) and "and more" in rows[-1], rows


def test_ui_shows_the_turns_of_a_saved_chat():
    call = {**calls(("f", '{"a": 1}'), ("g", "{broken")), "content": "let me look", "reasoning": "hm"}
    answers = [{**tool("one"), "tool_call_id": "c0"}, {**tool("Error in g: bad"), "tool_call_id": "c1"}]
    # The second turn uses the same ids again, as some servers do.
    first, second = view.past_turns([user("hi"), call, *answers, assistant("done"), user("again"), call, *answers])
    assert (first["task"], first["text"], second["task"], second["text"]) == ("hi", "done", "again", ""), first
    for turn in (first, second):
        assert [(s["name"], s["result"], s["done"], s["ok"]) for s in turn["steps"]] == [
            ("Thought", "hm", True, True),
            ("Said", "let me look", True, True),
            ("f", "one", True, True),
            ("g", "Error in g: bad", True, False),
        ], turn
    assert first["steps"][2]["args"] == {"a": 1} and "broken" in str(first["steps"][3]["args"]), first


def test_ui_resumes_a_chat():
    url, got = serve(assistant("old answer"), END)
    chat_with_file(url, "old question\n", PING)
    with terminal(url, PING, "--resume", "last") as (write, wait_for):
        write("new\r")
        wait_for("ok", also=lambda: len(got) == 2)
    assert [m["content"] for m in got[1]["messages"]] == ["old question", "old answer", "new"], got[1]


def test_ui_keeps_the_thoughts_of_a_stopped_reply():
    source = """
import time
def connect_model(name, url, key, on_text, on_thinking):
    def model(messages, tools):
        on_thinking("half a thought")
        time.sleep(20)
    return model
"""
    with terminal("http://127.0.0.1:1", source) as (write, wait_for):
        write("go\r")
        wait_for("half a thought", "Thought")
        write("\x03")
        wait_for("interrupted")
        write("\t\r")  # opens the last step
        assert "half a thought" in wait_for("scroll", "half a thought")
        write("\x1b")
        wait_for("Tab")
        write("\t")


def test_ui_uses_the_model_of_the_tools_file():
    with terminal("http://127.0.0.1:1", OWN_MODEL) as (write, wait_for):
        write("hi\r")
        wait_for("own ['m']")


def test_ui_chat_goes_on_while_a_question_waits():
    ping = calls(("ping", "{}"))
    url, got = serve(ping, ping, assistant("still waiting"), assistant("first"), ping, assistant("noted"), END)
    with terminal(url, PING) as (write, wait_for):
        write("hi\r")
        wait_for("this once", wait=view.GUARD + 0.3)
        write("\tand you?\r")  # the model repeats the call, which must not ask twice, and answers
        wait_for("still waiting", "this once", wait=view.GUARD + 0.3)  # then the question comes back
        write("1\r")
        wait_for("first")
        write("more\r")
        wait_for("this once", wait=view.GUARD + 0.3)
        write("\twait\r")
        wait_for("noted", "this once", wait=view.GUARD + 0.3)
        write("\r")  # just no: nothing to answer, so the model hears it with the next message
        time.sleep(0.5)
        assert len(got) == 6
        write("bye\r")
        wait_for("ok", also=lambda: len(got) == 7)
    said = [(m["role"], m["content"]) for m in got[3]["messages"]]
    waiting = f"ping was not run. {ui.WAITING}"
    assert said == [
        ("user", "hi"),
        ("assistant", ""),
        ("tool", waiting),
        ("user", "and you?"),
        ("assistant", ""),
        ("tool", waiting),
        ("assistant", "still waiting"),
        ("user", "Yes, run ping."),
        ("assistant", ""),
        ("tool", "pong"),
    ], said
    assert got[6]["messages"][-1]["content"] == "No, do not run ping.\n\nbye", got[6]["messages"][-1]


def test_ui_messages_reach_the_model_between_steps():
    source = "import time\nfrom tiny import safe\n@safe\ndef slow() -> str:\n    time.sleep(1)\n    return 'x'\n"
    url, got = serve(calls(("slow", "{}"), ("slow", "{}")), END)
    with terminal(url, source) as (write, wait_for):
        write("hi\r")
        wait_for("running")  # not "Running slow": only changed letters are drawn, and "Waiting" has the same "ing"
        write("also this\r")
        started = time.time()
        wait_for("ok", also=lambda: len(got) == 2)
        assert time.time() - started < 1.8  # both ran at the same time
    assert roles(got[1]) == ["user", "assistant", "tool", "tool", "user"], got[1]
    assert got[1]["messages"][-1]["content"] == "also this"
