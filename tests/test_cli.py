"""The tiny command in plain text: chats, one task, saving, resuming and packing."""

import contextlib, http.server, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, unittest, zipfile
from pathlib import Path

from tiny.__main__ import describe, make_printer, take_turn

from .helpers import (
    END,
    OWN_MODEL,
    PING,
    STATE,
    assistant,
    calls,
    chat,
    chat_with_file,
    results,
    roles,
    script,
    serve,
    sse,
    user,
)


def test_cli_url_chat_with_tool():
    url, got = serve(calls(("ping", "{}")), END, END)
    p = chat_with_file(url, "time?\ny\nagain\n", PING)
    assert p.returncode == 0 and "[danger] ping\nping: [y] run once" in p.stdout and p.stdout.count("ok") == 2, p
    assert roles(got[2]) == ["user", "assistant", "tool", "assistant", "user"]


def test_cli_shows_its_version():
    p = subprocess.run([sys.executable, "-m", "tiny", "--version"], capture_output=True, text=True, timeout=20)
    assert (p.returncode, p.stdout) == (0, f"tiny {Path('VERSION').read_text().strip()}\n"), p


def test_cli_does_not_take_the_version_of_another_project():
    with tempfile.TemporaryDirectory() as folder:  # only the tiny folder was copied
        shutil.copytree("tiny", Path(folder, "tiny"))
        Path(folder, "VERSION").write_text("9.9.9")
        code = "import sys; sys.path.insert(0, '.'); sys.argv = ['tiny', '--version']; from tiny.__main__ import main; main()"
        for project in (b'[project]\nname = "shop"', b'name = "caf\xe9"'):
            Path(folder, "pyproject.toml").write_bytes(project)
            p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=folder)
            assert p.stdout == "tiny unknown\n", p


def test_cli_says_what_a_tool_does_not_tell_the_model():
    url, _ = serve(END, END, END)
    vague = "def check(service, days=1): return 'up'\n"
    warning = "check has no docstring and no type hint for service, days"
    p = chat_with_file(url, "", vague, "the task")
    assert warning in p.stderr and p.stdout == "ok\n", p
    assert warning in chat_with_file(url, "", vague).stderr
    clear = 'def check(service: str, days: int = 1, *args, **more):\n    """Check a service."""\n'
    assert "check has" not in chat_with_file(url, "", clear, "the task").stderr
    own = vague + 'check.__doc__, check.parameters = "Check a service.", {"type": "object"}\n'
    assert "check has" not in chat_with_file(url, "", own, "the task").stderr


def test_cli_reads_url_and_key_from_environment():
    url, got = serve(END)
    p = subprocess.run(
        [sys.executable, "-m", "tiny", "m"],
        input="hi\n",
        capture_output=True,
        text=True,
        timeout=20,
        env={**os.environ, "API_URL": url, "API_KEY": "k"},
    )
    assert p.stdout.count("ok") == 1 and got[0]["key"] == "Bearer k", p


def test_cli_runs_only_after_y():
    url, got = serve(calls(*[("ping", "{}")] * 5), END)
    chat_with_file(url, "hi\nY\nyes\nuse the other one\n Y \n", PING)  # and nobody answers the last one
    assert len(got) == 1, "a turn that needs an answer nobody can give must end"
    p = chat_with_file(serve(calls(("ping", "{}")))[0], "hi\n", PING)
    assert "Nobody was there to approve ping." in p.stdout, p
    url, got = serve(calls(*[("ping", "{}")] * 4), END)
    chat_with_file(url, "hi\nY\nyes\nuse the other one\n Y \n", PING)
    _, _, text, yes = results(got[1]["messages"])
    assert text == "ping was not run. The user declined this call and replied: use the other one", text
    assert yes == "pong", yes


def test_cli_no_ends_the_turn():
    for no in ("", "n", "a"):  # ping is danger, so it has no "always"
        url, got = serve(calls(*[("ping", "{}")] * 3), END)
        p = chat_with_file(url, f"hi\ny\n{no}\nagain\n", PING)
        assert len(got) == 2 and "[stopped: you said no]" in p.stdout, (no, p.stdout)
        assert results(got[1]["messages"]) == [
            "pong",
            "ping was not run. The user declined it and ended the turn.",
            "Stopped. This tool was not run.",
        ]
        assert got[1]["messages"][-1]["content"] == "again", got[1]


def test_cli_says_when_there_is_no_answer():
    for text in ("", " \n"):
        assert take_turn("t", script(assistant(text)), [], [], [], 5)[1] == "[the model gave no answer]"
    assert take_turn("t", script(END), [], [], [], 5)[1] == ""


def saved_chats(started):
    files = [f for f in Path(STATE, "tiny", "chats").glob("*.jsonl") if f.stat().st_mtime >= started]
    return [[json.loads(line) for line in f.read_text().splitlines()] for f in files]


def test_cli_saves_the_chat():
    started = time.time() - 0.01
    reply = {**calls(("ping", "{}")), "reasoning": "hm \ud83d"}
    url, _ = serve(reply, END, 500, END)
    p = chat_with_file(url, "saved one\ny\nlost\nlast\n", PING)
    lines = next(chat for chat in saved_chats(started) if chat[1].get("content") == "saved one")
    assert lines[0]["model"] == "m" and lines[0]["tools"] == ["ping"] and "Chat saved in" in p.stdout, p.stdout
    assert [m.get("role", "note") for m in lines[1:]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "note",
        "user",
        "assistant",
    ], lines
    assert lines[2]["reasoning"] == "hm \ud83d" and lines[3]["content"] == "pong" and "time" in lines[4], lines
    path = next(Path(STATE, "tiny", "chats").glob("*.jsonl"))
    assert os.name == "nt" or path.stat().st_mode & 0o77 == 0, "others can read it"


def test_cli_resumes_a_chat():
    started = time.time() - 0.01
    url, got = serve({**calls(("ping", "{}")), "reasoning": "hm"}, assistant("first answer"), 500, END, END, END, END)
    source = "from tiny import safe\n@safe\n" + PING
    chat_with_file(url, "resume me\nlost\n", source)
    p = chat_with_file(url, "more\n", source, "--resume", "last")
    assert "resume me" in p.stdout and "first answer" in p.stdout and "lost" not in p.stdout, p.stdout
    first, reply, result, answer, more = got[3]["messages"]
    assert (first, answer, more) == (user("resume me"), assistant("first answer"), user("more")), got[3]
    assert reply["reasoning"] == "hm" and set(reply) == {"role", "content", "reasoning", "tool_calls"}, reply
    assert (result["content"], result["tool_call_id"]) == ("pong", reply["tool_calls"][0]["id"]), result
    p = chat_with_file(url, "", source, "the task", "--resume", "last")
    assert p.stdout == "ok\n" and [m["content"] for m in got[4]["messages"][-3:]] == ["more", "ok", "the task"], got[4]
    chats = [f for f in Path(STATE, "tiny", "chats").glob("*.jsonl") if "resume me" in f.read_text()]
    assert len(chats) == 1 and chats[0].stat().st_mtime >= started, chats
    before = chats[0].read_text()
    p = chat(url, "not saved\n", "--resume", str(chats[0]), "--no-log")
    assert len(got[5]["messages"]) == 9 and chats[0].read_text() == before and "saved in" not in p.stdout, p


def test_cli_resumes_although_another_saved_chat_is_broken():
    url, _ = serve(END)
    chat(url, "still here\n")
    broken = Path(STATE, "tiny", "chats", "broken.jsonl")
    broken.write_text("")  # what a full disk leaves
    try:
        p = chat(url, "", "--resume", "last")
    finally:
        broken.unlink()
    assert "still here" in p.stdout, p


def test_cli_explains_what_it_cannot_resume():
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "other.jsonl").write_text('{"a": 1}\n')
        Path(folder, "list.jsonl").write_text("[]\n")
        env = {**os.environ, "PYTHONPATH": os.getcwd()}  # "last" means the last chat of the current folder
        for name, want in [
            ("last", "no chat"),
            ("missing.jsonl", "missing.jsonl"),
            ("other.jsonl", "not a chat"),
            ("list.jsonl", "not a chat"),
        ]:
            p = subprocess.run(
                [sys.executable, "-m", "tiny", "m", "--resume", name],
                input="",
                capture_output=True,
                text=True,
                timeout=20,
                env=env,
                cwd=folder,
            )
            assert p.returncode == 2 and want in p.stderr and "Traceback" not in p.stderr, (name, p)


def test_cli_can_leave_the_chat_unsaved():
    started = time.time() - 0.01
    url, _ = serve(END, END)
    assert "saved" not in chat(url, "not this\n", "--no-log").stdout
    assert not [c for c in saved_chats(started) if c[1].get("content") == "not this"]
    env = {**os.environ, "XDG_STATE_HOME": os.devnull}
    p = subprocess.run(
        [sys.executable, "-m", "tiny", "m", "--url", url],
        input="hi\n",
        capture_output=True,
        text=True,
        timeout=20,
        env=env,
    )
    assert "ok" in p.stdout and "[the chat is not saved]" in p.stdout and p.returncode == 0, p


def test_cli_modes():
    source = """
from tiny import danger, safe, warn
@safe
def s() -> str: return "ran"
@warn
def w() -> str: return "ran"
@warn
@danger(when=lambda args: args["x"] > 1)
def both(x: int) -> str: return "ran"
@danger
def d() -> str: return "ran"
def unmarked() -> str: return "ran"
"""
    every = [("s", "{}"), ("w", "{}"), ("both", '{"x":1}'), ("both", '{"x":2}'), ("d", "{}"), ("unmarked", "{}")]
    for flags, typed, want in [
        ((), "hi\n" + "no x\n" * 5, "100000"),
        (("--mode", "auto"), "hi\n" + "no x\n" * 3, "111000"),
        (("--mode", "full-auto"), "yes\nhi\n", "111111"),
    ]:
        url, got = serve(calls(*every), END)
        p = chat_with_file(url, typed, source, *flags)
        assert "".join(str(int(x == "ran")) for x in results(got[1]["messages"])) == want, (flags, p)
        assert p.stdout.count("not asked]") == want.count("1"), p
        assert "tools: s (safe), w (warn), both (warn/danger), d (danger), unmarked (not marked)" in p.stdout, p
        assert (flags[1] if flags else "\n") + "> " in p.stdout, p


def test_cli_always_allows_only_warn():
    source = """
from tiny import danger, warn
@warn
@danger(when=lambda args: args["x"] > 1)
def both(x: int) -> str: return "ran"
@warn
def other() -> str: return "ran"
"""
    one, two = ("both", '{"x":1}'), ("both", '{"x":2}')
    url, got = serve(calls(one, one, two, ("other", "{}")), END, calls(one, two), END)
    chat_with_file(url, "hi\na\nskip it\nskip it\nagain\nskip it\n", source)
    assert [x == "ran" for x in results(got[-1]["messages"])] == [True, True, False, False, True, False], got[-1]


def test_cli_full_auto_must_be_confirmed():
    for typed in ("", "y\nhi\n", "\nyes\nhi\n", "no\nhi\n"):
        url, got = serve(END)
        p = chat(url, typed, "--mode", "full-auto")
        assert p.returncode == 1 and "not started" in p.stderr and not got, (typed, p)
    assert chat("http://127.0.0.1:1", "", "--mode", "all").returncode == 2


def test_cli_does_not_take_piped_data_for_an_answer():
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "mine.py").write_text(PING)
        for flags, requests in ((), 2), (("--mode", "full-auto"), 0):  # the y is a new message
            url, got = serve(calls(("ping", "{}")), END)
            p = chat(url, "yes\ny\n", "--tools", f"{folder}/mine.py", *flags)
            assert len(got) == requests and "pong" not in p.stdout, p


def test_cli_shows_calls_without_disguise():
    shown = describe("f", {"a": "one\r\x1b[2Ktwo\u202e", "b": "x\n[y] run", "c": [1, "時"], "d\n": ""})
    assert shown == 'f\n  b:\n    x\n    [y] run\n  a: one\\r\\x1b[2Ktwo\\u202e\n  c: [1, "時"]\n  d\\n: ', shown


def test_cli_ignores_answers_typed_before_the_question():
    if os.name == "nt":
        raise unittest.SkipTest("it needs a Unix terminal")
    import pty

    source = "import time\ndef slow() -> str:\n    print('RUNNING', flush=True)\n    time.sleep(1)\n    return 'x'\n"
    url, got = serve(calls(("slow", "{}")), calls(("slow", "{}")), END)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "slow.py").write_text(source)
        main, side = pty.openpty()
        p = subprocess.Popen(
            [sys.executable, "-m", "tiny", "m", "--tools", f"{folder}/slow.py", "--url", url],
            stdin=side,
            stdout=side,
            stderr=side,
            env={**os.environ, "NO_COLOR": "1"},
        )
        os.close(side)

        def wait_for(text, seen=""):
            while text not in seen:
                seen += os.read(main, 9999).decode()

        try:
            wait_for("> ")
            os.write(main, b"hi\n")
            wait_for("[Enter]")
            os.write(main, b"y\ny\n")  # the second y comes before the second question
            wait_for("RUNNING")
            wait_for("[Enter]")
            os.write(main, b"not now\n")
            wait_for("ok")
        finally:
            p.kill()
            p.wait()
            os.close(main)
    assert "declined" in results(got[2]["messages"])[1], got[2]


def test_cli_ctrl_c_at_the_prompt_does_not_leave():
    import builtins, io
    from unittest import mock
    from tiny.__main__ import chat as loop

    for system, key in (("darwin", "Ctrl+D"), ("linux", "Ctrl+D"), ("win32", "Ctrl+Z and Enter")):
        with (
            mock.patch.object(builtins, "input", side_effect=[KeyboardInterrupt, "hi", EOFError]),
            mock.patch.object(sys, "platform", system),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            loop(lambda task, history: take_turn(task, script(END), [make_printer(False)[1]], history, [], 10))
        assert f"[press {key} to leave]" in out.getvalue() and "ok" in out.getvalue(), out.getvalue()


def test_cli_survives_text_it_cannot_encode():
    url, got = serve(assistant("half \ud83d"), END)
    p = subprocess.run(
        [sys.executable, "-m", "tiny", "m", "--url", url], input=b"\xe4\xbd\nagain\n", capture_output=True, timeout=20
    )
    assert p.returncode == 0 and b"half" in p.stdout and len(got) == 2, p


def test_cli_drops_a_failed_turn():
    url, got = serve(500, END)
    chat(url, "one\n\ntwo\n")
    assert [m["content"] for m in got[1]["messages"] if m["role"] != "system"] == ["two"], got


def test_cli_loads_no_tools_by_default():
    with tempfile.TemporaryDirectory() as folder:
        with open(f"{folder}/tools.py", "w") as f:
            f.write("raise SystemExit('loaded')")
        p = subprocess.run(
            [sys.executable, "-m", "tiny", "m", "--url", "http://127.0.0.1:1/v1"],
            input="",
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=20,
            env={**os.environ, "PYTHONPATH": os.getcwd()},
        )
    assert p.returncode == 0 and "tools: none" in p.stdout, p


def test_cli_shows_tool_errors():
    url, _ = serve(calls(("nope", "{}")), END)
    assert "[Error in nope" in chat(url, "hi\n").stdout


def test_cli_shows_the_line_of_an_error_in_the_tools_file():
    source = "from tiny import safe\n@safe\ndef look() -> str:\n    return {}['key']\n"
    url, got = serve(calls(("look", "{}")), END)
    p = chat_with_file(url, "", source, "the task")
    assert results(got[1]["messages"]) == ["Error in look: KeyError: 'key' (mine.py, line 4)"], got[1]
    assert "KeyError: 'key' (mine.py, line 4)" in p.stderr, p
    source = "def hook(messages):\n    raise ValueError('no')\nplugins = [{'before_model': hook}]\n"
    p = chat_with_file(serve(END)[0], "", source, "the task")
    assert p.returncode == 1 and "ValueError: no (mine.py, line 2)" in p.stderr, p


def test_cli_verbose_shows_everything_the_model_returns():
    thinking = {**calls(("ping", "{}")), "content": "checking", "reasoning": "need 時間"}
    for flags, shown in ([], False), (["--verbose"], True):
        url, got = serve(thinking, END)
        out = chat_with_file(url, "hi\ny\n", PING, *flags).stdout
        assert roles(got[1]) == ["user", "assistant", "tool"], got[1]
        assert "checking" in out
        for text in ("need 時間", '"name": "ping"', "[content]"):
            assert (text in out) == shown, (text, out)
        assert out.replace("tokens", "").count("ok") == 1, out
    assert out.index("need 時間") < out.index("checking") < out.index('"name": "ping"'), out


def test_cli_shows_text_while_it_arrives():
    waiting = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(sse({"content": "first "}, end=()))
            waiting.wait(10)
            self.wfile.write(sse({"content": "second"}))

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    p = subprocess.Popen(
        [sys.executable, "-m", "tiny", "m", "--url", f"http://127.0.0.1:{server.server_port}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    timer = threading.Timer(8, p.kill)  # if nothing is shown, end the test instead of waiting forever
    timer.start()
    p.stdin.write(b"hi\n")
    p.stdin.flush()
    seen = b""
    while b"first " not in seen and (more := os.read(p.stdout.fileno(), 999)):
        seen += more
    assert b"first " in seen and b"second" not in seen, seen
    waiting.set()
    rest, _ = p.communicate(timeout=10)
    timer.cancel()
    assert rest.split()[0] == b"second", rest


def test_cli_shows_what_plugins_changed():
    source = "plugins = [{'after_model': lambda reply: {**reply, 'content': 'CHANGED'}}]"
    for flags in ((), ("-v",)):
        out = chat_with_file(serve(END)[0], "hi\n", source, *flags).stdout.replace("tokens", "")
        assert out.count("ok") == 1 and out.count("CHANGED") == 1, out


def test_cli_survives_unreachable_server():
    p = chat("http://127.0.0.1:1/v1", "hi\n")
    assert p.returncode == 0 and "[turn dropped]" in p.stdout, p


def test_cli_shows_server_error_text():
    url, _ = serve(402)
    assert "HTTP 402: no credits" in chat(url, "hi\n").stdout


def test_cli_survives_error_sent_as_success():
    url, _ = serve({"error": "overloaded"}, END)
    p = chat(url, "hi\nagain\n")
    assert p.returncode == 0 and "overloaded" in p.stdout and "ok" in p.stdout, p


def test_cli_tools_are_the_functions_in_the_file():
    url, got = serve(END)
    with tempfile.TemporaryDirectory() as folder:
        source = "from textwrap import dedent\ndef _no(): pass\ndef mine(): pass\nsame = mine\n"
        Path(folder, "mine.py").write_text(source)
        p = chat(url, "hi\n", "--tools", f"{folder}/mine.py")
    assert "tools: mine (not marked)\n" in p.stdout and [t["function"]["name"] for t in got[0]["tools"]] == ["mine"], p


def test_tools_file_can_import_a_module_next_to_it():
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "tools.py").write_text("def helper(): return 'pong'\n")
        Path(folder, "wave.py").write_text("raise ValueError")  # must not replace the standard module later
        Path(folder, "mine.py").write_text("""
from __future__ import annotations
from dataclasses import dataclass
from tools import helper
@dataclass
class Point:
    x: int
def ping() -> str: return helper()
""")
        code = (
            "from tiny.__main__ import load_file\n"
            f"print([f() for f in load_file({folder + '/mine.py'!r})[0]])\nimport wave"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert p.stdout == "['pong']\n", p


def test_cli_refuses_bad_tools_files():
    for source, want in [
        ("raise SystemExit(0)", "SystemExit"),
        ("plugins = [{'before_tools': print}]", "before_tools"),
        ("plugins = {'before_tool': print}", "before_tool"),
        ("async def f(): pass", "async"),
        ("def f(a: 'Nope'): pass", "Nope"),
        ("import os\nos.environ['MISSING']", "KeyError: 'MISSING' (mine.py, line 2)"),
    ]:
        p = chat_with_file("http://127.0.0.1:1", "", source)
        assert p.returncode == 2 and want in p.stderr and "Traceback" not in p.stderr and "<string>" not in p.stderr, (
            source,
            p,
        )
    for path in ("missing.py", ""):
        assert "cannot load or pack the tools" in chat("http://127.0.0.1:1", "", "--tools", path).stderr


def test_cli_passes_model_options():
    usual = {"model", "messages", "key", "stream", "stream_options"}
    many = ("-o", "temperature=0.7", "-o", "stop=a=b", "--option", 'x={"y": [true]}', "-o", "effort=none")
    for flags, want in [((), {}), (many, {"temperature": 0.7, "stop": "a=b", "x": {"y": [True]}, "effort": "none"})]:
        url, got = serve(END)
        chat(url, "hi\n", *flags)
        assert {k: v for k, v in got[0].items() if k not in usual} == want, got


def test_cli_refuses_bad_options():
    for flags, want in [
        (("-o", "temperature"), "NAME=VALUE"),
        (("-o", "=1"), "NAME=VALUE"),
        (("-o", "messages=1"), "messages"),
        (("-o", "num_ctx=1"), "--context"),
        (("--max-steps", "0"), "at least 1"),
        (("--tools", "a.py", "--tools", "b.py"), "--tools only once"),
    ]:
        p = chat("http://127.0.0.1:1", "", *flags)
        assert p.returncode == 2 and want in p.stderr and "Traceback" not in p.stderr, (flags, p)


def test_cli_max_steps():
    url, got = serve(*[calls(("nope", "{}"))] * 3)
    assert "[stopped: max_steps]" in chat(url, "hi\n", "--max-steps", "2").stdout and len(got) == 2, got


def test_cli_limits_tool_output():
    source = "def big() -> str:\n    return 'x' * 30000\n"
    for flags, size in (((), 16000), (("--context", "20000"), 10000)):
        url, got = serve(calls(("big", "{}")), END)
        chat_with_file(url, "hi\ny\n", source, *flags)
        assert size < len(got[1]["messages"][-1]["content"]) < size + 100


def test_cli_loads_plugins_from_tools_file():
    source = """
def add_system(messages):
    return [{"role": "system", "content": "be brief"}, *messages]
def secret() -> str:
    return "leaked"
plugins = [{"before_model": add_system, "tools": [secret]}]
"""
    url, got = serve(calls(("secret", "{}")), END)
    p = chat_with_file(url, "hi\nnot now\n", source)
    assert got[0]["messages"][0]["content"] == "be brief", p
    assert [t["function"]["name"] for t in got[0]["tools"]] == ["secret"], got[0]["tools"]
    assert "[danger] secret\n" in p.stdout and "The user declined" in got[1]["messages"][-1]["content"], p


def test_cli_survives_broken_plugin():
    url, _ = serve(END)
    p = chat_with_file(url, "hi\nhi\n", 'plugins = [{"before_model": lambda messages: 1 / 0}]')
    assert p.returncode == 0 and p.stdout.count("ZeroDivisionError") == 2, p


def test_cli_tools_file_can_wrap_the_model():
    source = """
from tiny import openai_compat, safe
def connect_model(*args, **options):
    call = openai_compat(*args, **options)
    def model(messages, tools):
        try:
            return call(messages, tools)
        except OSError:
            return call(messages, tools)
    return model
@safe
"""
    url, got = serve(503, calls(("ping", "{}")), END)
    p = chat_with_file(url, "", source + PING, "the task", "-o", "seed=7")
    assert (p.stdout, p.returncode, len(got)) == ("ok\n", 0, 3), p
    assert all((r["model"], r["seed"], r["stream"]) == ("m", 7, True) for r in got), got
    assert [t["function"]["name"] for t in got[0]["tools"]] == ["ping"], got[0]["tools"]


def test_cli_tools_file_can_bring_its_own_model():
    p = chat_with_file("http://127.0.0.1:1", "", OWN_MODEL, "the task")
    assert (p.stdout, p.returncode) == ("own ['m']\n", 0), p


def test_cli_explains_a_broken_model():
    for body, reason in [
        ("raise OSError('not signed in')", "OSError: not signed in"),
        ("raise SystemExit('not signed in')", "SystemExit: not signed in"),
        ("return None", "TypeError: connect_model must return a function"),
    ]:
        p = chat_with_file("http://127.0.0.1:1", "", f"def connect_model(*args, **options):\n    {body}\n", "the task")
        assert (p.stdout, p.returncode) == ("", 2) and reason in p.stderr and "Traceback" not in p.stderr, p


def test_cli_continues_after_losing_the_server():
    url, got = serve(calls(("ping", "{}")), 500, END)
    p = chat_with_file(url, "hi\ny\ncontinue\n", PING)
    assert "finished steps are kept" in p.stdout and "HTTP 500" in p.stdout, p
    assert roles(got[2]) == ["user", "assistant", "tool", "user"], got[2]


def test_cli_continues_after_ctrl_c():
    if os.name == "nt":
        raise unittest.SkipTest("it needs Unix signals")
    url, got = serve(calls(("slow", "{}")), END)
    with tempfile.TemporaryDirectory() as folder:
        with open(f"{folder}/slow.py", "w") as f:
            f.write(
                "import time\nfrom tiny import safe\n@safe\ndef slow() -> str:\n    print('STARTED', flush=True)\n    time.sleep(15)\n"
            )
        p = subprocess.Popen(
            [sys.executable, "-m", "tiny", "m", "--tools", f"{folder}/slow.py", "--url", url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            # Background shell jobs ignore SIGINT, and children inherit that.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )
        p.stdin.write("hi\n")
        p.stdin.flush()
        for line in p.stdout:
            if "STARTED" in line:
                break
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate("continue\n", timeout=10)
    assert p.returncode == 0 and "finished steps are kept] interrupted" in out, out
    assert "may have run" in got[1]["messages"][2]["content"] and got[1]["messages"][3]["content"] == "continue", got


def test_cli_says_when_answer_is_cut_off():
    url, _ = serve(END, finish="length")
    assert "cut off" in chat(url, "hi\n").stdout


def test_cli_context_option():
    url, got = serve(END)
    p = subprocess.run(
        [sys.executable, "-m", "tiny", "m", "--url", url, "--context", "100"],
        input="long " * 400,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "does not fit" in p.stdout and not got, p


def test_cli_explains_broken_tools_file():
    p = chat_with_file("http://127.0.0.1:1", "", "def x(:")
    assert p.returncode == 2 and "mine.py, line 1" in p.stderr and "Traceback" not in p.stderr, p


def test_cli_sends_the_system_prompt_before_the_notes_on_the_tools():
    source = '"""Call ping first."""\nfrom tiny import safe\n@safe\n' + PING
    notes = "# Using the tools\n\nCall ping first."
    for system, tools, want in (
        ("Be brief.", "", "Be brief."),
        ("- Be brief.\n- Be kind.", "", "- Be brief.\n- Be kind."),
        ("", source, notes),
        ("Be brief.", source, f"Be brief.\n\n{notes}"),
    ):
        url, got = serve(END)
        p = chat_with_file(url, "", tools, "the task", *(["--system", system] if system else []))
        assert p.returncode == 0 and got[0]["messages"] == [
            {"role": "system", "content": want},
            {"role": "user", "content": "the task"},
        ], (p, got)


def test_cli_system_prompt_needs_no_tools_and_can_change_when_a_chat_is_resumed():
    url, got = serve(END, END)
    chat(url, "one\n", "--system", "Be brief.")
    chat(url, "two\n", "--system", "Be kind.", "--resume", "last")
    assert [[m["content"] for m in request["messages"]] for request in got] == [
        ["Be brief.", "one"],
        ["Be kind.", "one", "ok", "two"],
    ], got


def test_cli_refuses_an_empty_system_prompt():  # such as from "$(cat no-such-file)"
    p = chat("http://127.0.0.1:1", "", "--system", " ")
    assert p.returncode == 2 and "the system prompt is empty" in p.stderr, p


def test_cli_does_one_task():
    source = """import os
from tiny import safe
@safe
def ping() -> str:
    os.system("echo noise")
    return "pong"
def pay() -> str: return "paid"
"""

    def one(*replies, typed="", args=("the task",)):
        url, got = serve(*replies)
        return chat_with_file(url, typed, source, *args), got

    p, got = one(calls(("ping", "{}")), END, typed="piped text\n")
    assert (p.stdout, p.returncode) == ("ok\n", 0) and "[safe, not asked] ping" in p.stderr, p
    assert got[0]["messages"] == [{"role": "user", "content": "the task\n\npiped text"}], got[0]["messages"]
    p, got = one(calls(("pay", "{}")), END)
    assert (p.stdout, p.returncode, len(got)) == ("", 1, 1) and "Nobody was there to approve pay." in p.stderr, p
    for flags in (("",), ("the task", "--mode", "full-auto")):  # piped text must not confirm it
        p, got = one(END, typed="yes\n", args=flags)
        assert (p.stdout, bool(p.returncode), got) == ("", True, []), p
    p, _ = one(500)
    assert (p.stdout, p.returncode) == ("", 1) and "HTTP 500" in p.stderr, p
    url, _ = serve(assistant("half"), finish="length")
    p = chat_with_file(url, "", source, "the task")
    assert (p.stdout, p.returncode) == ("half\n", 1) and "cut off" in p.stderr, p


def test_cli_helps_to_find_the_server_and_the_model():
    class Handler(http.server.BaseHTTPRequestHandler):
        def answer(self, code, body):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.answer(200, {"data": [{"id": "good"}, {"id": "better"}]})

        def do_POST(self):
            self.answer(404, {"error": "no such model"})

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    tiny = lambda *args: subprocess.run(
        [sys.executable, "-m", "tiny", *args], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL
    )
    p = tiny("--url", url)
    assert p.returncode == 2 and f"no model given\nModels on {url}: good, better" in p.stderr, p
    p = tiny("bad", "hi", "--url", url)
    assert p.returncode == 1 and "no such model" in p.stderr and "good, better" in p.stderr, p
    server.shutdown()
    server.server_close()
    p = tiny("good", "hi", "--url", url)
    assert p.returncode == 1 and f"cannot reach {url}, is the server running?" in p.stderr, p


def test_cli_does_not_ask_what_cannot_be_seen():
    if os.name == "nt":
        raise unittest.SkipTest("it needs a Unix terminal")
    import pty

    main, side = pty.openpty()
    url, got = serve(calls(("ping", "{}")), END)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "mine.py").write_text(PING)
        os.write(main, b"y\ny\n")
        command = [sys.executable, "-m", "tiny", "m", "the task", "--url", url, "--tools", f"{folder}/mine.py"]
        p = subprocess.run(command, stdin=side, capture_output=True, text=True, timeout=20)
    os.close(main)
    os.close(side)
    assert p.returncode == 1 and len(got) == 1 and "Nobody was there to approve ping." in p.stderr, p


def test_cli_packs_everything_into_one_file():
    url, got = serve(calls(("ping", "{}")), END)
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as away:
        Path(folder, "mine.py").write_text('"""Call ping first."""\nfrom tiny import safe\n@safe\n' + PING)
        pack = [
            sys.executable,
            "-m",
            "tiny",
            "m",
            "--url",
            url,
            "--tools",
            f"{folder}/mine.py",
            "-o",
            "seed=7",
            "--max-steps",
            "3",
            "--system",
            "Be brief.",
            "--pack",
            f"{away}/mine.pyz",
        ]
        env = {**os.environ, "API_KEY": "secret-key"}
        for bad, code in (
            (["--pack", f"{folder}/mine.py"], 2),
            (["--mode", "full-auto"], 2),
            (["a task"], 2),
            (["--resume", "last"], 2),
            (["--pack", f"{folder}/missing/x.pyz"], 2),
        ):  # the first would replace the tools
            p = subprocess.run([*pack, *bad], capture_output=True, text=True, timeout=20, env=env)
            assert p.returncode == code and "Traceback" not in p.stderr, p
        assert Path(folder, "mine.py").read_text().endswith(PING)
        p = subprocess.run(pack, capture_output=True, text=True, timeout=20, env=env)
        assert p.returncode == 0 and " KB. Whoever has it" in p.stdout and not got, p
        with zipfile.ZipFile(f"{away}/mine.pyz") as z:
            assert not any(
                secret in z.read(name)
                for name in z.namelist()
                for secret in (b"secret-key", folder.encode(), away.encode())
            )
            assert z.read("tiny/LICENSE") == Path("LICENSE").read_bytes()
        assert "ping has no docstring" in p.stderr, p  # the author can fix it
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "API_URL")}
        p = subprocess.run(
            [sys.executable, "-I", "mine.pyz", "the task"],
            capture_output=True,
            text=True,
            timeout=20,
            env=env,
            cwd=away,
            stdin=subprocess.DEVNULL,
        )
        shown = subprocess.run(
            [sys.executable, "-I", "mine.pyz", "--version"], capture_output=True, text=True, cwd=away
        )
    assert shown.stdout == f"tiny {Path('VERSION').read_text().strip()}\n", shown
    assert (p.stdout, p.returncode) == ("ok\n", 0) and results(got[1]["messages"]) == ["pong"], p
    assert "docstring" not in p.stderr, p  # others cannot
    system = "Be brief.\n\n# Using the tools\n\nCall ping first."
    assert got[0]["seed"] == 7 and got[0]["messages"][0]["content"] == system, got[0]
