"""The tools and lessons in examples/."""

import json, os, signal, tempfile, threading, time, unittest
from pathlib import Path

from tiny import approve, run
from tiny.__main__ import load_file
from tiny.risk import risk

from .helpers import END, calls, chat, raises, results, script

if not Path("examples").exists():
    raise unittest.SkipTest("it needs examples/")


def test_cli_loads_the_included_tools():
    p = chat("http://127.0.0.1:1", "", "--tools", "examples/tools.py")
    assert p.returncode == 0 and all(f.__name__ in p.stdout for f in load_file("examples/tools.py")[0]), p


def test_the_shop_example():
    (find, refund), plugins, _, notes = load_file("examples/shop.py")
    assert [order["item"] for order in find("Ms. Lin")] == ["desk lamp", "teapot"] and not find("Peter")
    assert (risk(find, {}), risk(refund, {}), plugins) == ("safe", "danger", []) and "order" in notes
    assert refund(1042, 42) == "paid 42 back to Mei Lin"
    for amount in (0, -5, 43):
        try:
            refund(1042, amount)
        except ValueError:
            continue
        raise AssertionError(amount)


def test_basic_tools():
    tools = {f.__name__: f for f in load_file("examples/tools.py")[0]}
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/a.txt"
        tools["write_file"](path, "第一行\n")
        assert tools["read_file"](path) == "第一行\n" and tools["now"]()
        raises(UnicodeError, tools["write_file"], path, "\ud83d")
        assert tools["read_file"](path) == "第一行\n"  # a failed write keeps the old file
    out = tools["run_command"]("echo hi; echo oops >&2; exit 3")
    assert "hi" in out and "oops" in out and "exit code 3" in out, out


def test_run_command_stops_everything_it_started():
    run_command = {f.__name__: f for f in load_file("examples/tools.py")[0]}["run_command"]
    with tempfile.TemporaryDirectory() as folder:
        ticks = Path(folder, "ticks")
        loop = f"echo started; (while true; do echo x >> '{ticks}'; sleep 0.1; done) | cat"

        def is_quiet():
            size = ticks.stat().st_size
            time.sleep(0.5)
            return size > 0 and ticks.stat().st_size == size

        run_command.__globals__["TIMEOUT"] = 1
        out = run_command(loop)
        assert "started" in out and "stopped after 1 seconds" in out and is_quiet(), out
        ticks.unlink()
        run_command.__globals__["TIMEOUT"] = 60
        old = signal.signal(signal.SIGINT, signal.default_int_handler)
        threading.Timer(1, os.kill, (os.getpid(), signal.SIGINT)).start()
        try:
            raises(KeyboardInterrupt, run_command, loop)
        finally:
            signal.signal(signal.SIGINT, old)
        assert is_quiet()


def test_builtin_tools_risk():
    tools = {f.__name__: f for f in load_file("examples/tools.py")[0]}
    if "write_file" in tools:  # the user may have removed it
        for path, level in (("pyproject.toml", "danger"), ("no-such-file", "warn")):
            assert risk(tools["write_file"], {"path": path, "content": ""}) == level


def asked_in(lesson, mode, *pairs):
    """Run calls with the tools of a lesson. Return which ones were asked about, and the results."""
    tools, plugins, *_ = load_file(f"examples/{lesson}/tools.py")
    asked = []
    ask = lambda name, args: asked.append((name, args.get("amount", args.get("status")))) or True
    r = run(
        "t",
        script(calls(*[(name, json.dumps(args)) for name, args in pairs]), END),
        tools,
        [*plugins, approve(tools, ask, mode)],
    )
    return asked, results(r["history"])


def test_lesson_2_asks_as_its_table_says():
    pairs = [
        ("find_order", {"order_id": 1042}),
        ("add_note", {"order_id": 1042, "text": "lost"}),
        ("refund", {"order_id": 1042, "amount": 42}),
        ("cancel_order", {"order_id": 1042}),
    ]
    for mode, names in [
        ("ask", ["add_note", "refund", "cancel_order"]),
        ("auto", ["refund", "cancel_order"]),
        ("full-auto", []),
    ]:
        asked, got = asked_in("002-tools-and-modes", mode, *pairs)
        assert [name for name, _ in asked] == names and not any("Error" in result for result in got), (mode, asked, got)


def test_lesson_3_asks_depending_on_the_arguments():
    pairs = [
        ("refund", {"order_id": 1043, "amount": 18}),
        ("refund", {"order_id": 1042, "amount": 42}),
        ("refund", {"order_id": 1044, "amount": 250}),
        ("set_status", {"order_id": 1042, "status": "sent"}),
        ("set_status", {"order_id": 1042, "status": "cancelled"}),
    ]
    for mode, want in [("ask", [42, 250, "sent", "cancelled"]), ("auto", [250, "cancelled"]), ("full-auto", [])]:
        asked, got = asked_in("003-several-permissions", mode, *pairs)
        assert [what for _, what in asked] == want and not any("Error" in result for result in got), (mode, asked, got)
