"""The loop, the types of arguments, and running tools."""

import copy, enum, json, sys, threading, time
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Optional, TypedDict, Union

from tiny import approve, safe, warn
from tiny.core import explain
from tiny.schema import problem, schema

from .helpers import ADD, END, add, assistant, calls, raises, results, roles, script, user
from .helpers import run_freely as run


def boom() -> str:
    """Always fail."""
    raise RuntimeError("BOOM")


def test_each_call_keeps_its_own_result_or_error():
    model = script(calls(ADD, ("boom", "{}"), ("nope", "{}"), ("add", "{bad"), ("add", '{"a":1}')), END)
    r = results(run("t", model, [add, boom])["history"])
    for got, want in same_length(r, ["3", "BOOM", "unknown tool", "JSONDecodeError", "missing"]):
        assert want in got, (want, got)


def test_tool_without_parameters_ignores_invented_arguments():
    def ping() -> str:
        return "pong"

    r = run("t", script(calls(("ping", '{"parameters":"{}"}'), ("add", '{"a":1,"b":2,"c":3}')), END), [ping, add])
    first, second = results(r["history"])
    assert first == "pong" and "unexpected" in second


def test_schema_omits_empty_parameters():
    assert "parameters" not in schema(boom)["function"]
    assert schema(add)["function"]["parameters"]["required"] == ["a", "b"]


def test_schema_describes_nested_types():
    if sys.version_info < (3, 10):
        return  # int | None in a type hint

    def f(a: list[int], b: Literal["x", "y"], c: dict[str, int], d: int | None = None, e: int | str = 0, g=1):
        pass

    p = schema(f)["function"]["parameters"]
    assert p["required"] == ["a", "b", "c"] and p["properties"] == {
        "a": {"type": "array", "items": {"type": "integer"}},
        "b": {"type": "string", "enum": ["x", "y"]},
        "c": {"type": "object"},
        "d": {"type": "integer"},
        "e": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "g": {"type": "string"},
    }, p


def test_reply_without_content():
    assert run("t", script({"role": "assistant"}))["output"] == ""


def test_arguments_must_be_an_object():
    assert "must be an object" in results(run("t", script(calls(("add", "[1,2]")), END), [add])["history"])[0]


def test_empty_arguments_mean_no_arguments():
    def ping() -> str:
        return "pong"

    r = results(run("t", script(calls(("ping", ""), ("add", "")), END), [ping, add])["history"])
    assert r[0] == "pong" and "missing" in r[1], r


def test_model_error_keeps_finished_steps():
    def model(messages, tools):
        if messages[-1]["role"] == "tool":
            raise OSError("connection lost")
        return calls(ADD)

    r = run("t", model, [add])
    assert r["state"] == "error" and str(r["error"]) == "connection lost" and results(r["history"]) == ["3"], r


def test_interrupt_keeps_history_valid():
    def stop() -> str:
        raise KeyboardInterrupt

    r = run("t", script(calls(ADD, ("stop", "{}"), ADD)), [add, stop])
    first, second, third = results(r["history"])
    assert r["state"] == "interrupted" and first == "3", r
    assert "may have run" in second and "not run" in third, r


def test_wrong_arguments_are_reported_and_not_run():
    if sys.version_info < (3, 10):
        return  # int | None in a type hint
    ran = []

    def f(a: int, b: float = 0.5, c: Literal["x"] = "x", d: list[int] | None = None, e: int | str = 0) -> str:
        ran.append((a, b, c, d, e))
        return "ran"

    def ask(*arguments):
        ran.clear()
        return results(run("t", script(calls(*[("f", a) for a in arguments]), END), [f])["history"])

    bad = [
        '{"a":"2"}',
        '{"a":true}',
        '{"a":1.5}',
        '{"a":null}',
        '{"a":1,"c":"z"}',
        '{"a":1,"d":[1,"2"]}',
        '{"a":1,"e":[]}',
        "{}",
    ]
    wanted = [
        "a must be integer, not string",
        "not boolean",
        "not number",
        "not null",
        "c must be one of",
        "d[1] must be integer",
        "e must be",
        "missing a",
    ]
    for got, want in same_length(ask(*bad), wanted):
        assert got.startswith("Error in f") and want in got, (want, got)
    assert not ran
    assert ask('{"a":1,"b":2,"d":[1],"e":"s"}', '{"a":1,"b":null,"d":null}') == ["ran", "ran"]
    assert ran == [(1, 2, "x", [1], "s"), (1, 0.5, "x", None, 0)], ran  # null means "not given"


def test_required_parameter_can_be_null():
    if sys.version_info < (3, 10):
        return  # int | None in a type hint

    def f(a: str | None) -> str:
        return repr(a)

    r = run("t", script(calls(("f", '{"a":null}'), ("f", "{}")), END), [f])
    assert results(r["history"])[0] == "None" and "missing a" in results(r["history"])[1], r


def test_own_parameters_are_checked():
    def search(**args):
        return repr(args)

    search.parameters = {
        "type": "object",
        "required": ["title"],
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "tag": {"type": ["string", "null"]},
            "filter": {"type": "object", "required": ["year"], "properties": {"year": {"type": "integer"}}},
        },
    }
    bad = [
        '{"titel":"x"}',
        '{"title":"x","year":1}',
        '{"title":"x","filter":{}}',
        '{"title":"x","filter":{"year":"1"}}',
    ]
    good = '{"title":"x","tag":null}'
    *errors, last = results(run("t", script(calls(*[("search", a) for a in [*bad, good]]), END), [search])["history"])
    wanted = ["missing title", "year is not allowed", "filter is missing year", "filter.year must be"]
    for got, want in same_length(errors, wanted):
        assert want in got, (want, got)
    assert last == "{'title': 'x', 'tag': None}", last


def test_cut_off_reply_does_not_run_its_tools():
    ran = []

    def write(text: str) -> str:
        ran.append(text)
        return "saved"

    cut = {**calls(("write", '{"text":"hal"}')), "finish_reason": "length"}
    r = run("t", script(cut, calls(("write", '{"text":"half"}')), END), [write])
    first, second = results(r["history"])
    assert ran == ["half"] and "not run" in first and second == "saved" and r["state"] == "done", r


def test_after_tool_sees_arguments_and_success():
    seen = []

    def after_tool(name, args, result, ok):
        seen.append((name, args, ok))
        return result

    run("t", script(calls(ADD, ("boom", "{}"), ("add", "{bad")), END), [add, boom], [{"after_tool": after_tool}])
    assert seen == [("add", {"a": 1, "b": 2}, True), ("boom", {}, False), ("add", {}, False)], seen


def test_before_finish_can_send_the_answer_back():
    good = {"role": "assistant", "content": "good"}
    check = {"before_finish": lambda messages: None if messages[-1]["content"] == "good" else "Try again."}
    r = run("t", script(END, good), [], [check])
    assert r["state"] == "done" and r["output"] == "good", r
    assert [m["content"] for m in r["history"]] == ["t", "ok", "Try again.", "good"], r
    assert run("t", lambda messages, tools: END, [], [check], max_steps=3)["state"] == "max_steps"


def test_after_tool_error_keeps_the_result():
    r = run("t", script(calls(ADD, ADD)), [add], [{"after_tool": lambda name, args, result, ok: 1 / 0}])
    first, second = results(r["history"])
    assert r["state"] == "error" and isinstance(r["error"], ZeroDivisionError), r
    assert first == "3" and "not run" in second, r


def test_tool_can_bring_its_own_parameters():
    def search(**args):
        """Search."""
        return repr(args)

    search.parameters = {
        "type": "object",
        "required": ["code"],
        "properties": {
            "code": {"type": ["string", "null"], "description": "Shelf code"},
            "filter": {"type": "object", "properties": {"year": {"type": "integer"}}},
        },
    }
    assert schema(search)["function"] == {"name": "search", "description": "Search.", "parameters": search.parameters}
    r = run("t", script(calls(("search", '{"code":"007"}')), END), [search])
    assert results(r["history"]) == ["{'code': '007'}"], r
    search.parameters = {"type": "object", "properties": {}}
    assert "parameters" not in schema(search)["function"]
    assert results(run("t", script(calls(("search", '{"made": "up"}')), END), [search])["history"]) == ["{}"]


def ids(history):
    called = [c["id"] for m in history for c in m.get("tool_calls", ())]
    return called, [m["tool_call_id"] for m in history if m["role"] == "tool"]


def test_every_call_has_its_own_result():
    def stop() -> str:
        raise KeyboardInterrupt

    for middle in (ADD, ("stop", "{}")):
        called, answered = ids(run("t", script(calls(ADD, middle, ADD, ADD), END), [add, stop])["history"])
        assert called == answered == ["c0", "c1", "c2", "c3"], (called, answered)


def test_calls_without_id_get_one():
    reply = calls(ADD, ADD)
    for call in reply["tool_calls"]:
        del call["id"]
    called, answered = ids(run("t", script(reply, END), [add])["history"])
    assert called == answered and len(set(called)) == 2, called


def test_plugins_and_tools_cannot_change_history():
    def edit(messages):
        messages[-1]["content"] += "!"
        return messages

    def clear(messages):
        messages.clear()

    def pop(o: dict) -> str:
        return o.pop("k")

    before = [user("one"), assistant("two")]
    kept = copy.deepcopy(before)
    model = script(calls(("pop", {"o": {"k": "v"}})), END)
    r = run("t", model, [pop], [{"before_model": edit, "before_finish": clear}], history=before)
    assert before == kept and model.seen[0][-1]["content"] == "t!"
    assert [m["content"] for m in r["history"]] == ["one", "two", "t", "", "v", "ok"], r
    assert r["history"][3]["tool_calls"][0]["function"]["arguments"] == {"o": {"k": "v"}}, r


def test_before_tool_cannot_change_the_call():
    lock = threading.Lock()  # a default that cannot be copied

    def pay(amount: int, to: dict, db=lock) -> str:
        return f"{amount} {to['name']} {db is lock}"

    def change(name, args):
        args["to"]["name"] = "eve"
        args.update(amount=999, db=None, extra=1)

    asked = []

    def ask(name, args):
        asked.append(f"{args['amount']} {args['to']['name']}")
        change(name, args)
        return True

    for plugins in ([approve([pay], ask), {"before_tool": change}], [{"before_tool": change}, approve([pay], ask)]):
        asked.clear()
        r = run("t", script(calls(("pay", '{"amount":1,"to":{"name":"ann"}}')), END), [pay], plugins)
        assert asked == ["1 ann"] and results(r["history"]) == ["1 ann True"], (asked, r)


def test_hook_that_returns_nothing_changes_nothing():
    names = ["before_model", "after_model", "after_tool", "before_finish"]
    r = run("t", script(calls(ADD), END), [add], [{n: lambda *args: None for n in names}])
    assert r["state"] == "done" and r["output"] == "ok" and results(r["history"]) == ["3"], r


def test_after_model_can_change_the_reply():
    change = {"after_model": lambda reply: {**reply, "content": "new"}}
    assert run("t", script(END), plugins=[change])["output"] == "new"


def test_bad_plugins_and_tools_are_refused():
    async def later() -> str:
        return "x"

    for bad in ({"before_tools": print}, "before_tool"):
        assert "before_tool" in raises(ValueError, run, "t", script(END), [], [bad])
    assert "async" in raises(ValueError, run, "t", script(END), [later])


def test_hook_cannot_exit_the_program():
    r = run("t", script(calls(ADD), END), [add], [{"after_tool": lambda *args: sys.exit("bye")}])
    assert r["state"] == "error" and results(r["history"]) == ["3"], r


def test_extra_parameters_are_optional():
    def f(q: str, *args, **options) -> str:
        return f"{q} {options}"

    f_schema = schema(f)["function"]["parameters"]
    assert list(f_schema["properties"]) == f_schema["required"] == ["q"], f_schema
    r = run("t", script(calls(("f", '{"q":"x"}'), ("f", '{"q":"x","n":1}')), END), [f])
    assert results(r["history"]) == ["x {}", "x {'n': 1}"], r


def test_own_parameters_without_properties():
    def save(**args) -> str:
        return repr(args)

    for own in (
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"type": "object", "anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
    ):
        save.parameters = own
        assert schema(save)["function"]["parameters"] == own
        r = run("t", script(calls(("save", '{"a":"x"}'), ("save", '{"c":5}')), END), [save])
        first, second = results(r["history"])
        assert first == "{'a': 'x'}" and second.startswith("Error"), (own, second)


def test_mixed_literals_and_lists_with_null():
    if sys.version_info < (3, 10):
        return  # int | None in a type hint

    def f(a: Literal[1, "auto", None], b: list[int | None]) -> str:
        return repr((a, b))

    good = ['{"a":"auto","b":[1,null]}', '{"a":1,"b":[]}', '{"a":null,"b":[]}']
    r = run("t", script(calls(*[("f", g) for g in good], ("f", '{"a":2,"b":[]}')), END), [f])
    *ran, refused = results(r["history"])
    assert ran == ["('auto', [1, None])", "(1, [])", "(None, [])"] and "one of" in refused, r


class Color(enum.Enum):
    RED = "red"
    BLUE = 2


class Named(TypedDict):
    name: str


class Trip(Named, total=False):
    days: list[date]


def test_schema_describes_dates_enums_and_typed_dicts():
    def f(day: date, at: datetime, file: Path, color: Color, trip: Trip):
        pass

    day = {"type": "string", "format": "date"}
    p = schema(f)["function"]["parameters"]["properties"]
    assert p == {
        "day": day,
        "at": {"type": "string", "format": "date-time"},
        "file": {"type": "string"},
        "color": {"type": ["string", "integer"], "enum": ["red", 2]},
        "trip": {
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string"}, "days": {"type": "array", "items": day}},
        },
    }, p

    class Odd(enum.Enum):
        A = object()

    def g(odd: Odd):
        pass

    assert "Odd" in raises(ValueError, schema, g)


def test_tools_get_the_types_of_their_hints():
    got, asked = [], []

    def f(
        day: date,
        at: datetime,
        file: Path,
        color: Color,
        trip: Trip,
        either: Union[date, str],
        maybe: Optional[date] = None,
        start: date = "today",
        free: list[date] = [date(2026, 1, 1)],
    ):
        got.append([day, at, file, color, trip, either, maybe, start, free])

    given = {
        "day": "2026-01-31",
        "at": "2026-01-31T09:30:00Z",
        "file": "a/b",
        "color": 2,
        "trip": {"name": "x", "days": ["2026-02-01"]},
        "either": "soon",
    }
    bad = [
        {**given, "day": "tomorrow"},
        {**given, "trip": {"name": "x", "days": ["2026-02-30"]}},
        {**given, "color": 3},
    ]
    r = run(
        "t",
        script(calls(*[("f", json.dumps(args)) for args in [given, *bad]]), END),
        [f],
        [approve([f], lambda name, args: asked.append(copy.deepcopy(args)) or True)],
    )
    assert got == [
        [
            date(2026, 1, 31),
            datetime.fromisoformat("2026-01-31T09:30:00+00:00"),
            Path("a/b"),
            Color.BLUE,
            {"name": "x", "days": [date(2026, 2, 1)]},
            "soon",
            None,
            "today",
            [date(2026, 1, 1)],
        ]
    ], (got, r)
    # Only the valid call is asked about, as the model wrote it.
    assert asked == [{**given, "maybe": None, "start": "today", "free": [date(2026, 1, 1)]}], asked
    _, day, days, color = results(r["history"])
    assert "tomorrow" in day and "Error in f: ValueError" in days and "one of" in color, r


def test_problem_follows_json_schema():
    pattern = {"type": "object", "patternProperties": {"^x-": {}}, "additionalProperties": False}
    for value, spec, valid in [
        (1, {"type": "number"}, True),
        (True, {"enum": [0, 1]}, False),
        (1, {"enum": [0, 1]}, True),
        ({"a": 1}, {"properties": {"a": True}}, True),
        ({"a": 1}, {"properties": {"a": False}}, False),
        ({"k": 5}, {"additionalProperties": {"type": "string"}}, False),
        ({"x-a": 1}, pattern, True),
        ([1], {"items": False}, False),
        (1, {"$ref": "#/x"}, True),
    ]:
        assert (problem(value, spec) == "") is valid, (value, spec, problem(value, spec))


def test_answer_sent_back_on_the_last_step_is_returned():
    r = run("t", script(END), plugins=[{"before_finish": lambda messages: "Again."}], max_steps=1)
    assert r["state"] == "max_steps" and r["output"] == "ok", r


def test_before_finish_is_skipped_when_cut_off_and_asks_every_plugin():
    again = {"before_finish": lambda messages: "Again."}
    assert run("t", script({**END, "finish_reason": "length"}), plugins=[again])["state"] == "cut_off"
    accept = {"before_finish": lambda messages: None}
    assert run("t", script(END), plugins=[accept, again], max_steps=1)["state"] == "max_steps"


def three_tools(log, wait=0.3):
    def note(name, wait=0):
        log.append(f"{name} starts")
        time.sleep(wait)
        log.append(f"{name} ends")
        return name

    @safe
    def one() -> str:
        return note("one", wait)

    @safe
    def two() -> str:
        return note("two", wait)

    @warn
    def three() -> str:
        return note("three")

    return [one, two, three]


def test_safe_tools_run_at_the_same_time_and_the_rest_in_order():
    log, seen = [], []
    model = script(calls(("three", "{}"), ("one", "{}"), ("nope", "{}"), ("two", "{}"), ("three", "{}")), END)
    after = {"after_tool": lambda name, args, text, ok: seen.append(name) or text + "!"}
    r = run("t", model, three_tools(log), [after])
    assert [x.split(":")[0] for x in results(r["history"])] == ["three!", "one!", "Error in nope", "two!", "three!"], r
    assert log.index("two starts") < log.index("one ends") and log.index("one starts") < log.index("two ends"), log
    assert [x for x in log if "three" in x] == ["three starts", "three ends"] * 2 and len(seen) == 5, (log, seen)


def test_safe_tools_do_not_wait_for_a_question():
    log, during = [], []

    def ask(name, args):
        time.sleep(0.3)
        during.extend(log)
        return True

    tools = three_tools(log, 0.05)
    run("t", script(calls(("three", "{}"), ("one", "{}"), ("two", "{}")), END), tools, [approve(tools, ask)])
    assert "one ends" in during and "two ends" in during and "three starts" not in during, during


def test_tools_that_run_at_the_same_time_can_fail_or_be_stopped():
    @safe
    def bad() -> str:
        raise OSError("gone")

    tools, both = [bad, *three_tools([], 0.4)], calls(("bad", "{}"), ("one", "{}"), ("three", "{}"))
    r = run("t", script(both, END), tools)
    gone = f"Error in bad: OSError: gone (test_core.py, line {bad.__code__.co_firstlineno + 2})"
    assert results(r["history"]) == [gone, "one", "three"], r

    def broken(name, args, text, ok):
        raise ValueError("hook")

    r = run("t", script(both, END), tools, [{"after_tool": broken}])
    assert r["state"] == "error" and len(results(r["history"])) == 3, r

    def stop(name, args):
        if name == "three":
            time.sleep(0.1)
            raise KeyboardInterrupt

    r = run("t", script(both, END), tools, [{"before_tool": stop}])
    want = [
        gone,
        "Stopped before a result was recorded. The tool may have run, so check first.",
        "three was not run. The user stopped it.",
    ]
    assert r["state"] == "interrupted" and results(r["history"]) == want, r
    time.sleep(0.5)  # a result that comes too late must not change the history
    assert results(r["history"]) == want, r


def test_errors_say_where_they_come_from():
    def bare() -> str:
        raise AssertionError

    def through() -> str:
        return bare()

    def query() -> str:
        raise SyntaxError("bad query")

    def evaluates() -> str:
        return eval("1/0", globals())

    r = run(
        "t",
        script(calls(("bare", "{}"), ("through", "{}"), ("query", "{}"), ("evaluates", "{}")), END),
        [bare, through, query, evaluates],
    )
    assert results(r["history"]) == [
        f"Error in bare: AssertionError (test_core.py, line {bare.__code__.co_firstlineno + 1})",
        f"Error in through: AssertionError (test_core.py, line {bare.__code__.co_firstlineno + 1})",
        f"Error in query: SyntaxError: bad query (test_core.py, line {query.__code__.co_firstlineno + 1})",
        f"Error in evaluates: ZeroDivisionError: division by zero (test_core.py, line {evaluates.__code__.co_firstlineno + 1})",
    ]
    try:
        compile("def x(:", "other.py", "exec")
    except SyntaxError as e:
        assert explain(e, __name__).count("line") == 1, explain(e, __name__)


def test_inbox_adds_messages_and_runs_their_calls():
    again = calls(ADD)
    del again["tool_calls"][0]["id"]
    waiting = [[], [{"role": "user", "content": "also this"}, again], []]
    seen = []

    def model(messages, tools, replies=iter([calls(ADD), END])):
        seen.append(roles({"messages": messages}))
        return next(replies)

    r = run("t", model, [add], inbox=lambda: waiting.pop(0) if waiting else [])
    assert seen[-1] == ["user", "assistant", "tool", "user", "assistant", "tool"], seen
    ids = [m["tool_call_id"] for m in r["history"] if m["role"] == "tool"]
    assert r["output"] == "ok" and len(set(ids)) == 2, r


def test_tool_cannot_exit_the_program():
    def leave() -> str:
        sys.exit("bye")

    assert "SystemExit: bye" in results(run("t", script(calls(("leave", "{}")), END), [leave])["history"])[0]


def notes(data):
    def remember(key: str, value: str) -> str:
        data[key] = value
        return "saved"

    return {"tools": [remember]}


def test_duplicate_tool_names_are_rejected():
    def remember() -> str:
        return "mine"

    try:
        run("t", script(END), [remember], [notes({})])
    except ValueError as e:
        assert "remember" in str(e)
    else:
        raise AssertionError("accepted")


def test_plugin_can_bring_tools():
    saved = {}
    run("t", script(calls(("remember", '{"key":"k","value":"v"}')), END), plugins=[notes(saved)])
    assert saved == {"k": "v"}


def test_max_steps_and_history():
    assert run("t", script(calls(ADD), calls(ADD)), [add], max_steps=2)["state"] == "max_steps"
    first = run("one", script(END))["history"]
    model = script(END)
    run("two", model, history=first)
    assert [m["content"] for m in model.seen[0]] == ["one", "ok", "two"]


def same_length(a, b):
    assert len(a) == len(b), (a, b)
    return zip(a, b)
