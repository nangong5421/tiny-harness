"""Approval, risk, and keeping the context small."""

from pathlib import Path

from tiny import approve, clear_old, danger, fit_context, limit_output, run, safe, warn
from tiny.__main__ import describe
from tiny.risk import describe_risk, risk

from .helpers import ADD, END, add, assistant, calls, raises, results, run_freely, script, tool, user


def test_denied_tool_does_not_run():
    ran = []

    def danger() -> str:
        ran.append(1)
        return "done"

    r = run("t", script(calls(("danger", "{}")), END), [danger], [approve(["danger"], lambda *_: False)])
    assert not ran and "The user declined" in results(r["history"])[0]


def test_only_a_refusal_looks_like_one():
    def refuse(name, args):
        raise PermissionError("Too expensive.")

    def crash(name, args):
        raise KeyError("x")

    def locked() -> str:
        raise PermissionError("no access")

    seen = []

    def after(name, args, result, ok):
        seen.append((args, ok))

    for tool, call, plugin, want in [
        (add, ADD, {"before_tool": refuse}, "add was not run. Too expensive."),
        (add, ADD, {"before_tool": crash}, "Error in add: KeyError: 'x'"),
        (locked, ("locked", "{}"), {"before_tool": crash}, "Error in locked: KeyError: 'x' (test_plugins.py, line "),
        (locked, ("locked", "{}"), {}, "Error in locked: PermissionError: no access (test_plugins.py, line "),
    ]:
        r = run_freely("t", script(calls(call), END), [tool], [plugin, {"after_tool": after}])
        assert results(r["history"])[0].startswith(want), r
    assert seen == [({"a": 1, "b": 2}, False)] * 2 + [({}, False)] * 2, seen


def test_clear_old_changes_the_view_only():
    model = script(calls(ADD), calls(ADD), END)
    r = run_freely("t", model, [add], [clear_old(keep=1)])
    assert results(model.seen[-1]) == ["[cleared]", "3"] and results(r["history"]) == ["3", "3"]


def test_clear_old_can_clear_everything():
    messages = [user("t"), *[tool("x")] * 4, assistant("a")]
    assert clear_old(keep=0)["before_model"](messages) == [user("t"), *[tool("[cleared]")] * 4, assistant("a")]
    assert clear_old(keep=5)["before_model"](messages) == messages


def test_clear_old_keeps_results_the_model_has_not_seen():
    model = script(calls(*[ADD] * 5), END)
    run_freely("t", model, [add], [clear_old(keep=3)])
    assert results(model.seen[-1]) == ["3"] * 5


def test_limit_output_keeps_both_ends():
    limit = limit_output(max_chars=10)["after_tool"]
    assert limit("t", {}, "a" * 10, True) == "a" * 10
    assert limit("t", {}, "start" + "x" * 90 + "-end.", True) == "start\n[... 90 characters cut ...]\n-end."


def test_approve_asks_for_the_named_tools_only():
    asked = []

    def no(name, args):
        asked.append(name)
        return "n"  # only True allows the call

    for names, want in [(["add"], ["add"] * 2), ((n for n in ["add"]), ["add"] * 2), ("add", ["add"] * 2), (["x"], [])]:
        asked.clear()
        r = run_freely("t", script(calls(ADD, ADD), END), [add], [approve(names, no)])
        assert asked == want and all(("declined" in x) == bool(want) for x in results(r["history"])), (want, asked, r)
    asked.clear()
    run_freely("t", script(calls(("add", '{"a":1,"b":2,"c":3}')), END), [add], [approve(["add"], no)])
    assert not asked  # a call that cannot run is not worth asking about


def test_risk_is_the_highest_mark():
    def fail(args):
        raise KeyError

    def change(args):
        args.clear()

    big = lambda args: args["x"] > 1
    args = {"x": 1}
    for marks, level, name in [
        ([], "danger", "not marked"),
        ([safe], "safe", "safe"),
        ([warn], "warn", "warn"),
        ([danger, safe], "danger", "danger"),
        ([safe, danger], "danger", "danger"),
        ([warn, danger(when=big)], "warn", "warn/danger"),
        ([danger(when=lambda args: True), warn], "danger", "warn/danger"),
        ([safe, warn(when=big), danger(when=big)], "safe", "safe/warn/danger"),
        ([safe, danger(when=fail)], "danger", "safe/danger"),
        ([danger(when=big)], "danger", "danger"),
        ([warn(when=big)], "danger", "danger"),
        ([warn(when=lambda args: True)], "danger", "danger"),
        ([safe, warn(when=change)], "safe", "safe/warn"),
    ]:

        def f():
            pass

        for mark in marks:
            f = mark(f)
        assert (risk(f, args), describe_risk(f)) == (level, name) and args == {"x": 1}, (level, name, f.risks)


def test_approve_modes():
    ran = []

    def tool(name, mark):
        def f():
            ran.append(name)

        f.__name__ = name
        return mark(f)

    tools = [tool("s", safe), tool("w", warn), tool("d", danger), tool("u", lambda f: f)]
    for mode, asked in [("ask", "wdu"), ("auto", "du"), ("full-auto", "")]:
        questions, told = [], []
        ask, notify = lambda name, args: questions.append(name) or "no", lambda name, args: told.append(name)
        ran.clear()
        run("t", script(calls(*[(n, "{}") for n in "swdu"]), END), tools, [approve(tools, ask, mode, notify)])
        free = [n for n in "swdu" if n not in asked]
        assert questions == list(asked) and ran == told == free, (mode, questions, told, ran)
    raises(KeyError, approve, tools, None, "full")


def test_only_safe_tools_need_no_approval():
    def unmarked():
        pass

    @warn
    def w():
        pass

    @danger
    def f():
        pass

    @warn
    @danger(when=lambda args: False)
    def g():
        pass

    no = lambda name, args: False

    @safe
    @warn(when=lambda args: False)
    def safe_warn():
        pass

    @safe
    @danger(when=lambda args: False)
    def safe_danger():
        pass

    for tool in (unmarked, w, f, g, safe_warn, safe_danger):
        for plugins in ([], [approve([add], no)], [{"before_tool": lambda name, args: None}]):
            assert f"need approval: {tool.__name__} (" in raises(ValueError, run, "t", script(END), [tool], plugins)
        assert f"need approval: {tool.__name__} (" in raises(ValueError, run, "t", script(END), [], [{"tools": [tool]}])
        for covered in ([tool], tool, tool.__name__):
            assert run("t", script(END), [tool], [approve(covered, no)])["output"] == "ok"
    error = raises(ValueError, run, "t", script(END), [unmarked, safe(add), g])
    assert "unmarked (not marked), g (warn/danger)" in error and "approve([unmarked, g], ask)" in error, error
    assert run("t", script(END), [add])["output"] == "ok"
    del add.risks


def long_task(window, steps, silent=True, reasoning=False):
    """A model that reads a long file each step, on a server with the given window."""
    sent = []

    def model(messages, tools):
        sent.append(messages)
        size = lambda ms: sum(len(str(m.get("content"))) // 4 + 10 for m in ms)
        kept = list(messages)
        while silent and size(kept) > window:  # like Ollama: drop the oldest, report what is left
            kept.pop(0)
        reply = calls(("read", "{}")) if len(sent) < steps else END
        return {**reply, **({"reasoning": "hmm"} if reasoning else {}), "usage": {"prompt_tokens": size(kept)}}

    model.sent = sent
    return model


def read() -> str:
    return "word " * 400


def test_fit_context_keeps_system_and_task():
    model = long_task(window=4000, steps=12)
    r = run_freely("the task", model, [read], [fit_context(4000)], system="be brief", max_steps=12)
    assert r["state"] == "done", r["state"]
    for view in model.sent:
        assert [m["content"] for m in view[:2]] == ["be brief", "the task"]
        assert view[-1]["role"] == "user" or view[-1]["content"] == read()
    assert "[cleared]" in results(model.sent[-1]) and "[cleared]" not in results(r["history"])


def test_fit_context_changes_nothing_when_there_is_room():
    model = long_task(window=99999, steps=5)
    r = run_freely("t", model, [read], [fit_context(99999)])
    assert r["state"] == "done" and model.sent[-1] == r["history"][:-1]


def test_fit_context_notices_a_smaller_server():
    for max_tokens in (8000, None):
        for reasoning in (False, True):
            model, plugin = long_task(window=4000, steps=20, reasoning=reasoning), fit_context(max_tokens)
            r = run_freely("the task", model, [read], [plugin], max_steps=20)
            assert r["state"] == "error" and "dropped older messages" in str(r["error"]), r["state"]
            assert len(model.sent) <= 9, len(model.sent)
            r = run_freely("continue", model, [read], [plugin], history=r["history"], max_steps=20)
            assert r["state"] == "done", r.get("error")


def test_clearing_rarely_changes_the_start_of_the_prompt():
    for plugin, most in ((clear_old(keep=4), 10), (fit_context(8000), 10)):  # of 39 steps
        model = long_task(window=99999, steps=40)
        assert run_freely("t", model, [read], [plugin], max_steps=40)["state"] == "done"
        pairs = list(zip(model.sent, model.sent[1:]))
        changed = sum(after[: len(before)] != before for before, after in pairs)
        assert 0 < changed <= most, changed
        assert all(results(view)[-1] == read() for view in model.sent[1:])


def test_fit_context_forgets_what_it_cleared_when_a_new_chat_starts():
    plugin = fit_context(1000)
    start = [user("t"), assistant("a"), tool("w" * 2000), assistant("b")]
    view = plugin["before_model"]([*start, tool("w" * 2000), assistant("c")])
    assert view[2]["content"] == "[cleared]"
    assert plugin["before_model"](start) == start


def test_fit_context_says_when_nothing_can_be_cleared():
    r = run_freely("long " * 4000, script(END), plugins=[fit_context(1000)])
    assert r["state"] == "error" and "does not fit" in str(r["error"]), r


def fit(limit, *messages):
    return [m["content"] for m in fit_context(limit)["before_model"](list(messages))]


def test_fit_context_clears_tools_then_replies_and_keeps_the_latest_step():
    big = "w" * 2000
    assert fit(1000, user("t"), assistant(big), tool(big), user("x"), assistant("b"), user("y")) == [
        "t",
        big,
        "[cleared]",
        "x",
        "b",
        "y",
    ]
    talk = [user("t"), assistant(big), user("x"), assistant(big), user("y")]
    assert fit(1000, *talk) == ["t", "[cleared]", "x", big, "y"]
    assert fit(1000, user("t"), assistant("a"), tool(big), assistant("b"), tool("w" * 3200))[2:] == [
        "[cleared]",
        "b",
        "w" * 3200,
    ]
    for size, cleared in ((3300, True), (2400, False)):  # above and below 75%
        assert (fit(1000, user("t"), assistant("a"), tool("w" * size), assistant("b"))[2] == "[cleared]") is cleared


def test_fit_context_counts_chinese_calls_and_images():
    assert "does not fit" in raises(RuntimeError, fit, 1000, user("字" * 1100))
    call = {**assistant(""), "tool_calls": [{"function": {"name": "f", "arguments": "x" * 5000}}]}
    assert "does not fit" in raises(RuntimeError, fit, 1000, call)
    image = {"type": "image_url", "image_url": {"url": "data:" + "x" * 90000}}
    assert fit(4000, user([{"type": "text", "text": "look"}, image]))


def sizes(plugin, *steps):
    """Send growing conversations through the plugin. Each step is (messages to add, tokens reported, agent if any)."""
    messages = []
    for added, tokens, *agent in steps:
        messages += added
        plugin["before_model"](messages)
        plugin["after_model"]({"usage": {"prompt_tokens": tokens, **({"agent": agent[0]} if agent else {})}})


def test_fit_context_gives_no_false_alarm():
    table = tool("─" * 2100)  # estimated at 2100 tokens, but a real tokenizer needs about 480
    sizes(fit_context(), ([user("t")], 100), ([assistant(""), table], 580))
    long = "r" * 900
    for thinking in ({**assistant("a"), "reasoning_content": long}, assistant(f"<think>{long}</think>a")):
        sizes(fit_context(), ([user("t"), thinking], 400), ([user("next")], 120))
    for usage in (None, {"prompt_tokens": 0}, {}):
        plugin = fit_context(1000)
        plugin["before_model"]([user("t")])
        plugin["after_model"]({"usage": usage})


def test_fit_context_compares_each_agent_with_itself():
    steps = [([user("t")], 900, "a"), ([assistant("x"), user("y")], 400, "b"), ([assistant("x"), user("y")], 950, "a")]
    for limit in (None, 8000):
        sizes(fit_context(limit), *steps)
        dropped = raises(RuntimeError, sizes, fit_context(limit), *steps, ([assistant("x"), user("y")], 390, "b"))
        assert "only about 400 tokens" in dropped, dropped


def test_fit_context_learns_a_usable_limit():
    plugin = fit_context(8000)
    dropped = raises(RuntimeError, sizes, plugin, ([user("t")], 3000), ([assistant("a"), user("thanks")], 101))
    assert "about 3000 tokens" in dropped, dropped
    assert plugin["before_model"]([user("a new question " * 100)])


def test_left_out_defaults_are_shown_and_count_for_the_risk():
    @danger(when=lambda args: args["amount"] > 1000)
    @safe
    def pay(to: str, amount: int = 5000, folder: str = Path("x")) -> str:
        return f"{amount} {type(folder).__name__}"

    shown = []
    for given in '{"to": "Lin"}', '{"to": "Lin", "amount": null}':
        run_freely(
            "t",
            script(calls(("pay", given)), END),
            [pay],
            [approve(pay, lambda name, args: shown.append(args) or True)],
        )
    assert shown == [{"to": "Lin", "amount": 5000, "folder": Path("x")}] * 2, shown
    assert describe("pay", shown[0]) == 'pay\n  to: Lin\n  amount: 5000\n  folder: "x"'
    assert describe("f", {"a": 1, "text": "x\ny"}).endswith("a: 1"), "a long argument must not hide the others"
