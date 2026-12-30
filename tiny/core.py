"""The agent loop: call the model, run the tools it asks for, repeat."""

from __future__ import annotations

import copy, inspect, json, os, re, threading, traceback
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from .risk import describe_risk, risk
from .schema import Tool, convert_all, problem, schema

Message = dict[str, Any]  # one message in OpenAI chat format
Plugin = dict[str, Any]  # hook functions by name, and a list named tools
Model = Callable[[list[Message], list[dict[str, Any]]], Message]

PLUGIN_KEYS = {"before_model", "after_model", "before_tool", "after_tool", "before_finish", "tools"}


def collect(tools: Sequence[Tool], plugins: Sequence[Plugin]) -> dict[str, Tool]:
    """Return all tools by name, including those from plugins. Raise ValueError if a tool or plugin cannot be used."""
    for plugin in plugins:
        if not isinstance(plugin, dict) or set(plugin) - PLUGIN_KEYS:
            raise ValueError(f"a plugin must be a dict with any of {sorted(PLUGIN_KEYS)}, not {plugin!r}")
    table = {}
    for fn in [*tools, *(t for p in plugins for t in p.get("tools", ()))]:
        if fn.__name__ in table:
            raise ValueError(f"two tools are named {fn.__name__}")
        if inspect.iscoroutinefunction(fn):
            raise ValueError(f"{fn.__name__} is async, tools must be normal functions")
        table[fn.__name__] = fn
    return table


def run(
    task: str,
    model: Model,
    tools: Sequence[Tool] = (),
    plugins: Sequence[Plugin] = (),
    system: str = "",
    history: list[Message] | None = None,
    max_steps: int = 10,
    inbox: Callable[[], Iterable[Message]] | None = None,
) -> dict[str, Any]:
    """Run one task until the model answers without calling a tool.

    When a reply calls several tools, those marked @safe run at the same time, and the others one after another.

    Args:
        task: The user's message.
        model: Function that takes (messages, tools) and returns the assistant message.
        tools: Functions the model may call.
        plugins: Dicts with any of before_model, after_model, before_tool, after_tool, before_finish, and tools.
            Hooks cannot change history by accident: they get copies, and returning None changes nothing.
        system: System prompt. Ignored when history is not empty.
        history: Messages from an earlier run, to continue it. Not modified.
        max_steps: Maximum number of model calls.
        inbox: Called before each model call. Returns messages to add, such as what the user said meanwhile. Tool calls
            in them are run as if the model had made them. A generator continues after each message was handled.

    Raises:
        ValueError: The tools or plugins are not usable, or a tool that is not marked @safe only is not covered by
            approve. A before_tool hook of your own covers the names in its attribute approves.

    Returns:
        A dict with output (the answer, or None; for "max_steps", the last one that before_finish sent back),
        history (all messages, including this run), and state:
        "done", "cut_off" (the answer hit a length limit), "max_steps", "interrupted" (Ctrl+C), or "error"
        (the model or a plugin failed; the exception is in error). History keeps the finished steps.
    """
    hooks = lambda name: [p[name] for p in plugins if name in p]
    table = collect(tools, plugins)
    asked = {name for hook in hooks("before_tool") for name in getattr(hook, "approves", ())}
    levels = {name: describe_risk(fn) for name, fn in table.items() if name not in asked}
    if risky := {name: level for name, level in levels.items() if level != "safe"}:
        raise ValueError(
            f"these tools need approval: {', '.join(f'{name} ({level})' for name, level in risky.items())}. "
            f"Add the plugin approve([{', '.join(risky)}], ask), or mark harmless tools @safe"
        )
    specs = [schema(f) for f in table.values()]
    history = list(history or ([{"role": "system", "content": system}] if system else []))
    history.append({"role": "user", "content": task})

    answer = None  # the latest answer that before_finish sent back

    def add(message: Message, cut_off: bool = False) -> None:
        """Append a message, and run the tools it calls."""
        for i, call in enumerate(message.get("tool_calls") or []):
            call["id"] = call.get("id") or f"call_{len(history)}_{i}"
        # These describe the reply and are not part of the message, so do not send them back.
        history.append(copy.deepcopy({k: v for k, v in message.items() if k not in ("finish_reason", "usage")}))
        if message.get("tool_calls"):
            run_calls(message["tool_calls"], history, table, hooks("before_tool"), hooks("after_tool"), cut_off)

    try:
        for _ in range(max_steps):
            for message in inbox() if inbox else []:
                add(message)
            view = revise(copy.deepcopy(history), hooks("before_model"))
            reply = revise(copy.deepcopy(model(view, specs)), hooks("after_model"))
            cut_off = reply.get("finish_reason") == "length"
            add(reply, cut_off)
            if reply.get("tool_calls"):
                continue
            checks = [] if cut_off else hooks("before_finish")
            if feedback := next(filter(None, (check(copy.deepcopy(history)) for check in checks)), None):
                answer = reply.get("content") or ""
                history.append({"role": "user", "content": feedback})
                continue
            return {"output": reply.get("content") or "", "state": "cut_off" if cut_off else "done", "history": history}
        return {"output": answer, "state": "max_steps", "history": history}
    except (Exception, KeyboardInterrupt, SystemExit) as e:
        state = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
        return {"output": None, "state": state, "error": e, "history": history}


def revise(value: Any, hooks: list[Callable[[Any], Any]]) -> Any:
    """Pass a value through hooks. A hook that returns None leaves it as it is."""
    for hook in hooks:
        changed = hook(value)
        value = value if changed is None else changed
    return value


def run_calls(
    calls: list[dict[str, Any]],
    history: list[Message],
    table: dict[str, Tool],
    before: Sequence[Callable[..., Any]],
    after: Sequence[Callable[..., Any]],
    cut_off: bool = False,
) -> None:
    """Run the tool calls of one reply, and add their results to history in the order of the calls.

    Calls marked @safe start first, each in its own thread, so they do not wait for a question about another call.

    Args:
        calls: The calls, each with an id.
        history: Where to add the results. Every call gets one, because servers reject a history without it.
        table: Available tools by name.
        before: The before_tool hooks. They run in this thread, and cannot change the arguments.
        after: The after_tool hooks. They run in the thread of the tool, one at a time.
        cut_off: The reply hit a length limit, so do not run the tools.
    """
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": "Stopped. This tool was not run."} for call in calls
    ]
    history.extend(results)
    checked = [check(call["function"], table, cut_off) for call in calls]
    together = [len(calls) > 1 and not wrong and risk(table[name], args) == "safe" for name, args, wrong in checked]
    lock, stopped, errors, threads = threading.Lock(), threading.Event(), [], []

    def work(i: int) -> None:
        """Run one call, unless it was refused, and record the result."""
        name, args, text = checked[i]
        ok = not text
        if ok:
            text, ok = execute(table[name], args)
        with lock:
            if stopped.is_set():  # the user did not wait for it
                return
            result = results[i]
            result["content"] = text
            try:
                for hook in after:
                    changed = hook(name, args, result["content"], ok)
                    result["content"] = result["content"] if changed is None else str(changed)
            except (Exception, SystemExit) as e:
                errors.append(e)

    try:
        for i in sorted(range(len(calls)), key=lambda i: not together[i]):
            name, args, wrong = checked[i]
            if not wrong:
                try:
                    given = copy_json(args)
                    for hook in before:
                        hook(name, args)
                        # Undo changes, so that what was approved is what runs. Keep the dict: the full screen
                        # recognizes a call by it, and may be reading it now.
                        args.update(copy_json(given))
                        for key in args.keys() - given.keys():
                            del args[key]
                except PermissionError as e:  # a decision and not a failure, so do not show it as one
                    checked[i] = name, args, f"{name} was not run. {e}"
                except (Exception, SystemExit) as e:
                    checked[i] = name, args, failure(name, e, table[name].__module__)
                except KeyboardInterrupt as e:
                    results[i]["content"] = f"{name} was not run. {str(e) or 'The user stopped it.'}"
                    raise
            if not checked[i][2]:
                results[i]["content"] = "Stopped before a result was recorded. The tool may have run, so check first."
            if together[i]:
                threads.append(threading.Thread(target=work, args=[i], daemon=True))
                threads[-1].start()
            else:
                work(i)
            if errors:
                break
        for thread in threads:
            while thread.is_alive():
                thread.join(0.1)  # with a timeout, so that Ctrl+C works on Windows
    finally:
        with lock:
            stopped.set()
    if errors:
        raise errors[0]


def copy_json(value: Any) -> Any:
    """Copy dicts and lists. Other values stay the same, because a default can be something that has no copy."""
    if type(value) is dict:
        return {k: copy_json(v) for k, v in value.items()}
    return [copy_json(v) for v in value] if type(value) is list else value


def reason(name: str, result: str) -> str:
    """Shorten the result of a failed call to the reason, for a list that shows the name already."""
    name = re.escape(name)
    return re.sub(rf"^(Error in {name}: (\w+: (?=\S))?|{name} was not run\. )", "", result)


def failure(name: str, e: BaseException, module: str = "") -> str:
    return f"Error in {name}: {explain(e, module)}"


def explain(e: BaseException, module: str = "") -> str:
    """Describe an exception, and where in the module it came from: "KeyError: 'x' (ops.py, line 3)"."""
    text, where = ": ".join(filter(None, [type(e).__name__, str(e)])), ""
    if isinstance(e, SyntaxError) and e.lineno:  # says where it is
        return text
    for frame, line in traceback.walk_tb(e.__traceback__):
        path = frame.f_code.co_filename
        if frame.f_globals.get("__name__") == module and path != "<string>":  # that is eval, also of type hints
            where = f" ({os.path.basename(path)}, line {line})"
    return text + where


def check(call: dict[str, Any], table: dict[str, Tool], cut_off: bool = False) -> tuple[str, dict[str, Any], str]:
    """Check a tool call before it runs.

    Args:
        call: The call's name and arguments (a dict or a JSON string).
        table: Available tools by name.
        cut_off: The reply hit a length limit.

    Returns:
        The name, the arguments ({} if they cannot be read), and what is wrong ("" if nothing).
    """
    name, args = call["name"], {}
    try:
        if cut_off:  # some servers repair cut-off JSON, so the arguments can look complete
            raise ValueError("not run, the reply hit the length limit. Send the call again with shorter arguments")
        if name not in table:
            raise ValueError(f"unknown tool, available: {sorted(table)}")
        raw, spec = call["arguments"], schema(table[name])["function"].get("parameters")
        raw = json.loads(raw or "{}") if isinstance(raw, str) else raw
        if spec:  # without parameters, small models invent arguments and repeat them forever
            if not isinstance(raw, dict):
                raise TypeError("arguments must be an object")
            # Models write null for "not given". Leave it out where the schema does not allow it.
            args = {
                k: v
                for k, v in raw.items()
                if v is not None or k in spec.get("required", []) or not problem(v, spec.get("properties", {}).get(k))
            }
            if wrong := problem(args, spec):
                raise TypeError(wrong)
        parameters = inspect.signature(table[name])
        parameters.bind(**args)
        # Questions, risks and hooks must see the values that the tool will use, also the ones that were left out.
        args.update(
            {
                k: p.default
                for k, p in parameters.parameters.items()
                if k in (spec or {}).get("properties", {}) and k not in args and p.default is not p.empty
            }
        )
        convert_all(table[name], args)  # only to see if it fails. Everything before the tool sees plain JSON
    except Exception as e:
        return name, args, failure(name, e)
    return name, args, ""


def execute(tool: Tool, args: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool. Return the result as text, and whether it succeeded. The model can read a failure and retry."""
    try:
        return str(tool(**convert_all(tool, args))), True
    except (Exception, SystemExit) as e:
        return failure(tool.__name__, e, tool.__module__), False
