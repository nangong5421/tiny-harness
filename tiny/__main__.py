"""Chat with a model on an OpenAI-compatible server."""

from __future__ import annotations

import argparse, contextlib, importlib.util, inspect, json, os, re, sys, time, types, zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NoReturn

from .chats import CHATS, make_log, read_chat
from .core import Message, Model, Plugin, Tool, collect, explain, run
from .models import LOCAL, list_models, openai_compat
from .plugins import MODES, approve, fit_context, limit_output
from .risk import describe_risk, risk
from .schema import schema, untold
from .text import DECLINED, describe, short

LOADED = "<run_path>"  # the module name of the tools file

# Set by tiny itself, so they cannot be given as options.
FIXED = {"model", "messages", "tools", "url", "key", "on_text", "on_thinking"}


def load_file(path: str) -> tuple[list[Tool], list[Plugin], Callable[..., Model], str]:
    """Run a Python file and collect its tools and plugins, and how to connect the model.

    Args:
        path: File to run.

    Returns:
        The tools: functions defined in the file, except names starting with "_" and those used in plugins.
        The plugins: the list named plugins, if there is one.
        The function named connect_model, which takes what openai_compat takes, or openai_compat if there is none.
        The docstring of the file: notes for the model on using the tools together.
    """
    module = sys.modules[LOADED] = types.ModuleType(LOADED)
    module.__file__, names = path, vars(module)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))  # so it can import modules next to it
    exec(compile(__spec__.loader.get_data(path), path, "exec"), names)  # the loader also reads from a packed file
    sys.path.append(sys.path.pop(0))  # from now on last, so that a file such as json.py next to it does no harm
    plugins = names.get("plugins", [])
    collect([], plugins)  # check them before use
    connect_model = names.get("connect_model", openai_compat)
    used = [connect_model, *(f for p in plugins for f in [*p.values(), *p.get("tools", ())])]
    tools = [
        f
        for name, f in names.items()
        if isinstance(f, types.FunctionType) and f.__module__ == LOADED and name[0] != "_" and f not in used
    ]
    notes = inspect.cleandoc(names.get("__doc__") or "")
    return list(dict.fromkeys(tools)), plugins, connect_model, notes  # one function can have two names


def read_own(name: str) -> str:
    """Return the text of VERSION or LICENSE, or "" if only the tiny folder was copied into another project."""
    package = Path(__file__).parent
    read = lambda path: __spec__.loader.get_data(str(path)).decode()  # also reads from a packed file
    with contextlib.suppress(OSError):
        return read(package / name)  # where pack() puts it
    with contextlib.suppress(OSError, UnicodeDecodeError):
        if 'name = "tiny-agent-harness"' in read(package.parent / "pyproject.toml"):
            return read(package.parent / name)
    from importlib import metadata

    for installed in metadata.distributions(name="tiny-agent-harness", path=[str(package.parent)]):
        return installed.version if name == "VERSION" else installed.read_text(f"licenses/{name}") or ""
    return ""


def pack(target: str, tools: str, args: list[str]) -> None:
    """Write tiny, a tools file and the arguments to start with into one file for python3 to run."""
    start = (
        "import sys\nif sys.version_info < (3, 9):\n    sys.exit('This needs Python 3.9 or later.')\n"
        f"sys.argv[1:1] = {args!r} + ['--tools', sys.path[0] + '/tools.py']\n"
        "from tiny.__main__ import main\nmain()\n"
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("__main__.py", start)
        z.write(tools, "tools.py")
        for name in ("VERSION", "LICENSE"):
            if text := read_own(name):
                z.writestr(f"tiny/{name}", text)
        for source in Path(__file__).parent.glob("*.py"):
            if source.name not in ("ui.py", "view.py"):  # these need prompt_toolkit
                z.write(source, f"tiny/{source.name}")


def discard_typed() -> None:
    """Forget what was typed so far, so that it cannot answer a question the user has not seen."""
    try:
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except ImportError:  # Windows
        import msvcrt

        while msvcrt.kbhit():
            msvcrt.getwch()


def read_answer(question: str) -> str:
    """Ask the user something. Raise EOFError if the question is not on a screen, or if piped data would answer it."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise EOFError
    discard_typed()
    return input(question).strip()


def option(text: str) -> tuple[str, Any]:
    """Split NAME=VALUE. The value is read as JSON if possible, otherwise it is text."""
    name, equals, value = text.partition("=")
    if not name or not equals:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE")
    if name in ("n_ctx", "num_ctx"):
        raise argparse.ArgumentTypeError("the server sets the context size, tell tiny about it with --context")
    if name in FIXED:
        raise argparse.ArgumentTypeError(f"{name} is set by tiny")
    try:
        return name, json.loads(value)
    except ValueError:
        return name, value


def make_ask(tools: dict[str, Tool]) -> Callable[[str, dict[str, Any]], bool | str]:
    """Create the function that asks the user about a call. It remembers which tools they always allow.

    A plain no ends the turn. A no with a text goes to the model, which continues.
    """
    always = set()

    def ask(name: str, args: dict[str, Any]) -> bool | str:
        level = risk(tools[name], args)
        print(f"\n[{level}] {describe(name, args)}")
        if level == "warn" and name in always:
            return True
        choices = "[y] run  [a] always run in this chat  " if level == "warn" else "[y] run once  "
        try:
            answer = read_answer(f"{name}: {choices}[Enter] decline and stop, or type what to do instead: ")
        except EOFError:
            print()
            raise KeyboardInterrupt(f"Nobody was there to approve {name}.") from None
        if answer.lower() == "a" and level == "warn":
            always.add(name)
            return True
        if answer.lower() in ("y", "yes"):
            return True
        if answer.lower() in ("", "n", "no", "a"):
            raise KeyboardInterrupt(DECLINED)
        return answer

    return ask


def confirm_full_auto() -> bool:
    """Ask the user to confirm that every tool may run without asking. Only "yes" does."""
    print("\n--mode full-auto runs every tool without asking, also those marked danger, with all your permissions.")
    try:
        return read_answer("Type yes to start: ").lower() == "yes"
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def print_errors(name: str, args: dict[str, Any], result: str, ok: bool) -> None:
    """Print the result if it is an error, which otherwise only the model sees."""
    if not ok:
        print(f"\n[{result}]")


def print_vague(vague: list[str]) -> None:
    """Tell the author of the tools what the model does not know about them."""
    for text in vague:
        print(f"tiny: warning: {text}", file=sys.stderr)


def make_printer(verbose: bool) -> tuple[Callable[[str, str], None], Plugin]:
    """Print replies while they arrive.

    Args:
        verbose: Print every field with its name, not just the text.

    Returns:
        A function that prints a piece of text, given its field and the piece.
        A plugin that prints what was not streamed. Put it last, so that it sees what other plugins changed.
    """
    streamed = {}  # the text of the current reply, by field

    def show(field: str, piece: str) -> None:
        if not piece:  # a tool call starts
            return
        if verbose and field not in streamed:
            print(f"\n[{field}] ", end="")
        streamed[field] = streamed.get(field, "") + piece
        print(piece, end="", flush=True)

    def after_model(reply: Message) -> None:
        if streamed:
            print()
        last = ["content", "tool_calls", "finish_reason", "usage"]  # reasoning and anything else comes first
        for field in sorted(reply, key=lambda f: last.index(f) if f in last else -1):
            value = reply[field]
            if not value or field == "role" or value in streamed.values():
                continue
            if verbose:
                print(f"\n[{field}]", value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
            elif field == "content":
                print(value)

    return show, {"before_model": lambda messages: streamed.clear(), "after_model": after_model}


def take_turn(
    task: str,
    model: Model,
    plugins: list[Plugin],
    history: list[Message],
    tools: list[Tool],
    max_steps: int,
    inbox: Callable[[], Iterable[Message]] | None = None,
) -> tuple[list[Message], str]:
    """Run one task. Return the new history, and a note for the user if the turn did not end normally."""
    result = run(task, model, tools, plugins, history=history, max_steps=max_steps, inbox=inbox)
    if "error" in result and result["error"].args == (DECLINED,):
        return result["history"], "[stopped: you said no]"
    if "error" in result:
        e, kept = result["error"], len(result["history"]) > len(history) + 1
        reason = str(e) or "interrupted" if result["state"] == "interrupted" else explain(e, LOADED)
        note = f"[{'stopped, finished steps are kept' if kept else 'turn dropped'}] {reason}"
        return result["history"] if kept else history, note
    if result["state"] == "done" and not result["output"].strip():
        return result["history"], "[the model gave no answer]"
    notes = {"done": "", "max_steps": "[stopped: max_steps]", "cut_off": "[answer cut off: length limit]"}
    return result["history"], notes[result["state"]]


def show_end(history: list[Message]) -> None:
    """Print the last task of a chat and what the model said since."""
    start = max((i for i, m in enumerate(history) if m["role"] == "user"), default=0)
    for m in history[start:]:
        if m["role"] != "tool" and m.get("content"):
            print(f"\n{'> ' if m['role'] == 'user' else ''}{m['content']}")


def chat(
    turn: Callable[[str, list[Message]], tuple[list[Message], str]], prompt: str = "> ", history: Iterable[Message] = ()
) -> None:
    """Read tasks from the user and run them until end of input.

    Args:
        turn: Takes a task and the history, and returns what take_turn returns. A plugin or the model prints the answer.
        prompt: Shown where the user types a task.
        history: Messages of the chat to continue.
    """
    history = list(history)
    while True:
        try:
            task = input(f"\n{prompt}").strip()
        except EOFError:
            return print()
        except KeyboardInterrupt:
            print(f"\n[press {'Ctrl+Z and Enter' if sys.platform == 'win32' else 'Ctrl+D'} to leave]")
            continue
        if not task:
            continue
        history, note = turn(task, history)
        if note:
            print(f"\n{note}")


def has_screen(verbose: bool) -> bool:
    """Say whether to use the full-screen chat instead of plain text."""
    return (
        not verbose
        and sys.stdin.isatty()
        and sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") != "dumb"
        and "utf" in (sys.stdout.encoding or "").lower()
        and all(map(importlib.util.find_spec, ("prompt_toolkit", "tiny.ui")))
    )


def parse_args() -> argparse.Namespace:
    """Read the command line. Exit with a message if it is not usable."""
    parser = argparse.ArgumentParser("tiny", description=__doc__)
    parser.add_argument("model", nargs="?", help="name of the model on the server")
    parser.add_argument(
        "task", nargs="?", help="do this one task and print only the answer; piped text is added to it (default: chat)"
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("API_URL") or LOCAL,
        help=f"OpenAI-compatible server (default: $API_URL or {LOCAL}); $API_KEY is sent if set",
    )
    parser.add_argument(
        "--system",
        metavar="TEXT",
        help='system prompt: who the AI is and what rules it follows; from a file: "$(cat FILE)"',
    )
    parser.add_argument(
        "--tools",
        metavar="FILE",
        action="append",
        help="Python file with tools and plugins, which is run (default: no tools)",
    )
    parser.add_argument(
        "--mode",
        choices=list(MODES),
        default="ask",
        help="tools that run without asking: ask (default): only @safe, auto: also @warn, "
        "full-auto: every tool, must be confirmed at the start",
    )
    parser.add_argument("--context", type=int, metavar="TOKENS", help="context size of the server (default: unknown)")
    parser.add_argument(
        "--max-steps", type=int, default=10, metavar="N", help="model calls allowed per task (default: 10)"
    )
    parser.add_argument(
        "-o",
        "--option",
        type=option,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="setting for each reply, such as temperature=0.7 (repeatable; names are not checked)",
    )
    parser.add_argument(
        "--pack",
        metavar="FILE",
        help="write tiny, the tools and these options to one file for others to run (never $API_KEY)",
    )
    parser.add_argument(
        "--resume", metavar="FILE", help="continue a saved chat; last is the latest one that was started in this folder"
    )
    parser.add_argument(
        "--no-log", action="store_true", help=f"do not save the chat (default: save it in {short(CHATS)})"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print everything the model returns, as plain text"
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    args = parser.parse_intermixed_args()  # the task can come after the options
    if args.version:
        print(f"tiny {read_own('VERSION').strip() or 'unknown'}")
        sys.exit()
    args.url = args.url.rstrip("/")
    if len(list(filter(None, args.tools or []))) > 1:  # a packed file adds an empty one
        parser.error(
            "give --tools only once. To use several files, import their functions into one of them and add "
            "there: plugins = [{'tools': [function]}]"
        )
    args.tools = args.tools[-1] if args.tools else None
    if not args.model:
        parser.error(f"no model given\n{list_models(args.url, os.environ.get('API_KEY', ''))}")
    if args.task is not None and not args.task.strip():
        parser.error("the task is empty")
    if args.system is not None and not args.system.strip():
        parser.error("the system prompt is empty")
    if args.pack and (
        not args.tools or not args.pack.endswith(".pyz") or args.mode == "full-auto" or args.task or args.resume
    ):
        parser.error("--pack needs a name that ends in .pyz and a --tools file, and no task, --resume or full-auto")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    return args


def fail(what: str, e: BaseException) -> NoReturn:
    print(f"tiny: error: {what}: {explain(e, LOADED)}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    """Run the tiny command."""
    args = parse_args()
    # Text that cannot be shown or read must not end the chat.
    sys.stdin.reconfigure(errors="replace")
    sys.stdout.reconfigure(errors="backslashreplace")
    if args.task:  # only the answer goes to the standard output, also not what a command run by a tool prints
        stdout = open(os.dup(1), "w", encoding=sys.stdout.encoding, errors="backslashreplace")
        os.dup2(2, 1)
    try:
        tools, plugins, connect_model, notes = (
            load_file(args.tools) if args.tools is not None else ([], [], openai_compat, "")
        )
        # One message, because some models accept only one system message.
        system = "\n\n".join(filter(None, [args.system, notes and f"# Using the tools\n\n{notes}"]))
        if system:
            plugins = [{"before_model": lambda messages: [{"role": "system", "content": system}, *messages]}, *plugins]
        table = collect(tools, plugins)
        for tool in table.values():
            schema(tool)  # fails for unknown type hints
        # Whoever got a packed file, which adds an empty --pack, cannot change the tools.
        vague = [] if args.pack == "" else list(filter(None, map(untold, table.values())))
        if args.pack:
            given = sys.argv[1:]
            for path in (args.tools, args.pack):  # do not tell others your folders
                given = [re.sub(f"(^|=){re.escape(path)}$", r"\1", arg) for arg in given]
            print_vague(vague)
            pack(args.pack, args.tools, [*given, "--url", args.url, "--pack", ""])  # the last of an option counts
            return print(
                f"{args.pack}: {os.path.getsize(args.pack) / 1000:.0f} KB. Whoever has it can read "
                f"{args.tools} and these options. Other files and packages that the tools use are not in it."
            )
    except (Exception, SystemExit) as e:
        fail("cannot load or pack the tools", e)
    path, history = CHATS / f"{time.strftime('%Y-%m-%dT%H-%M-%S')}-{os.getpid()}.jsonl", []
    if args.resume is not None:
        try:
            path, history = read_chat(args.resume)
        except Exception as e:
            fail("cannot continue the chat", e)
    if args.mode == "full-auto" and not confirm_full_auto():
        sys.exit("not started")

    key = os.environ.get("API_KEY", "")

    def connect(**callbacks: Any) -> Model:
        try:
            model = connect_model(args.model, args.url, key, **callbacks, **dict(args.option))
            if not callable(model):
                raise TypeError("connect_model must return a function")
            return model
        except (Exception, SystemExit) as e:
            fail("cannot connect the model", e)

    about = {"model": args.model, "folder": os.getcwd(), "tools": list(table)}
    saver, end_turn = make_log(path, about, len(history))
    if args.no_log:
        saver, end_turn = {}, lambda history, note: note

    def turn(
        task: str,
        model: Model,
        plugins: list[Plugin],
        history: list[Message],
        inbox: Callable[[], Iterable[Message]] | None = None,
    ) -> tuple[list[Message], str]:
        history, note = take_turn(task, model, [saver, *plugins], history, tools, args.max_steps, inbox)
        return history, end_turn(history, note)

    # The user's hooks run first, so approval and limits apply to what they return.
    limits = [limit_output(args.context // 2) if args.context else limit_output(), fit_context(args.context)]
    notify = lambda name, args: print(f"\n[{risk(table[name], args)}, not asked] {describe(name, args)}")
    quiet = args.task and not args.verbose
    show, printer = make_printer(args.verbose)
    on_text = lambda piece: None if quiet else show("content", piece)
    on_thinking = (lambda piece: show("reasoning", piece)) if args.verbose else None
    full_screen = not args.task and has_screen(args.verbose)  # connects the model itself, with its own callbacks
    if not full_screen:
        print_vague(vague)
    model = None if full_screen else connect(on_text=on_text, on_thinking=on_thinking)
    in_text = [
        *plugins,
        approve(table.values(), make_ask(table), args.mode, notify),
        *limits,
        {"after_tool": print_errors},
        {} if quiet else printer,
    ]
    if args.task:
        task = args.task if sys.stdin.isatty() else f"{args.task}\n\n{sys.stdin.read()}".strip()
        history, note = turn(task, model, in_text, history)
        print(note)
        if history and history[-1]["role"] == "assistant" and history[-1].get("content"):
            print(history[-1]["content"], file=stdout, flush=True)
        sys.exit(1 if note else 0)
    if full_screen:
        from . import ui

        ui.chat(connect, args.model, table, plugins, limits, turn, args.mode, args.context, history, vague)
    else:
        shown = [f"{name} ({describe_risk(tool)})" for name, tool in table.items()]
        print("tools:", ", ".join(shown) or "none (add them with --tools FILE)")
        show_end(history)
        chat(
            lambda task, history: turn(task, model, in_text, history),
            "> " if args.mode == "ask" else f"{args.mode}> ",
            history,
        )
    if path.exists() and not args.no_log:
        print(f"Chat saved in {short(path)}\nContinue it with --resume FILE")


if __name__ == "__main__":
    main()
