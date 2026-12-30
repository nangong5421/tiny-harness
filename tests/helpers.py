"""What several test files use: stub models, stub servers, and ways to run the tiny command."""

import http.server, json, os, select, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path

import tiny

# The tests start tiny in new processes. Do not depend on the current folder, a proxy, or the terminal's encoding.
os.chdir(Path(__file__).resolve().parent.parent)
os.environ.update(no_proxy="127.0.0.1", PYTHONIOENCODING="utf-8")
# The command saves chats there and prints the path. Tests count "ok" in what it prints, so the name must not contain it.
os.environ["XDG_STATE_HOME"] = STATE = next(path for path in iter(tempfile.mkdtemp, None) if "ok" not in path)

PING = "def ping() -> str:\n    return 'pong'\n"
END = {"role": "assistant", "content": "ok"}
ADD = ("add", '{"a":1,"b":2}')


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def calls(*pairs):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(pairs)
        ],
    }


def script(*replies):
    replies, seen = iter(replies), []

    def model(messages, tools):
        seen.append(messages)
        return next(replies)

    model.seen = seen
    return model


def run_freely(task, model, tools=(), plugins=(), **options):
    """tiny.run() for tests that are not about approval: it does not refuse any tool."""
    hook = lambda name, args: None
    hook.approves = [
        t.__name__ for t in [*tools, *(t for p in plugins if isinstance(p, dict) for t in p.get("tools", ()))]
    ]
    return tiny.run(task, model, tools, [*plugins, {"before_tool": hook}], **options)


def results(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def raises(kind, f, *args):
    try:
        f(*args)
    except kind as e:
        return str(e)
    raise AssertionError(f"did not raise {kind.__name__}")


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def tool(text):
    return {"role": "tool", "content": text}


def stream(message, finish="stop"):
    """The data lines for a reply, as Ollama and OpenAI stream it: a few characters at a time."""
    deltas = [{"role": "assistant", "content": ""}]
    for field in ("reasoning", "content"):
        text = message.get(field) or ""
        deltas += [{field: text[i : i + 3]} for i in range(0, len(text), 3)]
    for i, call in enumerate(message.get("tool_calls", [])):
        text = call["function"]["arguments"]
        deltas.append({"tool_calls": [{**call, "index": i, "function": {**call["function"], "arguments": ""}}]})
        deltas += [{"tool_calls": [{"index": i, "function": {"arguments": c}}]} for c in text]
    chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    chunks += [
        {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        {"choices": [], "usage": {"total_tokens": 7}},
    ]
    return [*(json.dumps(c).encode() for c in chunks), b"[DONE]"]


def serve(*replies, finish="stop"):
    """Start a stub server; return its URL and the list of requests it receives."""
    got, replies = [], iter(replies)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            got[-1]["key"] = self.headers["Authorization"]
            reply = next(replies)
            self.send_response(reply if isinstance(reply, int) else 200)
            self.end_headers()
            body = (
                reply
                if "error" in str(reply)
                else {"choices": [{"message": reply, "finish_reason": finish}], "usage": {"total_tokens": 7}}
            )
            if got[-1].get("stream") and "choices" in body and not isinstance(reply, int):
                return self.wfile.write(b"".join(b"data: %s\n\n" % d for d in stream(reply, finish)))
            self.wfile.write(b"no credits" if isinstance(reply, int) else json.dumps(body).encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1", got


def sse(*deltas, end=(b"[DONE]",)):
    chunks = [json.dumps({"choices": [{"delta": d, "finish_reason": None}]}).encode() for d in deltas]
    return b"".join(b"data: %s\n\n" % c for c in [*chunks, *end])


def roles(request):
    """The roles of the messages, without system messages that plugins in tools.py may add."""
    return [m["role"] for m in request["messages"] if m["role"] != "system"]


def in_terminal(command, lines):
    """Run a command in a terminal. Type one line at every prompt, then Ctrl+D. Return it like subprocess.run, all in stdout."""
    if os.name == "nt":
        raise unittest.SkipTest("it needs a Unix terminal")
    import pty, termios

    main, side = pty.openpty()
    settings = termios.tcgetattr(side)
    settings[3] &= ~termios.ECHO
    termios.tcsetattr(side, termios.TCSANOW, settings)
    p = subprocess.Popen(command, stdin=side, stdout=side, stderr=side, env={**os.environ, "NO_COLOR": "1"})
    os.close(side)
    seen, new, lines, end = b"", b"", iter(lines), time.monotonic() + 20
    try:
        while time.monotonic() < end:
            if not select.select([main], [], [], 0.05)[0]:
                if new.endswith((b"> ", b"do instead: ", b"start: ")):
                    seen, new = seen + new, b""
                    os.write(main, next(lines, "\x04").encode())
                elif p.poll() is not None:
                    break
                continue
            try:
                piece = os.read(main, 9999)
            except OSError:  # how Linux says that the command has ended
                piece = b""
            if not piece:
                break
            new += piece
        p.wait(5)
    finally:
        p.kill()
        os.close(main)
    return subprocess.CompletedProcess(command, p.returncode, (seen + new).decode().replace("\r\n", "\n"), "")


def chat(url, typed, *flags):
    return subprocess.run(
        [sys.executable, "-m", "tiny", "m", "--url", url, *flags],
        input=typed,
        capture_output=True,
        text=True,
        timeout=20,
    )


def chat_with_file(url, typed, source, *flags):
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "mine.py").write_text(source, encoding="utf-8")
        command = [sys.executable, "-m", "tiny", "m", "--tools", f"{folder}/mine.py", "--url", url, *flags]
        if typed and not {"the task", ""} & set(flags):  # a question is only asked in a terminal
            return in_terminal(command, typed.splitlines(keepends=True))
        return subprocess.run(command, input=typed, capture_output=True, text=True, timeout=20)


# Counts how often it is called: connecting can be slow, for example if it loads a model.
OWN_MODEL = """
made = []
def connect_model(name, url, key, **options):
    made.append(name)
    return lambda messages, tools: {"role": "assistant", "content": f"own {made}"}
"""
