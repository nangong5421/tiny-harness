"""Requests, streaming, and errors of the server."""

import http.server, json, threading

from tiny import openai_compat

from .helpers import ADD, END, add, calls, raises, serve, sse, user
from .helpers import run_freely as run


def test_after_model_sees_usage_but_history_does_not():
    seen = []

    def after_model(reply):
        seen.append((reply["finish_reason"], reply["usage"]["total_tokens"]))
        return reply

    url, _ = serve(END, finish="length")
    r = run("t", openai_compat("m", url), plugins=[{"after_model": after_model}])
    assert seen == [("length", 7)] and r["state"] == "cut_off" and r["history"][-1] == END, r


def test_usage_says_which_agent_replied():
    def agent(model="m", system="s", tools=(add,), more=()):
        url, _ = servers[model]
        seen = []
        note = lambda reply: seen.append(reply["usage"]["agent"])
        run(
            "t",
            openai_compat(model, url),
            tools,
            [{"after_model": note}],
            history=[{"role": "system", "content": system}, *more],
        )
        return seen[0]

    servers = {name: serve(*[END] * 5) for name in ("m", "n")}
    first = agent()
    assert first.startswith("m-") and first == agent(more=[user("a"), END]), first
    assert len({first, agent(system="other"), agent(tools=()), agent(model="n")}) == 4


def serve_raw(body, status=200, **headers):
    """Start a server that always sends the same bytes; return its URL and the Authorization headers it receives."""
    keys = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.do_GET()

        def do_GET(self):
            keys.append(self.headers["Authorization"])
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}", keys


def test_openai_compat_raises_oserror_for_bad_replies():
    for body, headers in [
        (b"<html>login</html>", {}),
        (b"", {}),
        (b"\xff\xfe", {}),
        (b"{}", {}),
        (b"[]", {}),
        (b'{"choices": []}', {}),
        (b'{"choices": null}', {}),
        (b"{", {"Content_Length": "99"}),
    ]:
        raises(OSError, openai_compat("m", serve_raw(body, **headers)[0]), [], [])
    raises(OSError, openai_compat("m", serve_raw(b"x", 500, Content_Length="99")[0]), [], [])


def test_key_is_not_sent_to_another_server():
    good = json.dumps({"choices": [{"message": END}]}).encode()
    other, keys = serve_raw(good)
    url, first = serve_raw(b"", 302, Location=other)
    openai_compat("m", url, key="secret\n")([], [])
    assert first == ["Bearer secret"] and keys == [None], (first, keys)
    assert "secret" not in raises(OSError, openai_compat("m", url, key="secret\nx"), [], [])


def test_requests_say_who_sends_them():
    agents = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            agents.append(self.headers["User-Agent"])
            self.send_error(404)

        do_POST = do_GET

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    raises(OSError, openai_compat("m", f"http://127.0.0.1:{server.server_port}"), [user("hi")], [])
    assert agents == ["tiny-harness"] * 2, agents  # the message, and the list of models after the 404


def test_openai_compat_request():
    url, got = serve(END)
    reply = openai_compat("m", url, temperature=0.5)([], [])
    assert {k: got[0][k] for k in got[0] if k != "key"} == {"model": "m", "messages": [], "temperature": 0.5}, got
    assert reply["finish_reason"] == "stop" and reply["usage"], reply


def test_streaming_gives_the_same_reply():
    reply = {**calls(ADD, ("add", '{"a":3,"b":4}')), "content": "one 時間 two", "reasoning": "let me see"}
    text, thinking = [], []
    url, got = serve(reply, reply, reply)
    plain = openai_compat("m", url)([], [])
    streamed = openai_compat("m", url, on_text=text.append, on_thinking=thinking.append)([], [])
    assert streamed == plain and "".join(text) == reply["content"] and "".join(thinking) == "let me see", streamed
    assert text.index("") == len(text) - 1, text  # says once that the text is over and the calls start
    assert len(text) > 2 and "stream" not in got[0] and got[1]["stream_options"] == {"include_usage": True}, (text, got)
    text.clear()
    assert openai_compat("m", url, on_text=text.append, stream=False)([], []) == plain and text == ["one 時間 two"]
    assert "stream_options" not in got[2], got[2]


def test_streaming_reads_unusual_servers():
    part = lambda args, **more: {"tool_calls": [{"function": {"arguments": args, **more.pop("fn", {})}, **more}]}
    f, g = {"fn": {"name": "f"}}, {"fn": {"name": "g"}}
    # Every call has the same index, no call has one, and the pieces of two calls are mixed.
    for deltas in [
        [part("{}", id="1", index=0, **f), part("[", id="2", index=0, **g), part("]", index=0)],
        [part("{}", id="1", **f), part("[", id="2", **g), part("]", id="", type=None)],
        [
            part("", id="1", index=0, **f),
            part("[", id="2", index=1, **g),
            part("{}", index=0),
            part("]", id="2", index=1, fn={"name": None}),
        ],
    ]:
        reply = openai_compat("m", serve_raw(sse(*deltas))[0], on_text=print)([], [])
        assert [(c["id"], c["type"], c["function"]) for c in reply["tool_calls"]] == [
            ("1", "function", {"name": "f", "arguments": "{}"}),
            ("2", "function", {"name": "g", "arguments": "[]"}),
        ], reply
    odd = (
        b": wait\n\nevent: x\ndata:"
        + sse(
            {"content": "a", "reasoning_details": [1]}, {"content": None}, {"content": "b", "reasoning_details": [2]}
        )[5:]
    )
    reply = openai_compat("m", serve_raw(odd)[0], on_text=lambda text: None)([], [])
    assert reply["content"] == "ab" and reply["reasoning_details"] == [1, 2], reply


def test_streaming_accepts_missing_and_null_fields():
    lines = [
        {"choices": [{"delta": {"reasoning_content": "hm"}}], "usage": {"total_tokens": 3}},
        {"choices": [{"delta": {"content": "a"}, "finish_reason": "length"}], "usage": None},
        {"choices": [{"delta": None, "finish_reason": None}]},
        {"choices": None},
    ]
    body = b"".join(b"data:%s\n" % json.dumps(line).encode() for line in lines)  # and no [DONE]
    thinking = []
    reply = openai_compat("m", serve_raw(body)[0], on_thinking=thinking.append)([], [])
    assert reply == {
        "role": "assistant",
        "content": "a",
        "reasoning_content": "hm",
        "finish_reason": "length",
        "usage": {"total_tokens": 3, "agent": reply["usage"]["agent"]},
    }, reply
    assert thinking == ["hm"], thinking
    url, got = serve(END)
    openai_compat("m", url, on_thinking=thinking.append)([], [])
    assert got[0]["stream"] is True, got


def test_streaming_raises_oserror_for_bad_replies():
    half = {"tool_calls": [{"index": 0, "id": "1", "function": {"name": "add", "arguments": '{"a":1'}}]}
    for body, want in [
        (sse({"content": "x"}, half, end=()), "ended early"),
        (sse(half, end=(b"{",)), "cannot read"),
        (sse({"content": "x"}, end=(b'{"error": {"message": "overloaded"}}',)), "overloaded"),
        (b'{"error": "overloaded"}', "overloaded"),
        (b"", "cannot read"),
        (b"[]", "no message"),
    ]:
        assert want in raises(OSError, openai_compat("m", serve_raw(body)[0], on_text=lambda text: None), [], []), body


def test_openai_compat_round_trip():
    url, got = serve(calls(ADD), END)
    r = run("t", openai_compat("m", url), [add])
    assert r["output"] == "ok" and got[1]["messages"][-1]["content"] == "3"
