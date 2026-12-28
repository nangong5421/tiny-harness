"""A model is any function (messages, tools) -> message, in OpenAI chat format.

The message may also carry finish_reason and usage. Plugins see them in after_model.
"""

from __future__ import annotations

import contextlib, http.client, json, urllib.error, urllib.request, zlib
from collections.abc import Callable, Iterable
from typing import Any

from .core import Message, Model

LOCAL = "http://127.0.0.1:11434/v1"  # Ollama
AGENT = {"User-Agent": "tiny-harness"}  # some services, such as Groq and opencode, block the default of Python


def merge(old: dict[str, Any], new: dict[str, Any]) -> None:
    """Add a piece of a streamed message to what came before. Text and lists grow, other values are replaced."""
    for key, value in new.items():
        before = old.get(key)
        if isinstance(value, dict) and isinstance(before, dict):
            merge(before, value)
        elif key not in ("role", "id", "type", "name") and type(value) is type(before) and type(value) in (str, list):
            old[key] = before + value
        elif value is not None and value != "" or key not in old:
            old[key] = value


def read_reply(
    lines: Iterable[bytes], on_text: Callable[[str], object] | None, on_thinking: Callable[[str], object] | None
) -> dict[str, Any]:
    """Read a reply that may be streamed, and return it as if it was not.

    Args:
        lines: The body. Servers that do not stream send one JSON object instead of "data:" lines.
        on_text: Called with each piece of the answer, and with "" when the first tool call starts.
        on_thinking: Called with each piece of the reasoning.
    """
    message, calls, current, other = {"role": "assistant", "content": ""}, [], {}, b""
    finish = usage = None
    streamed = done = False

    def show(piece: Message) -> None:
        for callback, text in (
            (on_thinking, piece.get("reasoning") or piece.get("reasoning_content")),
            (on_text, piece.get("content")),
        ):
            if callback and text and isinstance(text, str):
                callback(text)

    for line in lines:
        if not line.startswith(b"data:"):
            other += line
            continue
        streamed, data = True, line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            return {"error": chunk["error"]}
        usage = chunk.get("usage") or usage
        for choice in (chunk.get("choices") or [])[:1]:
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            parts = delta.pop("tool_calls", None) or []
            if parts and not calls and on_text:
                on_text("")
            for part in parts:
                # Some servers give every call the same index, or none. Then only a new id starts a new call.
                index = part.pop("index", None)
                call = current.get(index)
                if call is None or part.get("id") and call.get("id") and part["id"] != call["id"]:
                    call = current[index] = {"type": "function", "function": {"arguments": ""}}
                    calls.append(call)
                merge(call, part)
            merge(message, delta)
            show(delta)
    if not streamed:
        reply = json.loads(other)
        with contextlib.suppress(KeyError, IndexError, TypeError, AttributeError):  # the caller reports these
            show(reply["choices"][0]["message"])
        return reply
    if not done and not finish:  # never run half a tool call
        raise OSError("the server's reply ended early")
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


def openai_compat(
    model: str,
    url: str = LOCAL,
    key: str = "",
    timeout: float = 300,
    on_text: Callable[[str], object] | None = None,
    on_thinking: Callable[[str], object] | None = None,
    **options: Any,
) -> Model:
    """Call any server that speaks /chat/completions.

    Args:
        model: Model name on the server.
        url: Base URL, without a trailing slash.
        key: API key, sent as a Bearer token.
        timeout: Seconds to wait for the server. When streaming, for each piece.
        on_text: Called with each piece of the answer as it arrives, and with "" when the first tool call starts.
        on_thinking: Called with each piece of the reasoning, if the server sends it separately.
        **options: Extra request fields, such as temperature. stream=False turns streaming off.

    Returns:
        A model to pass to run(). It raises OSError when the server fails or cannot be reached.
    """

    def call(messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        stream = {"stream": True, "stream_options": {"include_usage": True}} if on_text or on_thinking else {}
        body = {"model": model, "messages": messages, **stream, **options}
        if not body.get("stream"):
            body.pop("stream_options", None)
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **AGENT}
        )
        # Unredirected: if the server redirects, the key must not go to the other server.
        req.add_unredirected_header("Authorization", f"Bearer {key.strip()}")
        try:
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    reply = read_reply(r, on_text, on_thinking)
            except urllib.error.HTTPError as e:
                hint = f"\n{list_models(url, key)}" if e.code == 404 else ""
                raise OSError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}{hint}") from None
            except urllib.error.URLError as e:
                raise OSError(f"cannot reach {url}, is the server running? {e.reason}") from None
        except (http.client.HTTPException, ValueError) as e:  # do not show e, it can contain the key
            raise OSError(f"cannot read the server's reply ({type(e).__name__})") from None
        try:
            choice = reply["choices"][0]
            usage = reply.get("usage")
            if isinstance(usage, dict):  # say who used the tokens: a model with its system prompt and tools
                who = json.dumps([url, model, [m for m in messages if m["role"] == "system"], tools]).encode()
                usage = {**usage, "agent": f"{model}-{zlib.crc32(who):08x}"}
            return {**choice["message"], "finish_reason": choice.get("finish_reason"), "usage": usage}
        except (KeyError, IndexError, TypeError):  # some servers report errors with HTTP 200
            raise OSError(f"no message in reply: {json.dumps(reply, ensure_ascii=False)[:500]}") from None

    return call


def list_models(url: str, key: str = "") -> str:
    """Tell the user in one line which models a server has."""
    try:
        req = urllib.request.Request(f"{url}/models", headers=AGENT)
        req.add_unredirected_header("Authorization", f"Bearer {key.strip()}")
        with urllib.request.urlopen(req, timeout=5) as r:
            return f"Models on {url}: {', '.join(m['id'] for m in (json.load(r)['data'] or [])[:20]) or 'none'}"
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as e:  # do not show e, see above
        return f"No list of models from {url} ({type(e).__name__})"
