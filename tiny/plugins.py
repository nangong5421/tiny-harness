"""Optional plugins. A plugin is a dict with any of before_model, after_model, before_tool, after_tool,
before_finish, and tools."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

from .core import Message, Plugin, Tool
from .risk import LEVELS, risk

CLEARED = "[cleared]"
MODES = {"ask": ["safe"], "auto": ["safe", "warn"], "full-auto": LEVELS}  # what runs without asking


def approve(
    tools: Iterable[Tool | str] | Tool | str,
    ask: Callable[[str, dict[str, Any]], bool | str],
    mode: str = "ask",
    notify: Callable[[str, dict[str, Any]], object] | None = None,
) -> Plugin:
    """Ask before running the given tools, depending on how risky they are marked.

    Args:
        tools: Functions, or names. Tools given by name count as not marked. run() refuses
            other tools, unless they are marked @safe only.
        ask: Takes (name, args). Only True allows the call. Text declines it and tells the model why.
        mode: "ask" runs only safe calls without asking, "auto" also warn, and "full-auto" everything.
            Tools that are not marked count as danger.
        notify: Takes (name, args). Called before a call that runs without asking.
    """
    free = MODES[mode]
    tools = [tools] if isinstance(tools, str) or callable(tools) else tools
    table = {t if isinstance(t, str) else t.__name__: t for t in tools}

    def before_tool(name: str, args: dict[str, Any]) -> None:
        if name not in table:
            return
        if risk(table[name], args) in free:
            if notify:
                notify(name, args)
            return
        answer = ask(name, args)
        if answer is True:
            return
        if isinstance(answer, str) and answer:
            raise PermissionError(f"The user declined this call and replied: {answer}")
        raise PermissionError("The user declined this call. Ask what to do instead, and retry only if asked.")

    before_tool.approves = set(table)  # run() refuses other tools, unless they are marked @safe only
    return {"before_tool": before_tool}


def latest_reply(messages: list[Message]) -> int:
    """Return the position of the latest reply, or 0. The model has not seen anything after it."""
    return max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=0)


def clear_old(keep: int = 3) -> Plugin:
    """Hide old tool results from the model to save context. The history keeps them.

    Args:
        keep: Number of recent tool results to leave visible, at least. It can be almost twice as many, because
            clearing in batches lets the server reuse the start of the prompt. Results the model has not seen
            always stay.
    """

    def before_model(messages: list[Message]) -> list[Message]:
        results = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        hidden = max(0, len(results) - keep) // max(keep, 1) * max(keep, 1)
        latest = latest_reply(messages)
        old = {i for i in results[:hidden] if i < latest}
        return [{**m, "content": CLEARED} if i in old else m for i, m in enumerate(messages)]

    return {"before_model": before_model}


def estimate_tokens(messages: list[Message]) -> int:
    """Guess the size of messages: 1 token per 4 ASCII characters or 1 other character, and 1000 per image."""
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    images = [p for p in parts if p.get("type") != "text"]
    text = json.dumps(
        [
            [m.get("content") for m in messages if not isinstance(m.get("content"), list)],
            [p for p in parts if p.get("type") == "text"],
            [m["tool_calls"] for m in messages if m.get("tool_calls")],
        ],
        ensure_ascii=False,
    )
    ascii_count = len(text.encode("ascii", "ignore"))
    return ascii_count // 4 + len(text) - ascii_count + 1000 * len(images)


def fit_context(max_tokens: int | None = None) -> Plugin:
    """Keep the conversation within the context, and stop if the server silently drops messages.

    Above 75% of max_tokens, the oldest tool results are cleared until 50%, so that this happens rarely. If that is
    not enough, the oldest replies are cleared until 75%. System and user messages, and everything since the latest
    reply, always stay. Put this after plugins that change messages, and make a new one when the tools change.

    Args:
        max_tokens: Context size. None means unknown: clear nothing until the server drops messages.
    """
    limit = max_tokens
    view, last, used = [], [], 0  # messages being sent, messages sent before, and the tokens those took
    hidden = {}  # what was cleared, by position. It stays cleared, so the server can reuse the start of the prompt
    sent = {}  # the last two for each agent, because another system prompt or model needs other numbers of tokens

    def before_model(messages: list[Message]) -> list[Message]:
        nonlocal view
        if len(messages) < len(view):  # another chat
            hidden.clear()
        view = list(messages)
        if not limit:
            return view
        latest = latest_reply(view)
        for i, message in enumerate(view[:latest]):
            if i in hidden and message.get("content") == hidden[i]:
                view[i] = {**message, "content": CLEARED}
        size = used + estimate_tokens(view) - estimate_tokens(last)
        full = limit * 0.75
        for role, target in (("tool", limit * 0.5 if size > full else full), ("assistant", full)):
            for i, message in enumerate(view[:latest]):
                if size > target and message["role"] == role and message.get("content") not in (None, "", CLEARED):
                    hidden[i], view[i] = message["content"], {**message, "content": CLEARED}
                    size -= estimate_tokens([message]) - estimate_tokens([view[i]])
        if size > limit:
            raise RuntimeError(f"the conversation does not fit in {limit} tokens, start a new one or raise the context")
        return view

    def after_model(reply: Message) -> Message:
        nonlocal limit, last, used
        usage = reply.get("usage") or {}
        tokens = usage.get("prompt_tokens")
        if not tokens:
            return reply
        before, size = sent.get(usage.get("agent"), ([], 0))
        added = view[len(before) :]
        # Chat templates remove old reasoning when a new user message arrives, so the prompt can shrink then.
        reasoned = any(
            "reasoning" in m or "reasoning_content" in m or "</think>" in str(m.get("content")) for m in view
        )
        comparable = view[: len(before)] == before and not (reasoned and any(m["role"] == "user" for m in added))
        # Compare with the last size and not with an estimate: tables and rules need far fewer tokens than estimated.
        if comparable and added and tokens <= size:
            limit, last, used = min(limit or size, size), [], 0  # the server did accept that size
            sent.clear()
            raise RuntimeError(
                f"the server dropped older messages, its context is only about {limit} tokens. "
                "Raise it on the server, or continue within that size"
            )
        last, used = sent[usage.get("agent")] = view, tokens
        return reply

    return {"before_model": before_model, "after_model": after_model}


def limit_output(max_chars: int = 16000) -> Plugin:
    """Cut the middle out of long tool results, so one result cannot fill the context.

    Args:
        max_chars: Longest result to pass on unchanged.
    """

    def after_tool(name: str, args: dict[str, Any], result: str, ok: bool) -> str:
        if len(result) <= max_chars:
            return result
        half = max_chars // 2
        cut = len(result) - 2 * half
        return f"{result[:half]}\n[... {cut} characters cut ...]\n{result[half + cut :]}"

    return {"after_tool": after_tool}
