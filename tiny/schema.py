"""Describe a Python function to the model, and check and convert the arguments that come back."""

from __future__ import annotations

import inspect, re, types
from collections.abc import Callable
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

Tool = Callable[..., Any]

JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
    type(None): "null",
}
UNIONS = (Union, getattr(types, "UnionType", Union))
# Types that a tool gets, but that are text in JSON: how to read them, and their format in JSON Schema.
TEXT = {
    date: (date.fromisoformat, {"format": "date"}),
    Path: (Path, {}),
    datetime: (lambda text: datetime.fromisoformat(re.sub("[zZ]$", "+00:00", text)), {"format": "date-time"}),
}


def json_type(hint: Any, null: bool = False) -> dict[str, Any]:
    """Translate a type hint to JSON Schema. Unknown types become strings. None is left out unless null is True."""
    kind, args = get_origin(hint) or hint, get_args(hint)
    if kind in UNIONS:
        options = [json_type(a) for a in args if null or a is not type(None)]
        return options[0] if len(options) == 1 else {"anyOf": options}
    if is_enum(kind):
        args = [member.value for member in kind]
        if not {type(a) for a in args} <= set(JSON):
            raise ValueError(f"the values of {kind.__name__} must be text or numbers")
    if kind is Literal or is_enum(kind):
        kinds = list(dict.fromkeys(JSON.get(type(a), "string") for a in args))
        return {"type": kinds if len(kinds) > 1 else kinds[0], "enum": list(args)}
    if is_typed_dict(kind):
        hints = get_type_hints(kind)
        return {
            "type": "object",
            "properties": {k: json_type(h, null=True) for k, h in hints.items()},
            "required": [k for k in hints if k in kind.__required_keys__],
        }
    if kind is list and args:
        return {"type": "array", "items": json_type(args[0], null=True)}
    return {"type": JSON.get(kind, "string"), **(TEXT[kind][1] if kind in TEXT else {})}


def is_enum(kind: Any) -> bool:
    return isinstance(kind, type) and issubclass(kind, Enum)


def is_typed_dict(kind: Any) -> bool:
    return hasattr(kind, "__required_keys__")  # typing.is_typeddict needs Python 3.10


def convert(value: Any, hint: Any) -> Any:
    """Turn a value that fits json_type(hint) into the type of the hint. Raise ValueError if there is no such value."""
    kind, args = get_origin(hint) or hint, get_args(hint)
    if kind in UNIONS:
        error = None
        for option in args:
            if not problem(value, json_type(option, null=True)):
                try:
                    return convert(value, option)
                except ValueError as e:
                    error = e
        if error:
            raise error
    elif is_enum(kind):
        return kind(value)
    elif is_typed_dict(kind):
        hints = get_type_hints(kind)
        return {k: convert(v, hints.get(k)) for k, v in value.items()}
    elif kind is list and args:
        return [convert(v, args[0]) for v in value]
    elif kind in TEXT and isinstance(value, str):  # a default can be a date already
        return TEXT[kind][0](value)
    return value


def convert_all(tool: Tool, args: dict[str, Any]) -> dict[str, Any]:
    """Convert the arguments of a call. Defaults do not change, and a tool with its own parameters gets plain JSON."""
    if getattr(tool, "parameters", None) is not None:
        return args
    hints, params = get_type_hints(tool), inspect.signature(tool).parameters
    return {k: convert(v, hints.get(k)) if k in params and v is not params[k].default else v for k, v in args.items()}


def schema(fn: Tool) -> dict[str, Any]:
    """Describe a function as an OpenAI tool.

    Args:
        fn: Function to describe. Its whole docstring is sent to the model. If it has an attribute named
            parameters, a JSON Schema, that is used instead of the type hints.

    Returns:
        The tool definition. Parameters without a known type hint become strings. *args and **kwargs are left out.
    """
    parameters = getattr(fn, "parameters", None)
    if parameters is None:
        hints = get_type_hints(fn)
        params = {
            n: p for n, p in inspect.signature(fn).parameters.items() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        }
        parameters = {
            "type": "object",
            "properties": {n: json_type(hints.get(n), null=p.default is p.empty) for n, p in params.items()},
            "required": [n for n, p in params.items() if p.default is p.empty],
        }
    spec = {"name": fn.__name__, "description": inspect.getdoc(fn) or ""}
    # If the schema allows no arguments, small Qwen models write broken calls and Ollama returns HTTP 500.
    if any(value for key, value in parameters.items() if key not in ("type", "title", "description", "$schema")):
        spec["parameters"] = parameters
    return {"type": "function", "function": spec}


def untold(fn: Tool) -> str:
    """Say in one line what a function does not tell the model about itself, or "" if nothing is missing."""
    missing = [] if inspect.getdoc(fn) else ["no docstring"]
    if getattr(fn, "parameters", None) is None:
        names = schema(fn)["function"].get("parameters", {}).get("properties", {})
        if plain := [name for name in names if name not in get_type_hints(fn)]:
            missing.append(f"no type hint for {', '.join(plain)}")
    return f"{fn.__name__} has {' and '.join(missing)}, so the model may call it wrong" if missing else ""


def problem(value: Any, spec: Any, name: str = "arguments") -> str:
    """Check a value against a JSON Schema: type, enum, anyOf, required, properties, additionalProperties, items.

    1.0 is not accepted as an integer, because a tool with an int parameter would receive a float.

    Args:
        value: Parsed JSON.
        spec: The schema. Other keywords are ignored.
        name: What to call the value in the message.

    Returns:
        The first problem found, or "" if there is none.
    """
    if spec is False:
        return f"{name} is not allowed"
    if not isinstance(spec, dict):
        return ""
    if "anyOf" in spec:
        problems = [problem(value, option, name) for option in spec["anyOf"]]
        if all(problems):
            return " or ".join(problems)
    kinds, actual = spec.get("type", []), JSON.get(type(value), type(value).__name__)
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and actual not in kinds and not (actual == "integer" and "number" in kinds):
        return f"{name} must be {' or '.join(kinds)}, not {actual}"
    same = lambda option: option == value and isinstance(option, bool) == isinstance(value, bool)  # True == 1
    if "enum" in spec and not any(map(same, spec["enum"])):
        return f"{name} must be one of {spec['enum']}"
    parts = []
    if actual == "object":
        known = spec.get("properties", {})
        others = None if "patternProperties" in spec else spec.get("additionalProperties")
        for key in spec.get("required", []):
            if key not in value:
                return f"{name} is missing {key}"
        prefix = "" if name == "arguments" else f"{name}."
        parts = [problem(v, known.get(k, others), prefix + k) for k, v in value.items()]
    elif actual == "array":
        parts = [problem(v, spec.get("items"), f"{name}[{i}]") for i, v in enumerate(value)]
    return next(filter(None, parts), "")
