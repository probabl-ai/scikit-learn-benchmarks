"""Python source of values and calls, each on one line: ruff wraps them."""

import json


class Code(str):
    """Source code to insert as is, where a value would be written as a literal."""


def literal(value) -> str:
    if isinstance(value, Code):
        return value
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        items = (f"{literal(key)}: {literal(item)}" for key, item in value.items())
        return "{" + ", ".join(items) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(literal(item) for item in value) + "]"
    if isinstance(value, tuple) and len(value) > 1:
        return "(" + ", ".join(literal(item) for item in value) + ")"
    return repr(value)


def call(target: str, function: str, positional: list[str], keywords: dict) -> str:
    """`target = function(...)`, or the call alone without a target."""
    prefix = f"{target} = " if target else ""
    if all(key.isidentifier() for key in keywords):
        arguments = [*positional, *(f"{key}={literal(value)}" for key, value in keywords.items())]
    else:
        arguments = [*positional, f"**{literal(keywords)}"]
    return f"{prefix}{function}({', '.join(arguments)})"


def expr(function: str, positional: list[str] | None = None, keywords: dict | None = None) -> Code:
    return Code(call("", function, positional or [], keywords or {}))
