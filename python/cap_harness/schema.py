# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""A tool's input checked against its JSON schema - the subset tool schemas use (object, required, properties of type
string / number / integer / boolean / array / object, enum, items, minimum / maximum, additionalProperties false).
What it does not know it lets through (the tool checks its own input as well)."""

from __future__ import annotations

from typing import Any

_TYPES = {"string": (str,), "number": (int, float), "integer": (int,), "boolean": (bool,), "array": (list,),
          "object": (dict,), "null": (type(None),)}


def problems(value: Any, schema: dict[str, Any], path: str = "input") -> list[str]:
    """What is wrong with value against schema ([] when nothing)."""
    out: list[str] = []
    t = schema.get("type")
    types = t if isinstance(t, list) else [t] if t else []
    if types:
        ok = False
        for name in types:
            py = _TYPES.get(name)
            if py is None:
                ok = True
                break
            if isinstance(value, py) and not (name in ("number", "integer") and isinstance(value, bool)):
                ok = True
                break
        if not ok:
            return [f"{path}: {type(value).__name__} where {'/'.join(types)} is wanted"]
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            out.append(f"{path}: {value} < {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            out.append(f"{path}: {value} > {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                out.append(f"{path}.{key}: required")
        for key, v in value.items():
            if key in props:
                out += problems(v, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                out.append(f"{path}.{key}: not a property of this tool")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(value):
            out += problems(v, schema["items"], f"{path}[{i}]")
    return out
