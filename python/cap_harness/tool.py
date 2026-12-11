# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Tool abstraction for ReAct and durable agent loops (shared by Site and Machine agents).

A ``Tool`` exposes one model-callable action with ``name``, ``description``, and
``input_schema`` (JSON Schema), invoked via ``execute(args, ctx)``. ``is_concurrency_safe``
controls parallel execution of read-only calls, and ``max_result_chars`` bounds the inline
result length returned to the model.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# Anthropic tools API name pattern. Dots are disallowed, so dotted skill identifiers
# (e.g. "construction.dump") must be normalized via sanitize_tool_name().
TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


def sanitize_tool_name(name: str) -> str:
    """Normalize a tool name to match the Anthropic tools API pattern (``^[a-zA-Z0-9_-]{1,128}$``)."""
    s = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:128]
    return s or "tool"


@dataclass
class ToolContext:
    """Shared execution context passed to ``Tool.execute``.

    Site and Machine runtimes populate only the references they use (unused fields
    remain ``None``). ``abort`` is a single cooperative cancellation channel shared
    across the agent loop, skills, and safety hooks.
    """

    hal: Any | None = None
    world: Any | None = None
    machine_id: str = ""
    abort: asyncio.Event | None = None
    scratch: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def aborted(self) -> bool:
        return self.abort is not None and self.abort.is_set()


@dataclass
class ToolResult:
    """Outcome of a tool invocation; ``content`` is the text returned to the model."""

    content: str
    is_error: bool = False
    is_final: bool = False  # Terminal action: when True, signals the outer loop to finish.
    payload: Any = None     # Structured caller-side data (not sent to the model).


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str
    input_schema: dict[str, Any]
    is_concurrency_safe: bool
    max_result_chars: int

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


@dataclass
class FunctionTool:
    """Adapter wrapping a synchronous or asynchronous callable as a ``Tool``."""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult] | ToolResult]
    is_concurrency_safe: bool = False
    max_result_chars: int = 8000
    # Optional dry-run refusal check: returns a refusal ToolResult without acting, or None when
    # the call is actionable so permission gates only prompt operators for calls that can run.
    precheck: Callable[[dict[str, Any]], Awaitable[ToolResult | None] | ToolResult | None] | None = None

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        res = self.fn(args, ctx)
        if inspect.isawaitable(res):
            res = await res
        return res


def to_tool_spec(tool: Tool) -> dict[str, Any]:
    """Convert a ``Tool`` into an Anthropic Messages API ``tools[]`` specification dict.

    Raises ``ValueError`` immediately if ``tool.name`` violates ``TOOL_NAME_RE`` so
    offline tests fail fast before hitting a live API endpoint.
    """
    if not TOOL_NAME_RE.match(tool.name):
        raise ValueError(
            f"tool name {tool.name!r} violates the Anthropic tools API pattern {TOOL_NAME_RE.pattern}; "
            f"use sanitize_tool_name()."
        )
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }
