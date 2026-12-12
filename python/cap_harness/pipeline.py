# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""One turn of the harness: the request from the record, the model's reply checked before anything runs, its tools
run, everything recorded.

    plugins' before_request (in order; each may add to the record - events, notes - never rewrite it)
    -> the request: assemble.py from the record alone -> the model (llm.py), the API's transient failures waited out
    -> the reply's stop_reason, before anything is run:
         tool_use              recorded (on the disk first), its tools run, their results recorded   -> "tools"
         end_turn / stop_seq   recorded                                                              -> "end"
         max_tokens            a cut tool call is never run: the reply discarded (recorded as such) and asked again
                               (cut_retries), then a note to the model to reply shorter; cut text only: recorded
         refusal               discarded, the round stops for the operator                           -> "refused"
         context window        discarded, compacted by the caller, asked again                       -> "context"
         anything else         recorded, as an end (and a warning)
    -> each tool call: its input checked against its schema (an INVALID_INPUT result otherwise), the plugins'
       before_tool (a guard, an approval: a result of theirs and the tool does not run), a tool that acts on the
       world recorded as started (on the disk) before it runs, run under its timeout (concurrency-safe ones together),
       the plugins' after_tool, a long result cut to its head and tail with the whole kept for read_spill.
The operator's interrupt cancels the request in flight (not recorded: it never happened) -> "interrupted".
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cap_harness.assemble import Fixed, assemble
from cap_harness.entries import EntryType
from cap_harness.llm import ApiError, MessagesClient, Reply
from cap_harness.log import SessionLog
from cap_harness.schema import problems
from cap_harness.tool import Tool, ToolContext, ToolResult

logger = logging.getLogger(__name__)

SPILL_CHARS = 6000          # a tool result longer than this is cut to its head and tail for the model
SPILL_PART = SPILL_CHARS - 100   # read_spill's part at most: with its head line it is never cut again
SPILL_WRITE_WAIT_S = 3.0    # read_spill waits this long for a result's file the writer has not written yet
API_WAITS_S = (5.0, 15.0, 30.0, 60.0, 120.0, 300.0)   # the API's transient failures waited out, then the round stops
TOOL_TIMEOUT_S = 900.0
DURABLE_WAIT_S = 30.0       # an acting tool waits this long for its tool_call_started on the disk, then is not run


@dataclass
class TurnResult:
    kind: str                   # tools | end | discarded | refused | context | error | interrupted
    reply: Reply | None = None
    detail: str = ""


class Plugin:
    """A turn's hooks (all optional). They add to the record through turns.record; they never rewrite it."""

    async def before_request(self, turns: Turns) -> None:  # noqa: B027 - an optional hook
        pass

    async def after_reply(self, turns: Turns, reply: Reply) -> None:  # noqa: B027 - an optional hook
        pass

    async def before_tool(self, turns: Turns, call: dict[str, Any], tool: Tool | None) -> ToolResult | None:
        return None

    async def after_tool(self, turns: Turns, call: dict[str, Any], result: ToolResult) -> ToolResult:
        return result


class Turns:
    def __init__(self, *, log: SessionLog, entries: list[dict[str, Any]], fixed: Fixed, tools: Sequence[Tool],
                 client: MessagesClient, ctx: ToolContext | None = None, plugins: Iterable[Plugin] = (),
                 spill_dir: Path | None = None, cut_retries: int = 2, api_waits_s: Sequence[float] = API_WAITS_S,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.log = log
        self.entries = entries                      # the record as read and appended (what assemble reads)
        self.fixed = fixed
        self.tools = {t.name: t for t in tools}
        self.client = client
        self.ctx = ctx or ToolContext()
        self.plugins = list(plugins)
        self.spill_dir = spill_dir
        self.cut_retries = cut_retries
        self.api_waits = tuple(api_waits_s)
        self._sleep = sleep
        self.interrupt = asyncio.Event()
        self.in_flight = False                     # a request to the model is out, or waits to be asked again
        self.closed: str | None = None             # the goal ended under it (an abandon): no tool that acts runs
        self.long_wait = False                     # the next request's last breakpoint for 1 h (a long wait follows)
        self._cuts = 0

    # ---- the record

    def record(self, type_: str, body: dict[str, Any] | None = None, *, durable: bool | None = None) -> dict:
        entry = self.log.append(type_, body, durable=durable)
        self.entries.append(entry)
        return entry

    def say(self, text: str) -> dict:
        """A user-side text block in the record (a harness note, an operator's message, a block of events)."""
        return self.record(EntryType.USER_MESSAGE, {"content": [{"type": "text", "text": text}]})

    # ---- one turn

    async def turn(self) -> TurnResult:
        for p in self.plugins:
            await p.before_request(self)
        request = assemble(self.entries, self.fixed, long_wait=self.long_wait)
        reply = await self._ask(request)
        if isinstance(reply, TurnResult):
            return reply
        for p in self.plugins:
            await p.after_reply(self, reply)
        stop = reply.stop_reason or "end_turn"
        meta = {"stop_reason": stop, "usage": reply.usage, "request_id": reply.request_id,
                "latency_s": round(reply.latency_s, 3), "model": reply.model}
        if stop == "max_tokens" and reply.tool_uses:
            self._cuts += 1
            self.record(EntryType.TURN_DISCARDED, {"reason": "max_tokens", "content": reply.content, **meta})
            if self._cuts > self.cut_retries:
                self._cuts = 0
                self.say("<harness_note>Your last replies were cut off at the output limit before their tool calls "
                         "were complete, so nothing was run. Reply shorter: fewer or smaller tool calls.</harness_note>")
            return TurnResult("discarded", reply, "cut at max_tokens with a tool call: not run")
        self._cuts = 0
        if stop == "refusal":
            self.record(EntryType.TURN_DISCARDED, {"reason": "refusal", "stop_details": reply.stop_details,
                                                   "content": reply.content, **meta})
            return TurnResult("refused", reply, json.dumps(reply.stop_details or {}))
        if stop == "model_context_window_exceeded":
            self.record(EntryType.TURN_DISCARDED, {"reason": "context_window", "content": reply.content, **meta})
            return TurnResult("context", reply)
        self.record(EntryType.ASSISTANT, {"content": reply.content, **meta})
        if reply.tool_uses:                         # whatever the stop said: a recorded call is always answered
            if stop != "tool_use":
                logger.warning("[harness] tool calls with stop_reason %r: run as calls", stop)
            results = await self._run_tools(reply.tool_uses)
            self.record(EntryType.TOOL_RESULTS, {"results": results})
            return TurnResult("tools", reply)
        if stop not in ("end_turn", "stop_sequence", "max_tokens", "tool_use"):
            logger.warning("[harness] stop_reason %r taken as the turn's end", stop)
        return TurnResult("end", reply)

    async def _ask(self, request: dict[str, Any]) -> Reply | TurnResult:
        self.in_flight = True
        try:
            return await self._ask_until(request)
        finally:
            self.in_flight = False
            # an interrupt that came with the reply (both in one step of the loop) is spent on this request: it does
            # not cancel the next one
            self.interrupt.clear()

    async def _interrupted(self, waits: set[asyncio.Future]) -> bool:
        """Wait for the first of waits or the operator's interrupt: True when the interrupt came first."""
        stop = asyncio.ensure_future(self.interrupt.wait())
        try:
            done, _ = await asyncio.wait({*waits, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not stop.done():
                stop.cancel()
        return stop in done and not any(w in done for w in waits)

    async def _ask_until(self, request: dict[str, Any]) -> Reply | TurnResult:
        for attempt in range(len(self.api_waits) + 1):
            call = asyncio.ensure_future(self.client.create(request))
            if await self._interrupted({call}):
                call.cancel()
                return TurnResult("interrupted", None, "the operator's interrupt: the request cancelled")
            try:
                return call.result()
            except ApiError as exc:
                self.record(EntryType.REQUEST_FAILED, {"kind": exc.kind, "status": exc.status, "error": str(exc)[:2000],
                                                       "attempt": attempt, "request_id": exc.request_id})
                if exc.kind == "context_window":
                    return TurnResult("context", None, str(exc))
                if not exc.retryable or attempt >= len(self.api_waits):
                    return TurnResult("error", None, str(exc))
                wait = max(self.api_waits[attempt], exc.retry_after_s or 0.0)
                logger.warning("[harness] the API failed (%s), asked again in %.0f s", exc.kind, wait)
                pause = asyncio.ensure_future(self._sleep(wait))
                if await self._interrupted({pause}):            # the operator's interrupt reaches the wait too
                    pause.cancel()
                    return TurnResult("interrupted", None, "the operator's interrupt: the request not asked again")
        return TurnResult("error", None, "the API kept failing")

    # ---- tools

    async def _run_tools(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        safe = [c for c in calls if getattr(self.tools.get(c["name"]), "is_concurrency_safe", False)]
        for c, block in zip(safe, await asyncio.gather(*(self._run_one(c) for c in safe)), strict=True):
            out[c["id"]] = block
        for c in calls:
            if c["id"] not in out:
                out[c["id"]] = await self._run_one(c)
        return [out[c["id"]] for c in calls]          # in the order the model asked

    async def _run_one(self, call: dict[str, Any]) -> dict[str, Any]:
        tool = self.tools.get(call["name"])
        t0 = time.monotonic()
        result: ToolResult | None = None
        for p in self.plugins:
            result = await p.before_tool(self, call, tool)
            if result is not None:
                break
        if result is None:
            if tool is None:
                result = ToolResult(f"UNKNOWN_TOOL: no tool named {call['name']!r}", is_error=True)
            else:
                bad = problems(call.get("input", {}), tool.input_schema)
                if bad:
                    result = ToolResult("INVALID_INPUT: " + "; ".join(bad[:8]), is_error=True)
        if result is None and getattr(tool, "acts", False) and self.closed is not None:
            result = ToolResult(f"NOT_RUN: {call['name']} was not run - {self.closed}", is_error=True)
        if result is None and getattr(tool, "acts", False):
            # the call on the disk (written and fsynced) before it acts: after a crash the record says it may have
            # acted, and nothing on the record is run again
            self.record(EntryType.TOOL_CALL_STARTED, {"tool_use_id": call["id"], "name": call["name"],
                                                      "input": call.get("input", {})}, durable=True)
            if not await asyncio.to_thread(self.log.flush, DURABLE_WAIT_S):
                logger.error("[harness] %s not run: its record is not on the disk after %.0f s (%s)", call["name"],
                             DURABLE_WAIT_S, getattr(self.log, "error", None) or "the writer is behind")
                result = ToolResult(f"NOT_RUN: {call['name']} was not run - the harness could not put the call on its "
                                    f"record within {DURABLE_WAIT_S:.0f} s (the disk?); nothing acted. Tell the "
                                    "operator; do not try it again until the record is written", is_error=True)
        if result is None and tool is not None:
            try:
                result = await asyncio.wait_for(tool.execute(dict(call.get("input", {})), self.ctx),
                                                timeout=float(getattr(tool, "timeout_s", TOOL_TIMEOUT_S)))
            except asyncio.TimeoutError:
                result = ToolResult(f"TIMEOUT: {call['name']} took longer than its limit", is_error=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a tool's failure is the model's to read, not the harness's end
                logger.exception("[harness] tool %s failed", call["name"])
                result = ToolResult(f"TOOL_ERROR: {type(exc).__name__}: {exc}", is_error=True)
        elif result is None:
            result = ToolResult(f"UNKNOWN_TOOL: no tool named {call['name']!r}", is_error=True)
        for p in self.plugins:
            result = await p.after_tool(self, call, result)
        text = result.content if isinstance(result.content, str) else json.dumps(result.content, default=str)
        limit = int(getattr(tool, "max_result_chars", SPILL_CHARS) or SPILL_CHARS)
        shown = self._spill(text, min(limit, SPILL_CHARS), call)
        block = {"type": "tool_result", "tool_use_id": call["id"], "content": shown}
        if result.is_error:
            block["is_error"] = True
        logger.debug("[harness] %s in %.2f s", call["name"], time.monotonic() - t0)
        return block

    def _spill(self, text: str, limit: int, call: dict[str, Any]) -> str:
        if len(text) <= limit:
            return text
        ref = f"sp-{uuid.uuid4().hex[:12]}"
        if self.spill_dir is not None:
            self.log.write_file(self.spill_dir / f"{ref}.txt", text, durable=False)
        head_n, tail_n = int(limit * 0.6), int(limit * 0.3)
        head, tail = text[:head_n], text[-tail_n:]
        if "\n" in head[head_n // 2:]:
            head = head[:head.rfind("\n") + 1]
        if "\n" in tail[:tail_n // 2]:
            tail = tail[tail.find("\n") + 1:]
        left = len(text) - len(head) - len(tail)
        hint = f"; read_spill(ref={ref!r}, offset, limit)" if self.spill_dir is not None else ""
        return f"{head}[... {left:,} characters left out{hint} ...]{tail}"


@dataclass
class SpillReader:
    """read_spill: a part of a long result the model was given cut (its head and tail), up to SPILL_CHARS at a time."""

    spill_dir: Path
    name: str = "read_spill"
    description: str = ("Read part of a long tool result that was shown cut: ref (from the result's note), offset and "
                        f"limit in characters (up to {SPILL_PART} come back at a time: its first line says which).")
    input_schema: dict[str, Any] = field(default_factory=lambda: {
        "type": "object", "required": ["ref"], "additionalProperties": False,
        "properties": {"ref": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
                       "limit": {"type": "integer", "minimum": 1, "maximum": SPILL_CHARS}}})
    is_concurrency_safe: bool = True
    max_result_chars: int = SPILL_CHARS + 200

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:  # noqa: ARG002
        ref = str(args["ref"])
        if not ref.startswith("sp-") or "/" in ref:
            return ToolResult(f"no spilled result {ref!r}", is_error=True)
        path = self.spill_dir / f"{ref}.txt"
        # the whole result is written by the record's writer, not waited for when its cut was shown (durable=False)
        for _ in range(int(SPILL_WRITE_WAIT_S / 0.05)):
            if path.exists():
                break
            await asyncio.sleep(0.05)
        if not path.exists():
            return ToolResult(f"no spilled result {ref!r}", is_error=True)
        text = path.read_text()
        offset = int(args.get("offset", 0))
        limit = max(1, min(int(args.get("limit", SPILL_PART)), SPILL_PART))
        part = text[offset:offset + limit]
        return ToolResult(f"[{ref}: characters {offset}-{offset + len(part)} of {len(text)}]\n{part}")


def read_spill_tool(spill_dir: Path) -> SpillReader:
    """Build the ``read_spill`` tool bound to ``spill_dir``."""
    return SpillReader(Path(spill_dir))
