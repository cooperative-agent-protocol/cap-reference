# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Persistent site notes across sessions: what a session on a site wrote down for the sessions after it - the model's
notes (note) and the operator's - kept in the store beside the sessions ($store/notes.jsonl), not in any one session's
record: a new goal is a new session, and the notes outlive it.

- A new session's first message lists them (never the system prompt: it stays the same, for the cache); a
  compaction's state carries them on, so a session that compacted still has them.
- A note is never rewritten: one that no longer holds is retired, its retirement a line of its own - what a session
  was told stays on the record. Each line carries its CRC (log.encode); a torn last line is dropped on reading.
- The file is written whole through the session's writer thread (SessionLog.write_file: its order kept with the
  record, the event loop never waiting for the disk).

The core knows nothing of what a note says: a place on the site that behaves badly, what a fault turned out to be,
what the operator prefers.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cap_harness.log import decode, encode
from cap_harness.tool import FunctionTool, Tool, ToolContext, ToolResult

NOTE_CHARS = 1000            # one note at most this long
MAX_NOTES = 200              # notes standing at once (past it: retire some first)
OPENING_CHARS = 8000         # a new session's first message lists this much of them (the newest first), the rest by notes


@dataclass
class Note:
    note_id: str
    text: str
    topic: str
    by: str                  # model | operator
    ts: float
    session: str
    retired: str | None = None          # why, once retired

    def line(self) -> str:
        day = time.strftime("%Y-%m-%d", time.localtime(self.ts))
        return f"- {self.note_id} ({day}, {self.by}){f' [{self.topic}]' if self.topic else ''} {self.text}"


def read_ops(path: Path) -> list[dict[str, Any]]:
    """The file's lines that are whole and whose CRC matches (a torn or bad line is passed over)."""
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        op = decode(raw)
        if op is not None and op.get("op") in ("add", "retire"):
            out.append(op)
    return out


class SiteNotes:
    """The notes of the site whose store holds path. write(path, text): how the whole file is written (the session's
    SessionLog.write_file); None writes it here (tests, tools)."""

    def __init__(self, path: Path, *, write: Callable[[Path, str], None] | None = None, session_id: str = "",
                 clock: Any = time) -> None:
        self.path = Path(path)
        self._write = write
        self.session_id = session_id
        self._clock = clock
        self.ops = read_ops(self.path)

    # ---- the notes

    def notes(self, *, retired: bool = False) -> list[Note]:
        by_id: dict[str, Note] = {}
        for op in self.ops:
            if op["op"] == "add":
                by_id[op["id"]] = Note(op["id"], str(op.get("text", "")), str(op.get("topic", "")),
                                       str(op.get("by", "model")), float(op.get("ts", 0.0)), str(op.get("session", "")))
            elif op["id"] in by_id:
                by_id[op["id"]].retired = str(op.get("why", "")) or "retired"
        return [n for n in by_id.values() if retired or n.retired is None]

    def add(self, text: str, *, topic: str = "", by: str = "model") -> Note:
        text, topic = " ".join(str(text).split()), " ".join(str(topic).split())[:40]
        if not text:
            raise ValueError("a note needs its text")
        if len(text) > NOTE_CHARS:
            raise ValueError(f"a note is at most {NOTE_CHARS} characters ({len(text)} given): say it shorter")
        if len(self.notes()) >= MAX_NOTES:
            raise ValueError(f"{MAX_NOTES} notes stand already: retire those that no longer hold first")
        note_id = f"n-{uuid.uuid4().hex[:8]}"
        self._append({"op": "add", "id": note_id, "text": text, "topic": topic, "by": by})
        return next(n for n in self.notes() if n.note_id == note_id)

    def retire(self, note_id: str, why: str, *, by: str = "model") -> Note:
        note = next((n for n in self.notes() if n.note_id == note_id), None)
        if note is None:
            raise KeyError(f"no standing note {note_id!r}")
        self._append({"op": "retire", "id": note_id, "why": " ".join(str(why).split())[:300] or "retired", "by": by})
        note.retired = why or "retired"
        return note

    def _append(self, op: dict[str, Any]) -> None:
        self.ops.append({**op, "ts": round(self._clock.time(), 3), "session": self.session_id})
        text = "".join(encode(o) for o in self.ops)
        if self._write is not None:
            self._write(self.path, text)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path)

    # ---- what the model is shown

    def opening(self, limit: int = OPENING_CHARS) -> str:
        """The block a new session's first message carries ("" when the site has no notes)."""
        notes = sorted(self.notes(), key=lambda n: n.ts, reverse=True)
        if not notes:
            return ""
        lines, used, left = [], 0, 0
        for n in notes:
            line = n.line()
            if used + len(line) > limit:
                left += 1
                continue
            lines.append(line)
            used += len(line) + 1
        more = f"\n({left} older notes not shown: notes lists them all)" if left else ""
        return ("<site_notes>\nNotes kept on this site by earlier sessions and its operator - what the site itself "
                "does not show. Add one with note; retire one that no longer holds with retire_note.\n"
                + "\n".join(lines) + more + "\n</site_notes>")

    def state(self) -> list[str]:
        """The standing notes, for a compaction's state (each one line)."""
        return [n.line() for n in sorted(self.notes(), key=lambda n: n.ts, reverse=True)]

    # ---- the tools

    def tools(self) -> list[Tool]:
        async def note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:  # noqa: ARG001
            try:
                n = self.add(str(args.get("text", "")), topic=str(args.get("topic", "")))
            except ValueError as exc:
                return ToolResult(f"NOT_KEPT: {exc}", is_error=True)
            return ToolResult(f"kept as {n.note_id}: later sessions on this site are shown it")

        async def retire_note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:  # noqa: ARG001
            try:
                n = self.retire(str(args.get("note_id", "")), str(args.get("why", "")))
            except KeyError as exc:
                return ToolResult(f"NOT_RETIRED: {exc.args[0]}", is_error=True)
            return ToolResult(f"{n.note_id} retired (kept on the record, no longer shown)")

        async def notes(args: dict[str, Any], ctx: ToolContext) -> ToolResult:  # noqa: ARG001
            topic, query = str(args.get("topic", "")).lower(), str(args.get("query", "")).lower()
            got = [n for n in sorted(self.notes(retired=bool(args.get("retired"))), key=lambda n: n.ts, reverse=True)
                   if (not topic or n.topic.lower() == topic) and (not query or query in n.text.lower())]
            if not got:
                return ToolResult("no note matches")
            return ToolResult("\n".join(n.line() + (f" (retired: {n.retired})" if n.retired else "") for n in got))

        fn_tools = [
            FunctionTool("note", "Keep a note for the later sessions on this site: what they should know and the site "
                         "itself does not show - a place that behaves badly, what a fault turned out to be, what the "
                         "operator prefers. Not the work's progress (the goal's check and the record hold that). Short "
                         "and factual; every later session here is shown it at its start.",
                         {"type": "object", "required": ["text"], "additionalProperties": False,
                          "properties": {"text": {"type": "string", "maxLength": NOTE_CHARS},
                                         "topic": {"type": "string", "maxLength": 40}}}, note),
            FunctionTool("retire_note", "Retire a note that no longer holds (it stays on the record, no longer shown).",
                         {"type": "object", "required": ["note_id", "why"], "additionalProperties": False,
                          "properties": {"note_id": {"type": "string"}, "why": {"type": "string"}}}, retire_note),
            FunctionTool("notes", "The site's notes (the standing ones, the newest first): by topic, by a word in "
                         "them, the retired ones too.",
                         {"type": "object", "additionalProperties": False,
                          "properties": {"topic": {"type": "string"}, "query": {"type": "string"},
                                         "retired": {"type": "boolean"}}}, notes, is_concurrency_safe=True),
        ]
        setattr(fn_tools[2], "for_children", True)  # sub-conversations may read standing notes
        tools: list[Tool] = list(fn_tools)
        return tools
