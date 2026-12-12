# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""A session taken up again after its Site restarted - the core's part: the record read back and closed where the
crash left it, the note the model gets. What the environment reconciles (the machines' manifests, the ends of their
work that arrive after, who needs an operator's reset) comes from the environment's side and goes into the note as it
is given.

Nothing on the record is run again: a tool call the crash left unanswered gets an error result saying its effect is
not known; the jobs started and never ended are marked interrupted_by_restart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from cap_harness.assemble import epoch_entries
from cap_harness.entries import EntryType

RESTARTED = ("The Site restarted while this call ran: whether it took effect is not known. Do not assume it did or "
             "did not - read the reconciliation in the note after these results and the current state.")


@dataclass
class ResumeState:
    epoch: int = 0
    next_seq: int = 0
    dangling: list[dict[str, Any]] = field(default_factory=list)    # the tool_use blocks left unanswered
    started_not_ended: list[str] = field(default_factory=list)      # tool_call_started without results (acted?)
    last_mono: float | None = None
    goal_id: str | None = None


def inspect(entries: list[dict[str, Any]]) -> ResumeState:
    """Where the record stands: its epoch, the next seq, the calls a crash left unanswered."""
    st = ResumeState()
    if not entries:
        return st
    st.next_seq = int(entries[-1]["seq"]) + 1
    st.epoch = int(entries[-1].get("epoch", 0))
    st.last_mono = entries[-1].get("mono")
    for e in entries:
        if e.get("type") == EntryType.GOAL_SET:
            st.goal_id = (e.get("goal") or {}).get("goal_id")
    visible = epoch_entries(entries)
    answered: set[str] = set()
    last_calls: list[dict[str, Any]] = []
    for e in visible:
        if e["type"] == EntryType.ASSISTANT:
            last_calls = [b for b in e.get("content", []) if b.get("type") == "tool_use"]
            answered = set()
        elif e["type"] == EntryType.TOOL_RESULTS:
            answered |= {r.get("tool_use_id") for r in e.get("results", [])}
    st.dangling = [c for c in last_calls if c.get("id") not in answered]
    dangling_ids = {str(c["id"]) for c in st.dangling if c.get("id") is not None}
    started = {
        str(e["tool_use_id"])
        for e in entries
        if e.get("type") == EntryType.TOOL_CALL_STARTED and e.get("tool_use_id") is not None
    }
    st.started_not_ended = sorted(i for i in started if i in dangling_ids)
    return st


def close_dangling(record: Any, state: ResumeState) -> None:
    """The unanswered calls answered with an error (their effect unknown), so the record can be sent again."""
    if not state.dangling:
        return
    results = [{"type": "tool_result", "tool_use_id": c["id"], "content": RESTARTED, "is_error": True}
               for c in state.dangling]
    record(EntryType.TOOL_RESULTS, {"results": results, "resumed": True})


def resume_note(*, down_s: float | None, reconciliation: dict[str, Any], interrupted_jobs: list[str]) -> str:
    """The note the model reads first after a restart."""
    lines = ["<harness_note>"]
    lines.append("The Site restarted" + (f" (down {down_s:.0f} s)" if down_s is not None else "") + ". None of the "
                 "jobs started before is running now" + (f" ({', '.join(interrupted_jobs)})" if interrupted_jobs else "")
                 + "; work that was under way on a machine was stopped by the machine when the Site's stream ended.")
    if reconciliation:
        lines.append("Reconciliation: " + json.dumps(reconciliation, ensure_ascii=False, default=str))
    lines.append("Re-plan from the current state; do not repeat a call just because it was made before.")
    lines.append("</harness_note>")
    return "\n".join(lines)
