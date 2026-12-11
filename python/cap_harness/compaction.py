# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""The context kept within the model's window: once a request's context passes the threshold (800k of the 1M window
by default, 950k always), the conversation is summarised and a new epoch opens with the summary.

- The summary is asked of the same model, with the same system, tools and conversation and one more user request
  (so the cache is read, not written again). It asks for facts and decisions, not for the model's reasoning.
- The new epoch opens with one user message: <session_summary> (the model's) and <harness_state> (the harness's own
  checkpoint: the goal, the budget, the round, the jobs, whatever the caller's state function gives), then "go on".
  Nothing of the old epoch crosses the boundary (no tool pair, no thinking block).
- A summary that cannot be had (the request fails, or the model calls a tool twice) falls back to the state alone.
- The summary and the state are on the record (compaction, durable); the log's epoch moves on.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from cap_harness.assemble import assemble
from cap_harness.entries import EntryType
from cap_harness.llm import ApiError
from cap_harness.pipeline import Turns

logger = logging.getLogger(__name__)

THRESHOLD_TOKENS = 800_000
FORCE_TOKENS = 950_000
STATE_MAX_CHARS = 12_000

SUMMARY_REQUEST = (
    "<harness_request>The conversation is about to be compacted: write a summary that a fresh context can continue "
    "from. Do not call any tool. Write facts and decisions, not your reasoning, under these headings: the goal and its "
    "acceptance (their ids); the site's state now; the work done and its numbers; the work still open (exact job and "
    "task ids); the decisions taken and why; the problems and the open questions; what to do next."
    "</harness_request>")


def context_tokens(usage: dict[str, int]) -> int:
    """A request's context as the API counted it: plain input, cache reads and writes."""
    return (int(usage.get("input_tokens", 0)) + int(usage.get("cache_read_input_tokens", 0))
            + int(usage.get("cache_creation_input_tokens", 0)))


class Compactor:
    def __init__(self, turns: Turns, state: Callable[[], dict[str, Any]], *, threshold: int = THRESHOLD_TOKENS,
                 force: int = FORCE_TOKENS) -> None:
        self.turns = turns
        self.state = state
        self.threshold = threshold
        self.force = force
        self.compactions = 0

    def due(self) -> bool:
        """The last reply's context past the threshold."""
        for e in reversed(self.turns.entries):
            if e.get("type") == EntryType.ASSISTANT:
                return context_tokens(e.get("usage") or {}) >= self.threshold
            if e.get("type") == EntryType.COMPACTION:
                return False
        return False

    async def compact(self) -> bool:
        """A new epoch opened with the summary and the state (True), or with the state alone when no summary came."""
        entries = self.turns.entries
        first = next((e["seq"] for e in reversed(entries) if e.get("type") == EntryType.COMPACTION), None)
        first = first if first is not None else (entries[0]["seq"] if entries else 0)
        summary = await self._summary()
        state = self.state()
        state_text = json.dumps(state, ensure_ascii=False, default=str)
        if len(state_text) > STATE_MAX_CHARS:
            state_text = state_text[:STATE_MAX_CHARS] + " ...(cut)"
        opening = ""
        if summary:
            opening += f"<session_summary>\n{summary}\n</session_summary>\n"
        opening += f"<harness_state>\n{state_text}\n</harness_state>\n"
        opening += ("The conversation before this was compacted into the summary and the state above. Go on toward the "
                    "goal from here.")
        epoch = self.turns.log.epoch + 1
        self.turns.log.new_epoch(epoch)
        self.turns.record(EntryType.COMPACTION, {"opening": opening, "summary": summary, "state": state,
                                                 "covers": [first, entries[-1]["seq"] if entries else first],
                                                 "epoch": epoch}, durable=True)
        self.compactions += 1
        return True

    async def _summary(self) -> str:
        request = assemble(self.turns.entries, self.turns.fixed)
        ask = {"type": "text", "text": SUMMARY_REQUEST}
        messages = request["messages"]
        if messages and messages[-1]["role"] == "user":
            messages[-1] = {"role": "user", "content": [*messages[-1]["content"], ask]}
        else:
            messages.append({"role": "user", "content": [ask]})
        for _ in range(2):
            try:
                reply = await self.turns.client.create(request)
            except ApiError as exc:
                logger.warning("[harness] the summary was not had (%s): the state alone", exc.kind)
                return ""
            if not reply.tool_uses and reply.text().strip():
                return reply.text().strip()
            # a tool called: asked once more, plainly
            messages.append({"role": "assistant", "content": reply.content})
            messages.append({"role": "user", "content": [
                *({"type": "tool_result", "tool_use_id": b["id"], "content": "not run: write the summary instead",
                   "is_error": True} for b in reply.tool_uses),
                {"type": "text", "text": "Do not call tools now. Write the summary as text."}]})
        return ""
