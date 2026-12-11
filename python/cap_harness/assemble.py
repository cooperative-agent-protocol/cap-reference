# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""The next Messages request, from the session's record alone (a pure function: the running process and one restarted
on the same record build the same request from the same entries).

- The current epoch only: from its first entry (the session's start, or a compaction whose summary and state open
  it) to the end. Entries of other kinds than entries.MODEL_VISIBLE never reach the model.
- User-side entries in a row become one user message: the tool results first (the API wants them right after the
  turn that asked for them), then the other blocks in the order they were recorded. An assistant entry is its blocks
  as the SDK gave them (thinking and redacted_thinking included, unchanged: their signatures bind the turn).
- Every tool_use of an assistant turn must be answered in the next user message (and nothing else answered there);
  a record that breaks it is refused (AssemblyError) - the resume closes dangling calls before it assembles.
- Cache breakpoints (three, never recorded): the end of the system (with the tools: 1 h), the epoch's first message
  (1 h), the last message (5 min, or 1 h when a long wait follows). The 1 h breakpoints come before the 5 min one, as
  the API requires; each request's last breakpoint is where the next one's look-back (20 blocks) finds the cache, a
  turn adding a few blocks.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from cap_harness.entries import EntryType

UNMARKABLE = {"thinking", "redacted_thinking"}


class AssemblyError(ValueError):
    """The record cannot be sent as it is (a tool_use left unanswered, a result for nothing asked)."""


@dataclass(frozen=True)
class Fixed:
    """What does not come from the record: the model, the system prompt's blocks, the tools, the request's settings."""

    model: str
    system: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    max_tokens: int
    settings: dict[str, Any] = field(default_factory=dict)      # thinking, output_config (effort), betas ...

    def digest(self) -> str:
        """The hash of what the cache's prefix and the thinking's binding depend on (system, tools, settings)."""
        body = json.dumps({"system": self.system, "tools": self.tools, "settings": self.settings, "model": self.model},
                          sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(body.encode()).hexdigest()[:16]


def epoch_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The model-visible entries of the latest epoch (from its compaction on, or from the start)."""
    start = 0
    for i, e in enumerate(entries):
        if e.get("type") == EntryType.COMPACTION:
            start = i
    return [e for e in entries[start:] if e.get("type") in {t.value for t in
                                                             (EntryType.USER_MESSAGE, EntryType.ASSISTANT,
                                                              EntryType.TOOL_RESULTS, EntryType.COMPACTION)}]


def _user_blocks(e: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """(tool results, other blocks) a user-side entry adds."""
    t = e["type"]
    if t == EntryType.TOOL_RESULTS:
        return [copy.deepcopy(b) for b in e.get("results", [])], []
    if t == EntryType.COMPACTION:
        return [], [{"type": "text", "text": e["opening"]}]
    content = e.get("content", [])
    if isinstance(content, str):
        return [], [{"type": "text", "text": content}]
    return [], [copy.deepcopy(b) for b in content]


def messages_of(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation of the latest epoch as the API's messages (no cache markers), checked."""
    out: list[dict[str, Any]] = []
    results: list[dict] = []
    others: list[dict] = []

    def close_user() -> None:
        nonlocal results, others
        if results or others:
            out.append({"role": "user", "content": results + others})
        results, others = [], []

    for e in epoch_entries(entries):
        if e["type"] == EntryType.ASSISTANT:
            close_user()
            out.append({"role": "assistant", "content": [copy.deepcopy(b) for b in e.get("content", [])]})
        else:
            r, o = _user_blocks(e)
            results += r
            others += o
    close_user()
    _check(out)
    return out


def _check(messages: list[dict[str, Any]]) -> None:
    if messages and messages[0]["role"] != "user":
        raise AssemblyError("the conversation does not open with a user message")
    asked: set[str] = set()
    for i, m in enumerate(messages):
        blocks = m["content"]
        if m["role"] == "assistant":
            if asked:
                raise AssemblyError(f"message {i}: tool calls {sorted(asked)} were never answered")
            asked = {b["id"] for b in blocks if b.get("type") == "tool_use"}
        else:
            answered = [b.get("tool_use_id") for b in blocks if b.get("type") == "tool_result"]
            if set(answered) != asked or len(answered) != len(set(answered)):
                raise AssemblyError(f"message {i}: answers {sorted(map(str, answered))} for calls {sorted(asked)}")
            kinds = [b.get("type") for b in blocks]
            if "tool_result" in kinds and any(k != "tool_result" for k in kinds[:len(answered)]):
                raise AssemblyError(f"message {i}: the tool results do not come first")
            asked = set()
        if i > 0 and messages[i - 1]["role"] == m["role"]:
            raise AssemblyError(f"message {i}: two {m['role']} messages in a row")
    if asked:
        raise AssemblyError(f"the last turn's tool calls {sorted(asked)} are unanswered")


def _mark(block: dict[str, Any], ttl: str) -> dict[str, Any]:
    marker = {"type": "ephemeral"} if ttl == "5m" else {"type": "ephemeral", "ttl": ttl}
    return {**block, "cache_control": marker}


def _mark_message(message: dict[str, Any], ttl: str) -> bool:
    blocks = message["content"]
    for j in range(len(blocks) - 1, -1, -1):
        if blocks[j].get("type") not in UNMARKABLE:
            blocks[j] = _mark(blocks[j], ttl)
            return True
    return False


def assemble(entries: list[dict[str, Any]], fixed: Fixed, *, long_wait: bool = False) -> dict[str, Any]:
    """The request's keyword arguments (messages.create / messages.stream). long_wait: the last breakpoint for 1 h."""
    messages = messages_of(entries)
    system = [dict(b) for b in fixed.system]
    if system:
        system[-1] = _mark(system[-1], "1h")
    tools = [dict(t) for t in fixed.tools]
    if messages:
        _mark_message(messages[0], "1h")                    # the epoch's opening (the start or the summary)
        if len(messages) > 1:
            _mark_message(messages[-1], "1h" if long_wait else "5m")
    return {"model": fixed.model, "max_tokens": fixed.max_tokens, "system": system, "tools": tools,
            "messages": messages, **copy.deepcopy(fixed.settings)}


def strip_markers(request: dict[str, Any]) -> dict[str, Any]:
    """The request without its cache markers (two requests compared as the model sees them)."""
    def clean(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in b.items() if k != "cache_control"} for b in blocks]
    out = dict(request)
    out["system"] = clean(request.get("system", []))
    out["tools"] = clean(request.get("tools", []))
    out["messages"] = [{"role": m["role"], "content": clean(m["content"])} for m in request.get("messages", [])]
    return out
