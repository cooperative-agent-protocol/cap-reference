# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""General durable agent harness shared by Site and Machine agents (`cap_harness`).

``cap_harness`` knows neither the site, nor the machines, nor the domain: environment
and domain tools are supplied through ``Tool`` and ``Plugin`` interfaces. Every model-visible
step is appended to a CRC-checked JSONL record (``SessionLog``), from which the next LLM
request is deterministically assembled (``assemble``) so a restarted process resumes from
the exact recorded context without re-executing acting tool calls.
"""

from __future__ import annotations

from cap_harness.assemble import (
    UNMARKABLE,
    AssemblyError,
    Fixed,
    assemble,
    epoch_entries,
    messages_of,
    strip_markers,
)
from cap_harness.compaction import (
    FORCE_TOKENS,
    STATE_MAX_CHARS,
    SUMMARY_REQUEST,
    THRESHOLD_TOKENS,
    Compactor,
    context_tokens,
)
from cap_harness.entries import DURABLE, MODEL_VISIBLE, EntryType
from cap_harness.llm import (
    AnthropicMessagesClient,
    ApiError,
    FailoverMessagesClient,
    MessagesClient,
    OpenAICompatibleMessagesClient,
    OwnLoopClient,
    Reply,
    classify,
    create_messages_client,
    own_loop,
)
from cap_harness.log import ReadResult, RepairResult, SessionLog, StoreLock, decode, encode, read_log, repair
from cap_harness.memory import MAX_NOTES, NOTE_CHARS, OPENING_CHARS, Note, SiteNotes, read_ops
from cap_harness.pipeline import (
    API_WAITS_S,
    DURABLE_WAIT_S,
    SPILL_CHARS,
    SPILL_PART,
    SPILL_WRITE_WAIT_S,
    TOOL_TIMEOUT_S,
    Plugin,
    SpillReader,
    TurnResult,
    Turns,
    read_spill_tool,
)
from cap_harness.resume import RESTARTED, ResumeState, close_dangling, inspect, resume_note
from cap_harness.schema import problems
from cap_harness.session import OpenSession, open_store
from cap_harness.tool import (
    TOOL_NAME_RE,
    FunctionTool,
    Tool,
    ToolContext,
    ToolResult,
    sanitize_tool_name,
    to_tool_spec,
)

__version__ = "0.1.0"

__all__ = [
    "API_WAITS_S",
    "AnthropicMessagesClient",
    "ApiError",
    "AssemblyError",
    "Compactor",
    "DURABLE",
    "DURABLE_WAIT_S",
    "EntryType",
    "FORCE_TOKENS",
    "FailoverMessagesClient",
    "Fixed",
    "FunctionTool",
    "MAX_NOTES",
    "MODEL_VISIBLE",
    "MessagesClient",
    "NOTE_CHARS",
    "Note",
    "OPENING_CHARS",
    "OpenAICompatibleMessagesClient",
    "OpenSession",
    "OwnLoopClient",
    "Plugin",
    "RESTARTED",
    "ReadResult",
    "RepairResult",
    "Reply",
    "ResumeState",
    "SPILL_CHARS",
    "SPILL_PART",
    "SPILL_WRITE_WAIT_S",
    "STATE_MAX_CHARS",
    "SUMMARY_REQUEST",
    "SessionLog",
    "SiteNotes",
    "SpillReader",
    "StoreLock",
    "THRESHOLD_TOKENS",
    "TOOL_NAME_RE",
    "TOOL_TIMEOUT_S",
    "Tool",
    "ToolContext",
    "ToolResult",
    "TurnResult",
    "Turns",
    "UNMARKABLE",
    "assemble",
    "classify",
    "close_dangling",
    "context_tokens",
    "create_messages_client",
    "decode",
    "encode",
    "epoch_entries",
    "inspect",
    "messages_of",
    "open_store",
    "own_loop",
    "problems",
    "read_log",
    "read_ops",
    "read_spill_tool",
    "repair",
    "resume_note",
    "sanitize_tool_name",
    "strip_markers",
    "to_tool_spec",
]
