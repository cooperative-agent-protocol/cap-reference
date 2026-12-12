# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""The kinds of entry in a session's record and how each is kept: which the model sees (the next request is assembled
from those alone) and which are written to the disk at once (fsync before anything that depends on them happens -
an assistant's reply before its tools run, a tool's start before it acts on a machine)."""

from __future__ import annotations

import sys
from enum import Enum

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:                                   # Python 3.10: its value as a str, as StrEnum's
    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)

        def __format__(self, spec: str) -> str:
            return format(str(self.value), spec)


class EntryType(StrEnum):
    SESSION_START = "session_start"          # the model, the settings, the system prompt's and tools' text and hash
    GOAL_SET = "goal_set"
    GOAL_UPDATE = "goal_update"
    USER_MESSAGE = "user_message"            # a start, a continuation, an operator's message, a block of events
    ASSISTANT = "assistant"                  # the SDK's blocks as they came, stop_reason, usage, request id, latency
    TOOL_CALL_STARTED = "tool_call_started"  # written before a tool that acts runs
    TOOL_RESULTS = "tool_results"            # the results as sent (spill references), durations, guards' decisions
    CAP_OUT = "cap_out"                      # a WorkOrder, a CancelWorkOrder or a ModeCommand sent
    WORK_ORDER = "work_order"
    JOB_STARTED = "job_started"
    JOB_EVENT = "job_event"
    JOB_ENDED = "job_ended"
    TURN_DISCARDED = "turn_discarded"        # cut short, refused, over the window - never run, never sent again
    REQUEST_FAILED = "request_failed"
    COMPACTION = "compaction"                # a new epoch: its summary, its state checkpoint, the range it covers
    OPERATOR_QUESTION = "operator_question"
    OPERATOR_ANSWER = "operator_answer"
    QUESTION_CLOSED = "question_closed"      # a question no one answered in time, or one an abandon withdrew
    CONTROL = "control"                      # an operator's request: reset, answer, message, pause, resume,
                                             # interrupt, abandon - and its result
    PERMISSION = "permission"                # a call a rule named: the mode, the reasons, the decision
    PERMISSION_USED = "permission_used"      # the call an approval was given for ran: what it covers counts
    PREVIEW_DECISION = "preview_decision"    # who said yes or no to an action's preview: the preview's id and digest,
                                             # the mode, the decision, the question, by whom
    APPROVAL_STEP = "approval_step"          # the approval ladder's step changed or reset: from, to, why, the count,
                                             # by, its thresholds
    ROUND_START = "round_start"
    ROUND_END = "round_end"
    VERIFY = "verify"                        # an acceptance check's result
    RESUME = "resume"                        # a restart's reconciliation
    SESSION_END = "session_end"
    CHILD_START = "child_start"              # a sub-conversation's task, its tools (its record its own)
    CHILD_USAGE = "child_usage"              # a child reply's usage: the session's spend counts it
    CHILD_END = "child_end"                  # how the child ended, its turns and spend


#: What the model sees: the next request is built from these entries (and the epoch's summary) only.
MODEL_VISIBLE = frozenset({EntryType.USER_MESSAGE, EntryType.ASSISTANT, EntryType.TOOL_RESULTS,
                           EntryType.COMPACTION})

#: Written to the disk before the harness goes on (the others within the log's fsync period).
DURABLE = frozenset({EntryType.SESSION_START, EntryType.GOAL_SET, EntryType.GOAL_UPDATE, EntryType.ASSISTANT,
                     EntryType.TOOL_CALL_STARTED, EntryType.CAP_OUT, EntryType.WORK_ORDER, EntryType.JOB_STARTED,
                     EntryType.JOB_ENDED, EntryType.COMPACTION, EntryType.OPERATOR_ANSWER, EntryType.QUESTION_CLOSED,
                     EntryType.ROUND_END, EntryType.RESUME, EntryType.SESSION_END, EntryType.CHILD_END,
                     EntryType.PREVIEW_DECISION, EntryType.APPROVAL_STEP})
