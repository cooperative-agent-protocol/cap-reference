# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit and architectural isolation tests for `cap_harness`."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import cap_harness
from cap_harness import (
    DURABLE,
    MODEL_VISIBLE,
    Compactor,
    EntryType,
    Fixed,
    FunctionTool,
    OwnLoopClient,
    Plugin,
    Reply,
    SessionLog,
    SiteNotes,
    ToolContext,
    ToolResult,
    Turns,
    close_dangling,
    encode,
    inspect,
    open_store,
    read_log,
    read_spill_tool,
    repair,
    resume_note,
    sanitize_tool_name,
    to_tool_spec,
)

HARNESS_ROOT = Path(cap_harness.__file__).resolve().parent
FORBIDDEN_PREFIXES = ("cap_sdk", "cap.v0", "cap", "cap_pangaea", "cap_conformance", "cap_bench", "cap_coordination_kit")


def _all_imports(tree: ast.AST) -> list[tuple[str, bool]]:
    """Return (module_name, is_top_level) for every import statement in ``tree``."""
    top_nodes = set(getattr(tree, "body", []))
    found: list[tuple[str, bool]] = []

    def walk(node: ast.AST, top: bool) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, top))
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.module, top))
        for child in ast.iter_child_nodes(node):
            is_child_top = top and (
                child in top_nodes or isinstance(node, (ast.If, ast.Try))
            )
            walk(child, is_child_top)

    walk(tree, True)
    return found


def test_ast_isolation_and_zero_third_party_import_time_deps() -> None:
    py_files = sorted(HARNESS_ROOT.rglob("*.py"))
    assert len(py_files) >= 12

    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    bad_domain: list[tuple[str, str]] = []
    bad_third_party_top: list[tuple[str, str]] = []

    for path in py_files:
        rel = path.relative_to(HARNESS_ROOT).as_posix()
        for mod, is_top in _all_imports(ast.parse(path.read_text(encoding="utf-8"))):
            root = mod.split(".")[0]
            if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                bad_domain.append((rel, mod))
            if is_top and root != "cap_harness" and root not in stdlib:
                bad_third_party_top.append((rel, mod))

    assert bad_domain == [], f"cap_harness must not import CAP SDK, proto, or domain modules: {bad_domain}"
    assert bad_third_party_top == [], f"cap_harness must not import third-party modules at import time: {bad_third_party_top}"

    # Subprocess check confirming runtime import loads only stdlib + cap_harness.
    code = (
        "import sys, cap_harness; "
        "stdlib = set(sys.stdlib_module_names); "
        "extra = [m for m in sys.modules if m.split('.')[0] not in stdlib "
        "and not m.startswith(('cap_harness', '_')) and m not in ('site', ' sitecustomize', 'usercustomize')]; "
        "banned = [m for m in extra if m.split('.')[0] in "
        "('anthropic', 'grpc', 'google', 'numpy', 'pydantic', 'cryptography', 'cap_sdk', 'cap', 'cap_pangaea')]; "
        "assert not banned, banned"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=HARNESS_ROOT.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess import check failed: {res.stderr or res.stdout}"


def test_entry_types_bit_exact_compatibility() -> None:
    expected = {
        "SESSION_START": "session_start",
        "GOAL_SET": "goal_set",
        "GOAL_UPDATE": "goal_update",
        "USER_MESSAGE": "user_message",
        "ASSISTANT": "assistant",
        "TOOL_CALL_STARTED": "tool_call_started",
        "TOOL_RESULTS": "tool_results",
        "CAP_OUT": "cap_out",
        "WORK_ORDER": "work_order",
        "JOB_STARTED": "job_started",
        "JOB_EVENT": "job_event",
        "JOB_ENDED": "job_ended",
        "TURN_DISCARDED": "turn_discarded",
        "REQUEST_FAILED": "request_failed",
        "COMPACTION": "compaction",
        "OPERATOR_QUESTION": "operator_question",
        "OPERATOR_ANSWER": "operator_answer",
        "QUESTION_CLOSED": "question_closed",
        "CONTROL": "control",
        "PERMISSION": "permission",
        "PERMISSION_USED": "permission_used",
        "PREVIEW_DECISION": "preview_decision",
        "APPROVAL_STEP": "approval_step",
        "ROUND_START": "round_start",
        "ROUND_END": "round_end",
        "VERIFY": "verify",
        "RESUME": "resume",
        "SESSION_END": "session_end",
        "CHILD_START": "child_start",
        "CHILD_USAGE": "child_usage",
        "CHILD_END": "child_end",
    }
    assert {m.name: m.value for m in EntryType} == expected
    assert {m.value for m in MODEL_VISIBLE} == {"user_message", "assistant", "tool_results", "compaction"}
    assert "tool_call_started" in {m.value for m in DURABLE}
    assert "compaction" in {m.value for m in DURABLE}


class _ScriptedClient:
    def __init__(self, steps: list[Reply]) -> None:
        self.steps = list(steps)
        self.requests: list[dict[str, Any]] = []

    async def create(self, request: dict[str, Any]) -> Reply:
        self.requests.append(request)
        if not self.steps:
            return Reply(content=[{"type": "text", "text": "done"}], stop_reason="end_turn")
        return self.steps.pop(0)


class _AuditPlugin(Plugin):
    def __init__(self) -> None:
        self.events: list[str] = []

    async def before_request(self, turns: Turns) -> None:
        self.events.append(f"before_request:{len(turns.entries)}")

    async def after_reply(self, turns: Turns, reply: Reply) -> None:
        self.events.append(f"after_reply:{reply.stop_reason}")

    async def before_tool(self, turns: Turns, call: dict[str, Any], tool: Any) -> ToolResult | None:
        self.events.append(f"before_tool:{call['name']}")
        return None

    async def after_tool(self, turns: Turns, call: dict[str, Any], result: ToolResult) -> ToolResult:
        self.events.append(f"after_tool:{call['name']}:{result.is_error}")
        return result


@pytest.mark.asyncio
async def test_full_turn_compaction_spill_memory_and_crash_resume(tmp_path: Path) -> None:
    assert sanitize_tool_name("domain.act") == "domain_act"
    with pytest.raises(ValueError, match="Anthropic"):
        to_tool_spec(FunctionTool("domain.act", "bad", {"type": "object"}, lambda a, c: ToolResult("x")))

    store_dir = tmp_path / "store"
    sess = open_store(store_dir, run_id="run-1")
    assert sess.resumed is None
    assert isinstance(sess.log, SessionLog)
    assert inspect(sess.entries).next_seq == 0

    notes = SiteNotes(store_dir / "notes.jsonl", write=sess.log.write_file, session_id=sess.session_id)
    added = notes.add("North ramp softens after rain", topic="terrain")
    assert added.note_id.startswith("n-")
    assert "North ramp" in notes.opening()

    acted_calls: list[dict[str, Any]] = []

    async def act_fn(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        assert not ctx.aborted()
        # Because tool.acts is True, tool_call_started must already be flushed to disk before act_fn runs.
        disk_types = [e["type"] for e in read_log(sess.directory / "log.jsonl").entries]
        assert disk_types[-1] == EntryType.TOOL_CALL_STARTED
        acted_calls.append(args)
        return ToolResult(f"sum={args['a'] + args['b']}")

    act_tool = FunctionTool(
        name="add_act",
        description="Add two numbers as an acting tool",
        input_schema={
            "type": "object",
            "required": ["a", "b"],
            "additionalProperties": False,
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
        fn=act_fn,
    )
    act_tool.acts = True  # type: ignore[attr-defined]

    long_payload = "\n".join(f"row-{i:04d}:" + ("z" * 40) for i in range(400))
    big_tool = FunctionTool(
        name="big_read",
        description="Return a large read-only payload",
        input_schema={"type": "object", "additionalProperties": False},
        fn=lambda a, c: ToolResult(long_payload),
        is_concurrency_safe=True,
    )
    spill_dir = sess.directory / "spill"
    spill_reader = read_spill_tool(spill_dir)
    all_tools = [act_tool, big_tool, spill_reader, *notes.tools()]

    fixed = Fixed(
        model="claude-opus-5-5",
        system=({"type": "text", "text": "You coordinate machines."},),
        tools=tuple(to_tool_spec(t) for t in all_tools),
        max_tokens=32_000,
    )

    script = _ScriptedClient(
        [
            Reply(
                content=[
                    {"type": "thinking", "thinking": "compute first", "signature": "sig-1"},
                    {"type": "tool_use", "id": "tu-1", "name": "add_act", "input": {"a": 4, "b": 6}},
                    {"type": "tool_use", "id": "tu-2", "name": "big_read", "input": {}},
                ],
                stop_reason="tool_use",
                usage={"input_tokens": 900_000, "output_tokens": 50},
            ),
            Reply(
                content=[{"type": "text", "text": "Computed sum=10 and inspected payload."}],
                stop_reason="end_turn",
                usage={"input_tokens": 905_000, "output_tokens": 30},
            ),
            # Summary response consumed by Compactor.compact()
            Reply(
                content=[{"type": "text", "text": "Goal open; sum=10 recorded; north ramp note active."}],
                stop_reason="end_turn",
                usage={"input_tokens": 906_000, "output_tokens": 40},
            ),
        ]
    )
    plugin = _AuditPlugin()
    turns = Turns(
        log=sess.log,
        entries=sess.entries,
        fixed=fixed,
        tools=all_tools,
        client=OwnLoopClient(script),
        plugins=[plugin],
        spill_dir=spill_dir,
    )

    turns.say("Start task.")
    r1 = await turns.turn()
    assert r1.kind == "tools"
    assert acted_calls == [{"a": 4, "b": 6}]

    # Verify spilled output can be read back via read_spill_tool.
    spilled_content = sess.entries[-1]["results"][1]["content"]
    assert "characters left out" in spilled_content
    ref = spilled_content.split("read_spill(ref='")[1].split("'")[0]
    sess.log.flush(5.0)
    spill_part = await spill_reader.execute({"ref": ref, "offset": 0, "limit": 64}, ToolContext())
    assert not spill_part.is_error and long_payload[:64] in spill_part.content

    r2 = await turns.turn()
    assert r2.kind == "end" and r2.reply is not None and "sum=10" in r2.reply.text()
    assert "before_tool:add_act" in plugin.events and "after_tool:big_read:False" in plugin.events

    # Context exceeded 800k threshold -> compact into epoch 1.
    compactor = Compactor(turns, state=lambda: {"progress": "sum=10", "notes": notes.state()})
    assert compactor.due() is True
    assert await compactor.compact() is True
    assert sess.log.epoch == 1
    assert compactor.due() is False

    # Simulate an unanswered tool call followed by a mid-write crash (torn JSONL tail).
    turns.record(
        EntryType.ASSISTANT,
        {
            "content": [{"type": "tool_use", "id": "tu-crash", "name": "add_act", "input": {"a": 1, "b": 2}}],
            "stop_reason": "tool_use",
        },
        durable=True,
    )
    turns.record(
        EntryType.TOOL_CALL_STARTED,
        {"tool_use_id": "tu-crash", "name": "add_act", "input": {"a": 1, "b": 2}},
        durable=True,
    )
    sess.close()

    log_path = sess.directory / "log.jsonl"
    good_bytes = log_path.read_bytes()
    log_path.write_bytes(good_bytes + encode({"seq": 999, "type": "user_message"})[:18].encode("utf-8"))
    assert read_log(log_path).torn_tail is True

    # Reopen store: open_store repairs the torn tail and inspects dangling tool calls.
    resumed_sess = open_store(store_dir, run_id="run-2")
    try:
        assert resumed_sess.resumed is not None
        assert resumed_sess.resumed.epoch == 1
        assert [c["id"] for c in resumed_sess.resumed.dangling] == ["tu-crash"]
        assert resumed_sess.resumed.started_not_ended == ["tu-crash"]

        resumed_Client = _ScriptedClient(
            [Reply(content=[{"type": "text", "text": "Resumed cleanly without re-running tu-crash."}], stop_reason="end_turn")]
        )
        resumed_turns = Turns(
            log=resumed_sess.log,
            entries=resumed_sess.entries,
            fixed=fixed,
            tools=all_tools,
            client=resumed_Client,
            spill_dir=spill_dir,
        )
        close_dangling(resumed_turns.record, resumed_sess.resumed)
        resumed_turns.say(resume_note(down_s=resumed_sess.down_s, reconciliation={"machines": "idle"}, interrupted_jobs=["job-1"]))

        r3 = await resumed_turns.turn()
        assert r3.kind == "end"
        assert len(acted_calls) == 1  # tu-crash was never re-run!
    finally:
        resumed_sess.close()

    repaired = repair(log_path)
    assert repaired.corrupt_at is None and repaired.torn_tail is False
