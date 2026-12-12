# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ADR-013 provider-neutral MessagesClient implementations and offline local failover in cap_harness."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from cap_harness.assemble import Fixed
from cap_harness.llm import (
    ApiError,
    FailoverMessagesClient,
    OpenAICompatibleMessagesClient,
    Reply,
    create_messages_client,
)
from cap_harness.pipeline import Turns
from cap_harness.session import open_store
from cap_harness.tool import FunctionTool, ToolContext, ToolResult, to_tool_spec


class _MockOpenAIServer:
    """In-process HTTP server emulating an OpenAI / vLLM / Ollama /v1/chat/completions endpoint."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.received: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.received.append(body)
                idx = min(len(outer.received) - 1, len(outer.responses) - 1)
                payload = json.dumps(outer.responses[idx]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ARG002
                return

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.mark.asyncio
async def test_openai_compatible_client_drives_full_cap_harness_tool_loop(tmp_path: Path) -> None:
    server = _MockOpenAIServer([
        {
            "id": "chatcmpl-local-1",
            "model": "qwen2.5-coder-32b-instruct",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "Checking machine status first.",
                        "tool_calls": [
                            {
                                "id": "call_status_1",
                                "type": "function",
                                "function": {
                                    "name": "read_pose",
                                    "arguments": json.dumps({"unit": "meters"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        },
        {
            "id": "chatcmpl-local-2",
            "model": "qwen2.5-coder-32b-instruct",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Machine stands at (12.5, -4.0).",
                    },
                }
            ],
            "usage": {"prompt_tokens": 160, "completion_tokens": 12},
        },
    ])
    try:
        client = OpenAICompatibleMessagesClient(
            base_url=server.base_url,
            api_key="local-vllm",
            default_model="qwen2.5-coder-32b-instruct",
            timeout_s=10.0,
        )

        async def _read_pose(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
            return ToolResult(json.dumps({"x": 12.5, "y": -4.0, "unit": args.get("unit", "m")}))

        tool = FunctionTool(
            name="read_pose",
            description="Read current planar pose.",
            input_schema={
                "type": "object",
                "properties": {"unit": {"type": "string"}},
            },
            fn=_read_pose,
            is_concurrency_safe=True,
        )

        sess = open_store(tmp_path / "harness_store")
        try:
            fixed = Fixed(
                model="qwen2.5-coder-32b-instruct",
                system=({"type": "text", "text": "You operate an autonomous field machine."},),
                tools=(to_tool_spec(tool),),
                max_tokens=512,
            )
            turns = Turns(
                log=sess.log,
                entries=sess.entries,
                fixed=fixed,
                tools=(tool,),
                client=client,
                ctx=ToolContext(machine_id="machine-01"),
                spill_dir=sess.directory / "spill",
                api_waits_s=(),
            )
            turns.say("Where does the machine stand?")
            r1 = await turns.turn()
            assert r1.kind == "tools"
            r2 = await turns.turn()
            assert r2.kind == "end"
            assert r2.reply is not None and "12.5" in r2.reply.text()

            # Verify wire translation sent system, assistant tool_calls, and role='tool' result on turn 2
            assert len(server.received) == 2
            second_msgs = server.received[1]["messages"]
            assert second_msgs[0]["role"] == "system"
            assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in second_msgs)
            assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_status_1" for m in second_msgs)
        finally:
            sess.close()
    finally:
        server.close()


@pytest.mark.asyncio
async def test_failover_messages_client_routes_to_local_fallback_on_uplink_loss_and_recovers() -> None:
    clock = [1000.0]
    primary_up = [False]

    class FlakyCloudClient:
        async def create(self, request: dict[str, Any]) -> Reply:
            if not primary_up[0]:
                raise ApiError("connection", "cellular uplink unreachable")
            return Reply(
                content=[{"type": "text", "text": "cloud primary reply"}],
                stop_reason="end_turn",
                model=str(request.get("model", "cloud")),
            )

    class LocalEdgeClient:
        async def create(self, request: dict[str, Any]) -> Reply:  # noqa: ARG002
            return Reply(
                content=[{"type": "text", "text": "local vllm edge reply"}],
                stop_reason="end_turn",
                model="local-qwen-edge",
            )

    failover = FailoverMessagesClient(
        primary=FlakyCloudClient(),
        fallback=LocalEdgeClient(),
        fallback_model="local-qwen-edge",
        cooldown_s=30.0,
        clock=lambda: clock[0],
    )

    # 1. Uplink down -> seamlessly fails over to local edge model
    rep1 = await failover.create({"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "status"}]})
    assert rep1.text() == "local vllm edge reply"
    assert failover.failover_count == 1

    # 2. During cooldown (t=1010), stays on local edge without waiting on dead uplink timeouts
    primary_up[0] = True
    clock[0] = 1010.0
    rep2 = await failover.create({"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "status"}]})
    assert rep2.text() == "local vllm edge reply"

    # 3. After cooldown (t=1035), probes primary and restores cloud inference automatically
    clock[0] = 1035.0
    rep3 = await failover.create({"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "status"}]})
    assert rep3.text() == "cloud primary reply"


def test_create_messages_client_factory_supports_local_and_openai_compat(monkeypatch) -> None:
    monkeypatch.setenv("CAP_LLM_PROVIDER", "local")
    monkeypatch.setenv("CAP_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    client = create_messages_client(wrap_own_loop=False)
    assert isinstance(client, OpenAICompatibleMessagesClient)
