# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""The harness's Messages client: one request (assemble.py's) streamed, the reply kept as the SDK gave its blocks
(thinking and redacted_thinking with their signatures: they go back unchanged), its stop_reason and stop_details,
its usage in full (cache reads and writes, the writes by their time to live), the request's id and latency; the
failures sorted for the harness (wait and ask again, compact, ask the operator, stop).

Streaming always: the SDK refuses a non-streamed request whose max_tokens may outlast its HTTP timeout, and the harness
sends the model's own output limit.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


def _block_to_raw(block: Any) -> dict[str, Any]:
    """A reply's block as the API gave it, to go back unchanged (thinking's signature, redacted_thinking's data)."""
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        return dump(mode="json", exclude_none=True)
    return dict(block)


def _usage_of(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    usage = {
        "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
        "cache_read_input_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
        "cache_creation_input_tokens": int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    }
    split = getattr(u, "cache_creation", None)              # the writes by their time to live (5 min, 1 h)
    if split is not None:
        usage["cache_creation_5m_input_tokens"] = int(getattr(split, "ephemeral_5m_input_tokens", 0) or 0)
        usage["cache_creation_1h_input_tokens"] = int(getattr(split, "ephemeral_1h_input_tokens", 0) or 0)
    return usage


@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str | None
    stop_details: dict[str, Any] | None = None
    usage: dict[str, int] = field(default_factory=dict)
    request_id: str | None = None
    latency_s: float = 0.0
    model: str = ""

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]

    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")


class ApiError(Exception):
    """kind: rate_limited | overloaded | server | timeout | connection (wait and ask again) - context_window (compact
    and ask again) - bad_request | auth | permission | not_found (a fault: stop the round, tell the operator)."""

    RETRY = frozenset({"rate_limited", "overloaded", "server", "timeout", "connection"})

    def __init__(self, kind: str, message: str, *, status: int | None = None, retry_after_s: float | None = None,
                 request_id: str | None = None) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind, self.status, self.retry_after_s, self.request_id = kind, status, retry_after_s, request_id

    @property
    def retryable(self) -> bool:
        return self.kind in self.RETRY


class MessagesClient(Protocol):
    async def create(self, request: dict[str, Any]) -> Reply: ...


def classify(exc: Exception) -> ApiError:
    """The SDK's failure as the harness's (by its status and its message: the SDK's classes differ by version)."""
    status = getattr(exc, "status_code", None)
    msg = str(exc)
    retry_after = None
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            retry_after = float(headers.get("retry-after")) if headers.get("retry-after") else None
        except (TypeError, ValueError):
            retry_after = None
    rid = getattr(exc, "request_id", None)
    name = type(exc).__name__
    low = msg.lower()
    if status == 429:
        kind = "rate_limited"
    elif status == 529 or "overloaded" in low:
        kind = "overloaded"
    elif status is not None and status >= 500:
        kind = "server"
    elif "timeout" in name.lower() or "timed out" in low:
        kind = "timeout"
    elif "connection" in name.lower():
        kind = "connection"
    elif status in (400, 413) and ("context" in low or "too long" in low or "prompt is too long" in low):
        kind = "context_window"
    elif status == 401:
        kind = "auth"
    elif status == 403:
        kind = "permission"
    elif status == 404:
        kind = "not_found"
    elif status in (400, 413, 422):
        kind = "bad_request"
    else:
        kind = "other"
    return ApiError(kind, msg[:2000], status=status, retry_after_s=retry_after, request_id=rid)


SDK_FIELDS = frozenset({"model", "max_tokens", "messages", "system", "tools", "tool_choice", "metadata",
                        "stop_sequences", "thinking", "service_tier", "temperature", "top_p", "top_k", "betas",
                        "extra_body", "extra_headers", "timeout"})


class AnthropicMessagesClient:
    """anthropic.AsyncAnthropic, streamed (the SDK's own retries: max_retries; the harness waits longer itself)."""

    def __init__(self, *, api_key: str | None = None, max_retries: int = 3, timeout_s: float = 900.0) -> None:
        from anthropic import AsyncAnthropic

        kwargs: dict[str, Any] = {"max_retries": max_retries, "timeout": timeout_s}
        if api_key:
            kwargs["api_key"] = api_key
        self._client = AsyncAnthropic(**kwargs)

    async def create(self, request: dict[str, Any]) -> Reply:
        req = dict(request)
        betas = req.pop("betas", None)
        api = self._client.beta.messages if betas else self._client.messages
        if betas:
            req["betas"] = list(betas)
        # fields the installed SDK's types do not know (the API does: output_config's effort ...) go as extra_body
        extra = {k: req.pop(k) for k in list(req) if k not in SDK_FIELDS}
        if extra:
            req["extra_body"] = {**req.get("extra_body", {}), **extra}
        t0 = time.monotonic()
        try:
            async with api.stream(**req) as stream:
                msg = await stream.get_final_message()
        except Exception as exc:  # noqa: BLE001 - every failure sorted for the harness
            raise classify(exc) from exc
        details = getattr(msg, "stop_details", None)
        if details is not None and not isinstance(details, dict):
            details = _block_to_raw(details)
        return Reply(content=[_block_to_raw(b) for b in msg.content], stop_reason=msg.stop_reason,
                     stop_details=details, usage=_usage_of(msg), request_id=getattr(msg, "_request_id", None),
                     latency_s=time.monotonic() - t0, model=getattr(msg, "model", "") or req.get("model", ""))


# The process's loop for OwnLoopClient's requests: on a daemon thread of this name, made the first time it is wanted.
OWN_LOOP_THREAD = "model_client_loop"
_own: asyncio.AbstractEventLoop | None = None
_own_lock = threading.Lock()


def own_loop() -> asyncio.AbstractEventLoop:
    """The event loop OwnLoopClient's requests run on (one for the process, its thread a daemon)."""
    global _own
    with _own_lock:
        if _own is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name=OWN_LOOP_THREAD, daemon=True).start()
            _own = loop
        return _own


class OwnLoopClient:
    """A client whose requests are streamed on an event loop of their own thread (own_loop). The SDK reads every
    streamed event in Python - it builds the message from each delta and parses a tool's input again from its partial
    JSON as it grows - so streaming on the caller's loop can stall time-critical periodic work (such as lease renewal).
    The caller's loop only awaits the reply; cancelling the caller cancels the request on its own loop."""

    def __init__(self, inner: MessagesClient) -> None:
        self.inner = inner

    async def create(self, request: dict[str, Any]) -> Reply:
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.inner.create(request), own_loop()))
