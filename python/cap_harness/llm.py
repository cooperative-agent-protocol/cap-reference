# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral MessagesClient interfaces and offline-resilient failover for ``cap_harness`` (ADR-013).

Supports:
1. ``AnthropicMessagesClient``: streamed Anthropic Messages API preserving ``thinking`` / ``redacted_thinking`` blocks
   and 5m/1h prompt-cache usage metrics.
2. ``OpenAICompatibleMessagesClient``: zero-extra-dependency HTTP client speaking the OpenAI ``/v1/chat/completions``
   JSON wire format (compatible with OpenAI, Google Gemini OpenAI-compat endpoint, and local on-premise / on-board
   ``vLLM``, ``Ollama``, and ``llama.cpp`` inference servers), bidirectionally translating ``cap_harness`` system
   blocks, ``tool_use``, and ``tool_result`` entries.
3. ``FailoverMessagesClient``: automatic failover from a primary cloud client to an edge/local fallback client upon
   uplink loss, timeout, rate limiting, or server overload, with cooldown-based recovery probing.
4. ``OwnLoopClient``: isolates streaming JSON assembly onto a dedicated background event loop so Python stream parsing
   never stalls time-critical control or authority lease loops on the caller's event loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)


def _block_to_raw(block: Any) -> dict[str, Any]:
    """Convert an SDK content block into a plain JSON-serializable dict, preserving thinking signatures verbatim."""
    if isinstance(block, dict):
        return dict(block)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        raw = dump(mode="json", exclude_none=True)
        if isinstance(raw, dict):
            return raw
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
    split = getattr(u, "cache_creation", None)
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
        return "".join(str(b.get("text", "")) for b in self.content if b.get("type") == "text")


class ApiError(Exception):
    """Normalized provider failure classification for ``cap_harness`` retry, compaction, and failover policies."""

    RETRY = frozenset({"rate_limited", "overloaded", "server", "timeout", "connection"})

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        status: int | None = None,
        retry_after_s: float | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.status = status
        self.retry_after_s = retry_after_s
        self.request_id = request_id

    @property
    def retryable(self) -> bool:
        return self.kind in self.RETRY


class MessagesClient(Protocol):
    async def create(self, request: dict[str, Any]) -> Reply: ...


def classify(exc: Exception) -> ApiError:
    """Classify an SDK or HTTP exception into a normalized ``ApiError``."""
    if isinstance(exc, ApiError):
        return exc
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if not isinstance(status, int):
        status = None
    msg = str(exc)
    retry_after: float | None = None
    headers = getattr(getattr(exc, "response", None), "headers", None) or getattr(exc, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        try:
            ra = headers.get("retry-after")
            retry_after = float(ra) if ra else None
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
    elif "connection" in name.lower() or "urlerror" in name.lower() or "unreachable" in low or "refused" in low:
        kind = "connection"
    elif status in (400, 413) and ("context" in low or "too long" in low or "maximum context" in low):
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


SDK_FIELDS = frozenset({
    "model", "max_tokens", "messages", "system", "tools", "tool_choice", "metadata",
    "stop_sequences", "thinking", "service_tier", "temperature", "top_p", "top_k", "betas",
    "extra_body", "extra_headers", "timeout",
})


class AnthropicMessagesClient:
    """Streamed ``anthropic.AsyncAnthropic`` client implementing ``MessagesClient``."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        timeout_s: float = 900.0,
    ) -> None:
        from anthropic import AsyncAnthropic

        kwargs: dict[str, Any] = {"max_retries": max_retries, "timeout": timeout_s}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)

    async def create(self, request: dict[str, Any]) -> Reply:
        req = dict(request)
        betas = req.pop("betas", None)
        api = self._client.beta.messages if betas else self._client.messages
        if betas:
            req["betas"] = list(betas)
        extra = {k: req.pop(k) for k in list(req) if k not in SDK_FIELDS}
        if extra:
            req["extra_body"] = {**req.get("extra_body", {}), **extra}
        t0 = time.monotonic()
        try:
            async with api.stream(**req) as stream:
                msg = await stream.get_final_message()
        except Exception as exc:  # noqa: BLE001
            raise classify(exc) from exc
        details = getattr(msg, "stop_details", None)
        if details is not None and not isinstance(details, dict):
            details = _block_to_raw(details)
        return Reply(
            content=[_block_to_raw(b) for b in msg.content],
            stop_reason=msg.stop_reason,
            stop_details=details,
            usage=_usage_of(msg),
            request_id=getattr(msg, "_request_id", None),
            latency_s=time.monotonic() - t0,
            model=getattr(msg, "model", "") or str(req.get("model", "")),
        )


def _translate_to_openai_payload(request: dict[str, Any], default_model: str) -> dict[str, Any]:
    """Translate a ``cap_harness`` assembled request into an OpenAI ``/v1/chat/completions`` JSON body."""
    out_messages: list[dict[str, Any]] = []
    sys_raw = request.get("system")
    if isinstance(sys_raw, str) and sys_raw.strip():
        out_messages.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, (list, tuple)):
        parts = [str(b.get("text", "")) for b in sys_raw if isinstance(b, dict) and b.get("text")]
        if parts:
            out_messages.append({"role": "system", "content": "\n\n".join(parts)})

    for msg in request.get("messages", ()):
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            out_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, (list, tuple)):
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text" and blk.get("text"):
                    text_parts.append(str(blk["text"]))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": str(blk.get("id") or f"call_{len(tool_calls) + 1}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name") or ""),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        },
                    })
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            out_messages.append(assistant_msg)
        else:
            user_texts: list[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    if user_texts:
                        out_messages.append({"role": "user", "content": "\n".join(user_texts)})
                        user_texts.clear()
                    raw_c = blk.get("content", "")
                    text_c = raw_c if isinstance(raw_c, str) else json.dumps(raw_c, ensure_ascii=False)
                    out_messages.append({
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id") or ""),
                        "content": text_c,
                    })
                elif btype == "text" and blk.get("text"):
                    user_texts.append(str(blk["text"]))
            if user_texts:
                out_messages.append({"role": "user", "content": "\n".join(user_texts)})

    payload: dict[str, Any] = {
        "model": str(request.get("model") or default_model),
        "messages": out_messages,
    }
    if request.get("max_tokens"):
        payload["max_tokens"] = int(request["max_tokens"])
    if request.get("temperature") is not None:
        payload["temperature"] = float(request["temperature"])

    tools_raw = request.get("tools")
    if isinstance(tools_raw, (list, tuple)) and tools_raw:
        oa_tools = []
        for t in tools_raw:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            oa_tools.append({
                "type": "function",
                "function": {
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": dict(t.get("input_schema") or {"type": "object", "properties": {}}),
                },
            })
        if oa_tools:
            payload["tools"] = oa_tools
    return payload


def _translate_from_openai_response(data: dict[str, Any], latency_s: float, fallback_model: str) -> Reply:
    """Translate an OpenAI ``/v1/chat/completions`` JSON response back into a ``cap_harness.Reply``."""
    choices = data.get("choices") or []
    choice0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice0.get("message") or {}
    finish = str(choice0.get("finish_reason") or "stop")

    blocks: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})

    raw_calls = message.get("tool_calls") or []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                parsed_args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"call_{idx + 1}"),
            "name": str(fn.get("name") or ""),
            "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
        })

    has_tools = any(b.get("type") == "tool_use" for b in blocks)
    if has_tools or finish == "tool_calls":
        stop_reason = "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    elif finish == "content_filter":
        stop_reason = "refusal"
    else:
        stop_reason = "end_turn"

    raw_usage = data.get("usage") or {}
    usage = {
        "input_tokens": int(raw_usage.get("prompt_tokens", 0) or 0),
        "output_tokens": int(raw_usage.get("completion_tokens", 0) or 0),
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    return Reply(
        content=blocks or [{"type": "text", "text": ""}],
        stop_reason=stop_reason,
        usage=usage,
        request_id=str(data.get("id") or "") or None,
        latency_s=latency_s,
        model=str(data.get("model") or fallback_model),
    )


class OpenAICompatibleMessagesClient:
    """Zero-dependency HTTP client for OpenAI, Gemini OpenAI-compat, and local vLLM / Ollama / llama.cpp servers."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        default_model: str = "local-model",
        model_override: str | None = None,
        timeout_s: float = 120.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "") or "local"
        self.default_model = default_model
        self.model_override = model_override
        self.timeout_s = float(timeout_s)
        self.extra_headers = dict(extra_headers or {})

    def _post_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 - configured endpoint
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
            err = RuntimeError(f"HTTP {exc.code} from {url}: {err_body or exc.reason}")
            setattr(err, "status_code", int(exc.code))
            setattr(err, "headers", exc.headers)
            raise classify(err) from exc
        except Exception as exc:  # noqa: BLE001
            raise classify(exc) from exc

    async def create(self, request: dict[str, Any]) -> Reply:
        req = dict(request)
        if self.model_override:
            req["model"] = self.model_override
        payload = _translate_to_openai_payload(req, self.default_model)
        t0 = time.monotonic()
        data = await asyncio.to_thread(self._post_sync, payload)
        return _translate_from_openai_response(data, time.monotonic() - t0, str(payload["model"]))


class FailoverMessagesClient:
    """Automatic cloud-to-local failover wrapper for field environments with intermittent WAN connectivity."""

    def __init__(
        self,
        primary: MessagesClient,
        fallback: MessagesClient,
        *,
        fallback_model: str | None = None,
        cooldown_s: float = 60.0,
        failover_kinds: frozenset[str] = ApiError.RETRY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.fallback_model = fallback_model
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.failover_kinds = failover_kinds
        self._clock = clock
        self._primary_down_until: float = -1e9
        self.failover_count: int = 0

    async def _call_fallback(self, request: dict[str, Any]) -> Reply:
        req = dict(request)
        if self.fallback_model:
            req["model"] = self.fallback_model
        return await self.fallback.create(req)

    async def create(self, request: dict[str, Any]) -> Reply:
        now = float(self._clock())
        if now < self._primary_down_until:
            return await self._call_fallback(request)
        try:
            return await self.primary.create(request)
        except Exception as exc:  # noqa: BLE001
            err = classify(exc)
            if err.kind not in self.failover_kinds:
                raise err from exc
            self.failover_count += 1
            self._primary_down_until = float(self._clock()) + self.cooldown_s
            logger.warning(
                "[cap_harness] primary LLM failed (%s); failing over to fallback client for %.0fs",
                err,
                self.cooldown_s,
            )
            return await self._call_fallback(request)


OWN_LOOP_THREAD = "model_client_loop"
_own: asyncio.AbstractEventLoop | None = None
_own_lock = threading.Lock()


def own_loop() -> asyncio.AbstractEventLoop:
    """Return the dedicated background daemon event loop used by ``OwnLoopClient``."""
    global _own
    with _own_lock:
        if _own is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name=OWN_LOOP_THREAD, daemon=True).start()
            _own = loop
        return _own


class OwnLoopClient:
    """Execute ``inner.create`` on a dedicated background event loop so streaming I/O never stalls the caller loop."""

    def __init__(self, inner: MessagesClient) -> None:
        self.inner = inner

    async def create(self, request: dict[str, Any]) -> Reply:
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.inner.create(request), own_loop()))


def create_messages_client(
    *,
    provider: str | None = None,
    timeout_s: float = 120.0,
    wrap_own_loop: bool = True,
) -> MessagesClient:
    """Create a provider-neutral ``MessagesClient`` from explicit arguments or ``CAP_LLM_*`` environment variables.

    Supported ``CAP_LLM_PROVIDER`` values:
      - ``anthropic`` (default): ``AnthropicMessagesClient`` (with automatic ``FailoverMessagesClient`` if
        ``CAP_LLM_FALLBACK_URL`` is set).
      - ``openai`` / ``openai_compat`` / ``local``: ``OpenAICompatibleMessagesClient`` targeting ``CAP_LLM_BASE_URL``
        (defaults to ``https://api.openai.com/v1`` for ``openai`` and ``http://127.0.0.1:8000/v1`` for ``local``).
      - ``gemini``: ``OpenAICompatibleMessagesClient`` targeting Google's OpenAI-compatible Gemini endpoint.
      - ``failover``: ``AnthropicMessagesClient`` primary + local ``OpenAICompatibleMessagesClient`` fallback.
    """
    chosen = (provider or os.environ.get("CAP_LLM_PROVIDER", "anthropic")).strip().lower() or "anthropic"
    fallback_url = os.environ.get("CAP_LLM_FALLBACK_URL", "").strip()
    fallback_model = os.environ.get("CAP_LLM_FALLBACK_MODEL", "").strip() or None

    client: MessagesClient
    if chosen in ("local", "openai_compat", "openai", "gemini"):
        default_url = (
            "https://api.openai.com/v1"
            if chosen == "openai"
            else (
                "https://generativelanguage.googleapis.com/v1beta/openai"
                if chosen == "gemini"
                else "http://127.0.0.1:8000/v1"
            )
        )
        base_url = os.environ.get("CAP_LLM_BASE_URL", "").strip() or default_url
        api_key = (
            os.environ.get("CAP_LLM_API_KEY", "").strip()
            or (os.environ.get("GEMINI_API_KEY", "").strip() if chosen == "gemini" else "")
            or os.environ.get("OPENAI_API_KEY", "").strip()
            or "local"
        )
        default_model = os.environ.get("CAP_LLM_MODEL", "").strip() or "local-model"
        client = OpenAICompatibleMessagesClient(
            base_url=base_url,
            api_key=api_key,
            default_model=default_model,
            timeout_s=timeout_s,
        )
    else:
        primary = AnthropicMessagesClient(timeout_s=timeout_s)
        if chosen == "failover" or fallback_url:
            fb_client = OpenAICompatibleMessagesClient(
                base_url=fallback_url or "http://127.0.0.1:8000/v1",
                api_key=os.environ.get("CAP_LLM_FALLBACK_API_KEY", "local"),
                default_model=fallback_model or "local-model",
                model_override=fallback_model,
                timeout_s=min(timeout_s, 60.0),
            )
            client = FailoverMessagesClient(
                primary=primary,
                fallback=fb_client,
                fallback_model=fallback_model,
            )
        else:
            client = primary

    return OwnLoopClient(client) if wrap_own_loop else client
