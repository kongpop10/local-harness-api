import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from harness.config import Settings
from harness.lane_scheduler import LanePriority, LaneScheduler, UpstreamBusyError

OPEN_THINK = "<think>"
CLOSE_THINK = "</think>"


@dataclass(slots=True)
class NormalizedDelta:
    reasoning: str | None = None
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


class ReasoningNormalizer:
    """Normalizes native reasoning_content, legacy reasoning, and split <think> tags to str.

    Guarantees outbound reasoning deltas are always plain strings (never JSON objects/lists).
    """

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""

    @staticmethod
    def _coerce_str(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False)

    def feed_chunk(self, chunk: dict[str, Any]) -> NormalizedDelta:
        usage = chunk.get("usage")
        choices = chunk.get("choices") or []
        if not choices:
            return NormalizedDelta(usage=usage)

        choice = choices[0]
        delta = choice.get("delta") or {}
        finish_reason = choice.get("finish_reason")
        tool_calls = delta.get("tool_calls")

        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        raw_reasoning = delta.get("reasoning_content")
        if raw_reasoning is None:
            raw_reasoning = delta.get("reasoning")
        if raw_reasoning is not None:
            text = self._coerce_str(raw_reasoning)
            if text:
                reasoning_parts.append(text)

        raw_content = delta.get("content")
        if raw_content is not None:
            r_inline, c_inline = self._parse_inline_think(self._coerce_str(raw_content))
            if r_inline:
                reasoning_parts.append(r_inline)
            if c_inline:
                content_parts.append(c_inline)

        if finish_reason is not None and self._pending:
            if self._in_think:
                reasoning_parts.append(self._pending)
            else:
                content_parts.append(self._pending)
            self._pending = ""

        return NormalizedDelta(
            reasoning="".join(reasoning_parts) or None,
            content="".join(content_parts) or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )

    def _parse_inline_think(self, text: str) -> tuple[str, str]:
        buf = self._pending + text
        self._pending = ""
        r_out: list[str] = []
        c_out: list[str] = []

        while buf:
            target = CLOSE_THINK if self._in_think else OPEN_THINK
            idx = buf.find(target)
            if idx != -1:
                segment = buf[:idx]
                if segment:
                    (r_out if self._in_think else c_out).append(segment)
                buf = buf[idx + len(target) :]
                self._in_think = not self._in_think
                continue

            # Hold back any suffix that could be a split prefix of <think> or </think>
            hold = self._partial_tag_suffix(buf, target)
            emit = buf[: len(buf) - hold] if hold else buf
            if emit:
                (r_out if self._in_think else c_out).append(emit)
            self._pending = buf[len(buf) - hold :] if hold else ""
            break

        return "".join(r_out), "".join(c_out)

    @staticmethod
    def _partial_tag_suffix(buf: str, tag: str) -> int:
        max_len = min(len(buf), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if buf.endswith(tag[:length]):
                return length
        return 0


@dataclass(slots=True)
class ChatCompletionResult:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""


def strip_unsupported_ignis_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip fields Ignis v0.9.6 rejects with 400 (notably response_format: json_schema)."""
    clean = dict(payload)
    rf = clean.get("response_format")
    if isinstance(rf, dict) and rf.get("type") not in (None, "text"):
        clean.pop("response_format", None)
    return clean


def sanitize_messages_for_critic(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip any prior reasoning_content / reasoning fields for fresh-context critic calls."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        copy = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
        cleaned.append(copy)
    return cleaned


class IgnisClient:
    """Async streaming/non-streaming Ignis upstream client integrated with LaneScheduler."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient,
        lane_scheduler: LaneScheduler,
    ) -> None:
        self._settings = settings
        self._client = client
        self._lanes = lane_scheduler

    async def resolve_model(self, requested_model: str | None = None) -> str:
        if requested_model and not requested_model.startswith("local:"):
            return requested_model
        info = await self._lanes.resolve_upstream_model(self._client)
        return info.model_id or self._settings.upstream_model or "default"

    async def stream_chat(
        self,
        payload: dict[str, Any],
        *,
        priority: LanePriority = LanePriority.INTERACTIVE,
        preserve_thinking: bool = True,
        on_retry: Callable[[int, float], Awaitable[None]] | None = None,
    ) -> AsyncIterator[NormalizedDelta]:
        """Stream normalized deltas from Ignis /v1/chat/completions with 503 retry + lane guard."""
        model = await self.resolve_model(payload.get("model"))
        req_body = strip_unsupported_ignis_fields(payload)
        req_body["model"] = model
        req_body["stream"] = True
        req_body["preserve_thinking"] = preserve_thinking
        if not preserve_thinking and "messages" in req_body:
            req_body["messages"] = sanitize_messages_for_critic(req_body["messages"])
        req_body.setdefault("stream_options", {"include_usage": True})

        url = f"{self._settings.upstream_base_url.rstrip('/')}/chat/completions"

        # Acquire lane and open stream with 503 backoff retry; hold lane only while stream is open.
        # Yielding inside `async with` guarantees lane release on completion or client disconnect.
        async def _open_stream(lane_class: str) -> httpx.Response:
            req_body["class"] = lane_class
            req = self._client.build_request("POST", url, json=req_body, timeout=None)
            resp = await self._client.send(req, stream=True)
            if resp.status_code == 503:
                await resp.aclose()
                raise UpstreamBusyError("Ignis /v1/chat/completions returned 503")
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                await resp.aclose()
                raise httpx.HTTPStatusError(
                    f"Ignis HTTP {resp.status_code}: {body[:400]}",
                    request=req,
                    response=resp,
                )
            return resp

        async with self._lanes.acquire(priority) as lane_class:
            resp = await self._lanes.run_with_503_retry(
                lambda: _open_stream(lane_class), on_retry=on_retry
            )
            normalizer = ReasoningNormalizer()
            try:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if "error" in chunk:
                        err = chunk["error"]
                        raise RuntimeError(
                            f"Upstream stream error ({err.get('code')}): {err.get('message')}"
                        )
                    yield normalizer.feed_chunk(chunk)
            finally:
                await resp.aclose()

    async def complete_chat(
        self,
        payload: dict[str, Any],
        *,
        priority: LanePriority = LanePriority.INTERACTIVE,
        preserve_thinking: bool = True,
        on_retry: Callable[[int, float], Awaitable[None]] | None = None,
    ) -> ChatCompletionResult:
        """Non-streaming completion returning normalized content, reasoning, and tool calls."""
        model = await self.resolve_model(payload.get("model"))
        req_body = strip_unsupported_ignis_fields(payload)
        req_body["model"] = model
        req_body["stream"] = False
        req_body["preserve_thinking"] = preserve_thinking
        if not preserve_thinking and "messages" in req_body:
            req_body["messages"] = sanitize_messages_for_critic(req_body["messages"])

        url = f"{self._settings.upstream_base_url.rstrip('/')}/chat/completions"

        async def _call(lane_class: str) -> dict[str, Any]:
            req_body["class"] = lane_class
            resp = await self._client.post(url, json=req_body, timeout=180.0)
            if resp.status_code == 503:
                raise UpstreamBusyError("Ignis /v1/chat/completions returned 503")
            resp.raise_for_status()
            return resp.json()

        async with self._lanes.acquire(priority) as lane_class:
            body = await self._lanes.run_with_503_retry(
                lambda: _call(lane_class), on_retry=on_retry
            )

        choices = body.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        finish_reason = choices[0].get("finish_reason") if choices else None

        norm = ReasoningNormalizer()
        delta = norm.feed_chunk(
            {
                "choices": [
                    {
                        "delta": {
                            "reasoning_content": msg.get("reasoning_content"),
                            "reasoning": msg.get("reasoning"),
                            "content": msg.get("content"),
                            "tool_calls": msg.get("tool_calls"),
                        },
                        "finish_reason": finish_reason or "stop",
                    }
                ],
                "usage": body.get("usage"),
            }
        )
        return ChatCompletionResult(
            content=delta.content or "",
            reasoning_content=delta.reasoning or "",
            tool_calls=delta.tool_calls or [],
            finish_reason=finish_reason,
            usage=body.get("usage") or {},
            model=str(body.get("model") or model),
        )
