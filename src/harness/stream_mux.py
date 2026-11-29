import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

ReasoningMode = Literal["hybrid", "telemetry_only", "verbose"]


class StreamMux:
    """3-layer OpenAI SSE multiplexer with strict delta.content verification barrier.

    - Layer 1: Deterministic stage telemetry lines in delta.reasoning_content.
    - Layer 2: Throttled sentence-buffered solver reasoning in hybrid mode (full in verbose).
    - Layer 3: Silent `: keep-alive` comments every 3s + visible elapsed notice after 10s.
    - Content Barrier: Zero bytes may reach delta.content until open_barrier() is called.
    """

    def __init__(
        self,
        *,
        model: str,
        mode: ReasoningMode = "hybrid",
        barrier_open: bool = False,
        keepalive_sec: float = 3.0,
        wait_notice_sec: float = 10.0,
        cot_throttle_sec: float = 0.4,
        cot_max_chars: int = 240,
    ) -> None:
        self.completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        self.created = int(time.time())
        self.model = model
        self.mode = mode
        self._barrier_open = barrier_open
        self._keepalive_sec = keepalive_sec
        self._wait_notice_sec = wait_notice_sec
        self._cot_throttle_sec = cot_throttle_sec
        self._cot_max_chars = cot_max_chars

        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._reasoning_accum: list[str] = []
        self._content_accum: list[str] = []
        self._tool_calls_accum: dict[int, dict[str, Any]] = {}
        self._cot_buf = ""
        self._last_cot_flush = 0.0
        self._last_activity = time.monotonic()
        self._wait_label: str | None = None
        self._wait_started: float | None = None
        self._wait_notified = False
        self._finished = False
        self._finish_reason = "stop"
        self._usage: dict[str, Any] | None = None
        self._sent_role = False

    @property
    def barrier_open(self) -> bool:
        return self._barrier_open

    def open_barrier(self) -> None:
        self._flush_cot(force=True)
        self._barrier_open = True

    def set_waiting(self, label: str | None) -> None:
        self._wait_label = label
        self._wait_started = time.monotonic() if label else None
        self._wait_notified = False

    def _chunk_sse(
        self,
        delta: dict[str, Any],
        *,
        finish_reason: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> str:
        if not self._sent_role and delta:
            delta = {"role": "assistant", **delta}
            self._sent_role = True
        frame: dict[str, Any] = {
            "id": self.completion_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            frame["usage"] = usage
        return f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"

    def _emit_reasoning_raw(self, text: str) -> None:
        if not text:
            return
        if not isinstance(text, str):
            raise TypeError("delta.reasoning_content must always be a plain string")
        self._reasoning_accum.append(text)
        self._last_activity = time.monotonic()
        self._queue.put_nowait(self._chunk_sse({"reasoning_content": text}))

    def emit_telemetry(self, stage: str, message: str) -> None:
        """Layer 1: crisp single-line stage milestone."""
        self._flush_cot(force=True)
        self._emit_reasoning_raw(f"[{stage}] {message}\n")

    def emit_solver_reasoning(self, text: str) -> None:
        """Layer 2: relay solver CoT per active reasoning mode."""
        if not text or self.mode == "telemetry_only":
            return
        if self.mode == "verbose":
            self._emit_reasoning_raw(text)
            return
        # Hybrid mode: sentence-buffered & throttled
        self._cot_buf += text
        self._flush_cot(force=False)

    def _flush_cot(self, *, force: bool) -> None:
        if not self._cot_buf:
            return
        now = time.monotonic()
        has_boundary = any(sep in self._cot_buf for sep in (".\n", ". ", "\n"))
        over_limit = len(self._cot_buf) >= self._cot_max_chars
        throttle_ready = (now - self._last_cot_flush) >= self._cot_throttle_sec

        if force or (throttle_ready and (has_boundary or over_limit)):
            out = self._cot_buf
            if not force and len(out) > self._cot_max_chars:
                cut = out.rfind(" ", 0, self._cot_max_chars)
                if cut <= 0:
                    cut = self._cot_max_chars
                self._cot_buf = out[cut:].lstrip()
                out = out[:cut] + "\n"
            else:
                self._cot_buf = ""
            self._last_cot_flush = now
            self._emit_reasoning_raw(out)

    def emit_debug(self, label: str, detail: str) -> None:
        """Verbose-only trace emission (local:auto+debug)."""
        if self.mode == "verbose" and detail:
            self._emit_reasoning_raw(f"[{label}] {detail}\n")

    def emit_content(self, text: str) -> None:
        """Emit verified output bytes into delta.content (enforces strict content barrier)."""
        if not self._barrier_open:
            raise RuntimeError("Content barrier violation: emit_content called before barrier open")
        if not text:
            return
        self._content_accum.append(text)
        self._last_activity = time.monotonic()
        self._queue.put_nowait(self._chunk_sse({"content": text}))

    def emit_tool_calls(self, tool_calls: list[dict[str, Any]]) -> None:
        """Forward OpenAI tool_call deltas transparently (requires barrier open)."""
        if not self._barrier_open:
            raise RuntimeError(
                "Content barrier violation: emit_tool_calls called before barrier open"
            )
        if not tool_calls:
            return
        for pos, tc in enumerate(tool_calls):
            idx = int(tc.get("index", pos))
            entry = self._tool_calls_accum.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                entry["id"] = str(tc["id"])
            if tc.get("type"):
                entry["type"] = str(tc["type"])
            fn = tc.get("function")
            if isinstance(fn, dict):
                if fn.get("name"):
                    entry["function"]["name"] += str(fn["name"])
                if fn.get("arguments") is not None:
                    entry["function"]["arguments"] += str(fn["arguments"])
        self._last_activity = time.monotonic()
        self._queue.put_nowait(self._chunk_sse({"tool_calls": tool_calls}))

    def finish(
        self,
        *,
        finish_reason: str = "stop",
        usage: dict[str, Any] | None = None,
    ) -> None:
        if self._finished:
            return
        self._flush_cot(force=True)
        self._finished = True
        self._finish_reason = finish_reason
        self._usage = usage
        self._queue.put_nowait(self._chunk_sse({}, finish_reason=finish_reason, usage=usage))
        self._queue.put_nowait("data: [DONE]\n\n")
        self._queue.put_nowait(None)

    def fail(self, message: str, *, code: str = "harness_error") -> None:
        if self._finished:
            return
        self._flush_cot(force=True)
        self._finished = True
        err_frame = {"error": {"message": message, "type": "server_error", "code": code}}
        self._queue.put_nowait(f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n")
        self._queue.put_nowait("data: [DONE]\n\n")
        self._queue.put_nowait(None)

    async def iter_sse(self) -> AsyncIterator[str]:
        """Yield SSE frames while injecting Layer 3 keep-alives & 10s wait notices."""
        while True:
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=self._keepalive_sec)
            except TimeoutError:
                if self._finished:
                    break
                now = time.monotonic()
                if (
                    self._wait_label
                    and self._wait_started is not None
                    and not self._wait_notified
                    and (now - self._wait_started) >= self._wait_notice_sec
                ):
                    self._wait_notified = True
                    elapsed = int(now - self._wait_started)
                    yield self._chunk_sse(
                        {"reasoning_content": f"[Waiting] {self._wait_label} ({elapsed}s)...\n"}
                    )
                else:
                    yield ": keep-alive\n\n"
                continue

            if item is None:
                break
            yield item

    def to_completion_dict(self) -> dict[str, Any]:
        """Build a standard non-streaming OpenAI chat.completion JSON response."""
        self._flush_cot(force=True)
        content_text = "".join(self._content_accum)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content_text if (content_text or not self._tool_calls_accum) else None,
        }
        if self._tool_calls_accum:
            message["tool_calls"] = [
                self._tool_calls_accum[idx] for idx in sorted(self._tool_calls_accum)
            ]
        reasoning = "".join(self._reasoning_accum)
        if reasoning:
            message["reasoning_content"] = reasoning
        resp: dict[str, Any] = {
            "id": self.completion_id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": self._finish_reason,
                }
            ],
        }
        if self._usage is not None:
            resp["usage"] = self._usage
        return resp
