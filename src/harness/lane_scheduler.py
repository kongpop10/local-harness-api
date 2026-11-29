import asyncio
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

import httpx

from harness.config import Settings

T = TypeVar("T")


class LanePriority(StrEnum):
    INTERACTIVE = "interactive"
    AGENT_BURST = "agent"


class UpstreamBusyError(RuntimeError):
    """Raised when upstream Ignis rejects a request due to full lanes (HTTP 503 or engine_full)."""


@dataclass(slots=True)
class UpstreamModelInfo:
    model_id: str
    decode_lanes: int = 2
    max_model_len: int = 262_144
    fetched_at: float = 0.0


class LaneScheduler:
    """Dynamic N-lane scheduler coordinating foreground requests and idle-lane helper bursts.

    Invariants:
    - Each active client request holds at most one foreground lane during an upstream LLM call
      and releases it immediately during local sandbox, retrieval, or Jev overflow I/O.
    - Helper bursts (class="agent") may occupy a free lane ONLY when active_requests <= 1.
    - Lane count and active model ID auto-sync from Ignis GET /v1/models unless pinned in Settings.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pinned_lanes = settings.max_upstream_lanes if settings.max_upstream_lanes > 0 else None
        self._max_lanes = self._pinned_lanes or 2
        self._active_lanes = 0
        self._active_requests = 0
        self._cond = asyncio.Condition()
        self._model_info = UpstreamModelInfo(
            model_id=settings.upstream_model,
            decode_lanes=self._max_lanes,
            max_model_len=262_144,
            fetched_at=0.0,
        )

    @property
    def max_lanes(self) -> int:
        return self._max_lanes

    @property
    def active_lanes(self) -> int:
        return self._active_lanes

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def lanes_saturated(self) -> bool:
        return self._active_lanes >= self._max_lanes

    @property
    def model_info(self) -> UpstreamModelInfo:
        return self._model_info

    async def set_max_lanes(self, lanes: int) -> None:
        lanes = max(1, lanes)
        async with self._cond:
            self._max_lanes = lanes
            self._cond.notify_all()

    @asynccontextmanager
    async def track_request(self) -> AsyncIterator[None]:
        async with self._cond:
            self._active_requests += 1
        try:
            yield
        finally:
            async with self._cond:
                self._active_requests = max(0, self._active_requests - 1)
                self._cond.notify_all()

    @asynccontextmanager
    async def acquire(
        self, priority: LanePriority = LanePriority.INTERACTIVE
    ) -> AsyncIterator[str]:
        async with self._cond:
            if priority == LanePriority.AGENT_BURST:
                await self._cond.wait_for(
                    lambda: self._active_lanes < self._max_lanes and self._active_requests <= 1
                )
            else:
                await self._cond.wait_for(lambda: self._active_lanes < self._max_lanes)
            self._active_lanes += 1
        try:
            yield priority.value
        finally:
            async with self._cond:
                self._active_lanes = max(0, self._active_lanes - 1)
                self._cond.notify_all()

    @asynccontextmanager
    async def try_acquire_burst(self) -> AsyncIterator[bool]:
        """Non-blocking attempt to acquire an idle lane for a helper task (class='agent').

        Only succeeds when at most one client request is active and a spare lane is open.
        """
        acquired = False
        async with self._cond:
            if self._active_requests <= 1 and self._active_lanes < self._max_lanes:
                self._active_lanes += 1
                acquired = True
        try:
            yield acquired
        finally:
            if acquired:
                async with self._cond:
                    self._active_lanes = max(0, self._active_lanes - 1)
                    self._cond.notify_all()

    def recommended_context_budget(self) -> int:
        """Soft working-context cap to keep concurrent requests inside shared VRAM KV pool."""
        full = self._model_info.max_model_len
        if self._active_requests >= 2:
            return min(128_000, full // 2)
        return full

    async def resolve_upstream_model(
        self, client: httpx.AsyncClient, *, force: bool = False
    ) -> UpstreamModelInfo:
        """Auto-discover active model ID, decode_lanes, and max_model_len from Ignis /v1/models."""
        now = time.monotonic()
        ttl = self._settings.upstream_model_cache_ttl_sec
        if (
            not force
            and self._model_info.fetched_at > 0
            and (now - self._model_info.fetched_at) < ttl
        ):
            return self._model_info

        url = f"{self._settings.upstream_base_url.rstrip('/')}/models"
        try:
            resp = await client.get(url, timeout=5.0)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return self._model_info

        entries = payload.get("data") or []
        chosen = next((e for e in entries if e.get("active")), None) or (
            entries[0] if entries else None
        )
        if not chosen:
            return self._model_info

        discovered_id = str(chosen.get("id") or "")
        discovered_lanes = int(chosen.get("decode_lanes") or self._max_lanes)
        discovered_ctx = int(
            chosen.get("max_model_len")
            or chosen.get("context_length")
            or chosen.get("max_context_length")
            or self._model_info.max_model_len
        )

        effective_id = self._settings.upstream_model or discovered_id
        effective_lanes = self._pinned_lanes or max(1, discovered_lanes)

        self._model_info = UpstreamModelInfo(
            model_id=effective_id,
            decode_lanes=effective_lanes,
            max_model_len=discovered_ctx,
            fetched_at=now,
        )
        if effective_lanes != self._max_lanes:
            await self.set_max_lanes(effective_lanes)
        return self._model_info

    async def run_with_503_retry(
        self,
        op: Callable[[], Awaitable[T]],
        *,
        max_wait_sec: float = 60.0,
        base_delay: float = 0.4,
        max_delay: float = 3.0,
        on_retry: Callable[[int, float], Awaitable[None]] | None = None,
    ) -> T:
        """Execute an upstream call with jittered exponential backoff on UpstreamBusyError."""
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                return await op()
            except UpstreamBusyError:
                attempt += 1
                elapsed = time.monotonic() - started
                if elapsed >= max_wait_sec:
                    raise
                delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                delay = delay * random.uniform(0.8, 1.2)
                delay = min(delay, max(0.0, max_wait_sec - elapsed))
                if on_retry is not None:
                    await on_retry(attempt, delay)
                await asyncio.sleep(delay)
