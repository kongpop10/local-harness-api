import asyncio

import httpx
import pytest
import respx

from harness.config import Settings
from harness.lane_scheduler import LanePriority, LaneScheduler, UpstreamBusyError


async def test_two_concurrent_requests_share_two_lanes_and_queue_third() -> None:
    sched = LaneScheduler(Settings(max_upstream_lanes=2))
    events: list[str] = []
    hold = asyncio.Event()

    async def worker(idx: int) -> None:
        async with sched.track_request(), sched.acquire(LanePriority.INTERACTIVE) as lane_cls:
            assert lane_cls == "interactive"
            events.append(f"start-{idx}")
            if idx in (1, 2):
                await hold.wait()
            events.append(f"end-{idx}")

    t1 = asyncio.create_task(worker(1))
    t2 = asyncio.create_task(worker(2))
    await asyncio.sleep(0.02)
    assert sched.active_lanes == 2
    assert sched.lanes_saturated is True
    assert sched.recommended_context_budget() <= 128_000

    t3 = asyncio.create_task(worker(3))
    await asyncio.sleep(0.02)
    assert "start-3" not in events  # 3rd caller waits cleanly

    hold.set()
    await asyncio.gather(t1, t2, t3)
    assert "start-3" in events
    assert sched.active_lanes == 0
    assert sched.active_requests == 0


async def test_idle_burst_allowed_only_when_single_request_active() -> None:
    sched = LaneScheduler(Settings(max_upstream_lanes=2))

    # Single active request holding 1 lane -> helper can burst onto lane 2
    async with sched.track_request(), sched.acquire(LanePriority.INTERACTIVE):
        async with sched.try_acquire_burst() as got_burst:
            assert got_burst is True
            assert sched.active_lanes == 2
        assert sched.active_lanes == 1

    # Two active requests (even if only 1 lane busy right now) -> burst suppressed
    async with (
        sched.track_request(),
        sched.track_request(),
        sched.acquire(LanePriority.INTERACTIVE),
        sched.try_acquire_burst() as got_burst,
    ):
        assert got_burst is False
        assert sched.active_lanes == 1


@respx.mock
async def test_auto_discovers_future_model_and_lanes_from_ignis() -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "future-model-70b-ignis",
                        "active": True,
                        "decode_lanes": 4,
                        "max_model_len": 524_288,
                    }
                ],
            },
        )
    )
    sched = LaneScheduler(Settings(upstream_model="", max_upstream_lanes=0))
    async with httpx.AsyncClient() as client:
        info = await sched.resolve_upstream_model(client)
    assert info.model_id == "future-model-70b-ignis"
    assert info.decode_lanes == 4
    assert sched.max_lanes == 4
    assert info.max_model_len == 524_288


async def test_503_retry_recovers_with_callback() -> None:
    sched = LaneScheduler(Settings(max_upstream_lanes=2))
    attempts = 0
    retries: list[int] = []

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise UpstreamBusyError("busy")
        return "ok"

    async def on_retry(attempt: int, _delay: float) -> None:
        retries.append(attempt)

    out = await sched.run_with_503_retry(
        flaky, max_wait_sec=2.0, base_delay=0.01, max_delay=0.02, on_retry=on_retry
    )
    assert out == "ok"
    assert retries == [1, 2]

    with pytest.raises(UpstreamBusyError):
        await sched.run_with_503_retry(
            lambda: (_ for _ in ()).throw(UpstreamBusyError("always")),
            max_wait_sec=0.02,
            base_delay=0.01,
            max_delay=0.01,
        )
