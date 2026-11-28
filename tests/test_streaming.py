import asyncio
import json

import httpx
import pytest
import respx

from harness.app import create_app
from harness.config import Settings
from harness.stream_mux import StreamMux
from harness.upstream import ReasoningNormalizer


def test_reasoning_normalizer_handles_split_think_tags_and_plain_strings() -> None:
    norm = ReasoningNormalizer()
    stream_inputs = [
        {"choices": [{"delta": {"content": "<thi"}}]},
        {"choices": [{"delta": {"content": "nk>step 1. "}}]},
        {"choices": [{"delta": {"content": "step 2</thi"}}]},
        {"choices": [{"delta": {"content": "nk>Final answer!"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    r_acc, c_acc = [], []
    for chunk in stream_inputs:
        d = norm.feed_chunk(chunk)
        if d.reasoning is not None:
            assert isinstance(d.reasoning, str)
            r_acc.append(d.reasoning)
        if d.content is not None:
            c_acc.append(d.content)

    assert "".join(r_acc) == "step 1. step 2"
    assert "".join(c_acc) == "Final answer!"


def test_reasoning_normalizer_coerces_non_string_reasoning() -> None:
    norm = ReasoningNormalizer()
    d = norm.feed_chunk({"choices": [{"delta": {"reasoning": {"step": 1}}}]})
    assert isinstance(d.reasoning, str)
    assert "step" in d.reasoning


async def test_stream_mux_enforces_content_barrier_and_injects_keepalives() -> None:
    mux = StreamMux(
        model="local:auto",
        mode="hybrid",
        barrier_open=False,
        keepalive_sec=0.03,
        wait_notice_sec=0.05,
    )
    with pytest.raises(RuntimeError, match="Content barrier"):
        mux.emit_content("premature spoiler")

    mux.emit_telemetry("Decision Plane", "route=verified")
    mux.set_waiting("sandbox running")

    frames: list[str] = []

    async def consumer() -> None:
        async for f in mux.iter_sse():
            frames.append(f)

    async def producer() -> None:
        await asyncio.sleep(0.11)
        mux.set_waiting(None)
        mux.open_barrier()
        mux.emit_content("Verified final text.")
        mux.finish()

    await asyncio.gather(consumer(), producer())
    joined = "".join(frames)
    assert ": keep-alive" in joined
    assert "[Waiting] sandbox running" in joined
    assert "[Decision Plane] route=verified" in joined
    assert "Verified final text." in joined
    assert joined.endswith("data: [DONE]\n\n")


@respx.mock
async def test_local_raw_streaming_and_strips_json_schema() -> None:
    seen_payload: dict = {}

    def chat_handler(request: httpx.Request) -> httpx.Response:
        seen_payload.update(json.loads(request.content))
        sse = (
            'data: {"id":"1","choices":[{"index":0,"delta":{"reasoning_content":"Think..."}}]}\n\n'
            'data: {"id":"1","choices":[{"index":0,"delta":{"content":"Hello!"}}]}\n\n'
            'data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-ignis-model", "active": True, "decode_lanes": 2}]}
        )
    )
    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(side_effect=chat_handler)

    app = create_app(Settings(jev_api_token=None, jev_env_file=None, upstream_model=""))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "local:raw",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
            },
        )
    assert resp.status_code == 200
    assert "response_format" not in seen_payload
    assert seen_payload["model"] == "any-ignis-model"
    assert "Think..." in resp.text
    assert "Hello!" in resp.text


@respx.mock
async def test_responses_endpoint_transparent_passthrough() -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-ignis-model", "active": True, "decode_lanes": 2}]}
        )
    )
    respx.post("http://127.0.0.1:8080/v1/responses").mock(
        return_value=httpx.Response(
            200, json={"id": "resp_1", "object": "response", "status": "completed", "output": []}
        )
    )

    app = create_app(Settings(jev_api_token=None, jev_env_file=None, upstream_model=""))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/v1/responses", json={"model": "local:auto", "input": "ping"})
    assert resp.status_code == 200
    assert resp.json()["id"] == "resp_1"
