import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from harness.app import create_app
from harness.config import Settings
from harness.decisions import (
    CascadeDecisionBackend,
    ChoiceQ,
    DecisionBand,
    NoulQ,
    ScoreQ,
)
from harness.lane_scheduler import LaneScheduler
from harness.mcp_bridge import handle_jsonrpc_message
from harness.stream_mux import StreamMux


def _sse_bytes(chunks: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_stream_mux_tool_calls_enforces_barrier() -> None:
    mux = StreamMux(model="local:auto", barrier_open=False)
    with pytest.raises(RuntimeError, match="Content barrier violation"):
        mux.emit_tool_calls([{"index": 0, "id": "call_1", "type": "function"}])


@respx.mock
async def test_client_tool_loop_auto_bypasses_and_forwards_tool_calls(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-model", "active": True, "decode_lanes": 2}]}
        )
    )
    sysone_route = respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(500, json={"error": "must not be called"})
    )

    split_tool_chunks = [
        {"choices": [{"index": 0, "delta": {"reasoning_content": "Inspecting file..."}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_abc",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":'},
                            }
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": ' "src/main.py"}'},
                            }
                        ]
                    },
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(
        side_effect=lambda _req: httpx.Response(200, content=_sse_bytes(split_tool_chunks))
    )

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    app = create_app(cfg)
    req_payload = {
        "model": "local:auto",
        "messages": [{"role": "user", "content": "Read src/main.py"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Non-streaming: reassembles split tool_calls into canonical OpenAI shape
        resp_sync = await client.post("/v1/chat/completions", json={**req_payload, "stream": False})
        assert resp_sync.status_code == 200
        assert resp_sync.headers.get("x-harness-route") == "tool_loop_passthrough"
        body = resp_sync.json()
        msg = body["choices"][0]["message"]
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert msg["content"] is None
        assert msg["reasoning_content"] == "Inspecting file..."
        assert msg["tool_calls"] == [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "src/main.py"}'},
            }
        ]

        # Streaming: forwards incremental delta.tool_calls chunks
        resp_sse = await client.post("/v1/chat/completions", json={**req_payload, "stream": True})
        assert resp_sse.status_code == 200
        assert resp_sse.headers.get("x-harness-route") == "tool_loop_passthrough"
        frames = [
            json.loads(line[6:])
            for line in resp_sse.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        tc_frames = [f for f in frames if "tool_calls" in f["choices"][0]["delta"]]
        assert len(tc_frames) == 2
        assert tc_frames[0]["choices"][0]["delta"]["tool_calls"][0]["id"] == "call_abc"
        assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"

    assert sysone_route.call_count == 0


@respx.mock
async def test_client_tool_history_triggers_auto_bypass(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "any-model"}]})
    )
    sysone_route = respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(500)
    )
    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"index": 0, "delta": {"content": "Done reading."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            ),
        )
    )

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    app = create_app(cfg)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "local:auto",
                "stream": False,
                "messages": [
                    {"role": "user", "content": "Read file"},
                    {"role": "tool", "tool_call_id": "call_abc", "content": "print(1)"},
                ],
            },
        )
    assert resp.status_code == 200
    assert resp.headers.get("x-harness-route") == "tool_loop_passthrough"
    assert resp.json()["choices"][0]["message"]["content"] == "Done reading."
    assert sysone_route.call_count == 0


@respx.mock
async def test_openai_chat_decision_auto_fallback_on_404_and_caching() -> None:
    respx.get("http://127.0.0.1:11434/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "qwen3:14b"}]})
    )
    sysone_route = respx.post("http://127.0.0.1:11434/v1/systemone").mock(
        return_value=httpx.Response(404, text="404 page not found")
    )
    jev_route = respx.post("https://api.typesafe.ai/v1/systemone").mock(
        return_value=httpx.Response(500)
    )
    chat_route = respx.post("http://127.0.0.1:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "emit_decisions",
                                        "arguments": json.dumps(
                                            {
                                                "pipeline": {
                                                    "choice": "verified",
                                                    "confidence": 0.92,
                                                },
                                                "difficulty": {"score": 2.1, "confidence": 0.88},
                                                "needs_sandbox": {"noul": 0.91},
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 35},
            },
        )
    )

    cfg = Settings(
        upstream_base_url="http://127.0.0.1:11434/v1",
        decision_backend="cascade",
        jev_api_token=SecretStr("jev-unused-on-404"),
        jev_env_file=None,
    )
    sched = LaneScheduler(cfg)
    questions = {
        "pipeline": ChoiceQ(
            instructions="Pick route",
            criteria={"passthrough": "Simple", "verified": "Needs checks"},
        ),
        "difficulty": ScoreQ(instructions="Rate difficulty", criteria=["easy", "med", "hard"]),
        "needs_sandbox": NoulQ(instructions="Needs python?"),
    }

    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        first = await engine.decide("Solve ODE", questions, stage="ingress")
        second = await engine.decide("Solve another ODE", questions, stage="ingress")

    assert engine.systemone_supported is False
    assert first.backend == "openai_chat"
    assert first.route_reason == "systemone_unsupported_fallback"
    assert first.answers["pipeline"].choice == "verified"
    assert first.answers["pipeline"].band == DecisionBand.PASS
    assert first.answers["difficulty"].score == 2.0  # clamped to max criteria index (len-1)
    assert first.answers["needs_sandbox"].band == DecisionBand.PASS

    # Second call uses cached fallback without hitting /v1/systemone again
    assert second.backend == "openai_chat"
    assert second.route_reason == "openai_chat_fallback"
    assert sysone_route.call_count == 1
    assert chat_route.call_count == 2
    assert jev_route.call_count == 0


@respx.mock
async def test_openai_chat_decision_plain_json_fallback_when_tool_choice_400() -> None:
    respx.get("http://127.0.0.1:11434/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "llama3:8b"}]})
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if "tool_choice" in body:
            return httpx.Response(400, json={"error": "tool_choice unsupported"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                '<think>thinking...</think>\n```json\n'
                                '{"needs_sandbox": {"noul": 0.95}}\n```'
                            ),
                        }
                    }
                ]
            },
        )

    respx.post("http://127.0.0.1:11434/v1/chat/completions").mock(side_effect=handler)

    cfg = Settings(
        upstream_base_url="http://127.0.0.1:11434/v1",
        decision_backend="openai_chat",
        jev_api_token=None,
        jev_env_file=None,
    )
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        res = await engine.decide(
            "Compute 23^7 mod 97",
            {"needs_sandbox": NoulQ(instructions="Needs python?")},
        )

    assert calls == 2
    assert res.backend == "openai_chat"
    assert res.route_reason == "primary_openai_chat"
    assert res.answers["needs_sandbox"].band == DecisionBand.PASS
    assert abs((res.answers["needs_sandbox"].noul or 0.0) - 0.95) < 1e-6


@respx.mock
async def test_mcp_bridge_lifecycle_and_verify_solve() -> None:
    captured_req: dict = {}

    def gateway_handler(request: httpx.Request) -> httpx.Response:
        captured_req["auth"] = request.headers.get("authorization")
        captured_req["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "y(2.5) = 0.36266",
                            "reasoning_content": "[Gate 1] PASS\n[Gate 2] PASS",
                        }
                    }
                ]
            },
        )

    respx.post("http://127.0.0.1:8092/v1/chat/completions").mock(side_effect=gateway_handler)

    async with httpx.AsyncClient() as client:
        init = await handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            client=client,
            base_url="http://127.0.0.1:8092/v1",
        )
        assert init is not None
        assert init["result"]["serverInfo"]["name"] == "local-harness-api"

        notif = await handle_jsonrpc_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            client=client,
            base_url="http://127.0.0.1:8092/v1",
        )
        assert notif is None

        listed = await handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            client=client,
            base_url="http://127.0.0.1:8092/v1",
        )
        assert listed is not None
        assert [t["name"] for t in listed["result"]["tools"]] == ["verify_solve"]

        called = await handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "verify_solve",
                    "arguments": {
                        "prompt": "Solve ODE",
                        "context": "y(0)=1",
                        "include_verification_trace": True,
                    },
                },
            },
            client=client,
            base_url="http://127.0.0.1:8092/v1",
            api_key="gw-secret",
        )
        assert called is not None
        assert called["result"]["isError"] is False
        text = called["result"]["content"][0]["text"]
        assert "y(2.5) = 0.36266" in text
        assert "[Verification Trace]" in text
        assert captured_req["auth"] == "Bearer gw-secret"
        assert captured_req["body"]["model"] == "local:auto"
        assert "tools" not in captured_req["body"]

        bad = await handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "unknown_tool", "arguments": {}},
            },
            client=client,
            base_url="http://127.0.0.1:8092/v1",
        )
        assert bad is not None
        assert bad["result"]["isError"] is True
