import asyncio
import json
from pathlib import Path

import httpx
import respx
from pydantic import SecretStr

from harness.app import create_app
from harness.config import Settings
from harness.decisions import CascadeDecisionBackend
from harness.lane_scheduler import LaneScheduler
from harness.tool_router import MAX_ACTIVE_TOOLS, ToolDef, ToolRouter


def _sse_bytes(chunks: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@respx.mock
async def test_tool_router_caps_40_tools_to_6_and_keeps_submit_artifact() -> None:
    # Build 40 tools + mandatory submit_artifact
    tools = [
        ToolDef(name=f"tool_{i}", description=f"Domain tool {i}", parameters={"type": "object"})
        for i in range(40)
    ]
    tools.append(
        ToolDef(
            name="submit_artifact",
            description="Submit final output",
            parameters={"type": "object"},
            mandatory=True,
        )
    )
    router = ToolRouter(tools)

    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    f"tool_tool_{i}": {"type": "noul", "noul": 0.9 if i < 10 else 0.1}
                    for i in range(40)
                }
            },
        )
    )
    cfg = Settings(jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        selected = await router.select_tools("Solve differential equation", engine)

    assert len(selected) <= MAX_ACTIVE_TOOLS
    assert any(t.name == "submit_artifact" for t in selected)


@respx.mock
async def test_e2e_passthrough_short_circuit(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-model", "active": True, "decode_lanes": 2}]}
        )
    )
    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "pipeline": {"type": "choice", "choice": "passthrough", "confidence": 0.97},
                    "difficulty": {"type": "score", "score": 0.2, "confidence": 0.95},
                    "needs_retrieval": {"type": "noul", "noul": 0.05},
                    "needs_sandbox": {"type": "noul", "noul": 0.03},
                    "dense_constraints": {"type": "noul", "noul": 0.08},
                }
            },
        )
    )
    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"index": 0, "delta": {"content": "Hi there!"}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            ),
        )
    )

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    app = create_app(cfg)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "local:auto", "stream": False, "messages": [{"role": "user", "content": "hello"}]},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "Hi there!"
    assert "[Decision Plane] route=passthrough" in body["choices"][0]["message"]["reasoning_content"]


@respx.mock
async def test_e2e_multi_constraint_repair_then_pass_and_run_inspect(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-model", "active": True, "decode_lanes": 2}]}
        )
    )

    def systemone_handler(request: httpx.Request) -> httpx.Response:
        qs = json.loads(request.content)["questions"]
        if "pipeline" in qs:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "pipeline": {"type": "choice", "choice": "verified", "confidence": 0.96},
                        "difficulty": {"type": "score", "score": 1.8, "confidence": 0.9},
                        "needs_retrieval": {"type": "noul", "noul": 0.1},
                        "needs_sandbox": {"type": "noul", "noul": 0.1},
                        "dense_constraints": {"type": "noul", "noul": 0.95},
                    }
                },
            )
        # Gate 2 soft checks pass with high confidence
        return httpx.Response(
            200,
            json={"answers": {k: {"type": "noul", "noul": 0.93} for k in qs}},
        )

    respx.post("http://127.0.0.1:8080/v1/systemone").mock(side_effect=systemone_handler)

    solver_calls = 0

    def chat_handler(request: httpx.Request) -> httpx.Response:
        nonlocal solver_calls
        body = json.loads(request.content)
        # Constraint Compiler forced tool_choice
        tc = body.get("tool_choice")
        if isinstance(tc, dict) and tc.get("function", {}).get("name") == "emit_contract":
            assert body.get("enable_thinking") is False
            return httpx.Response(
                200,
                json={
                    "model": "any-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c0",
                                        "type": "function",
                                        "function": {
                                            "name": "emit_contract",
                                            "arguments": json.dumps(
                                                {
                                                    "hard_constraints": [
                                                        {
                                                            "id": "H1",
                                                            "kind": "no_bullets",
                                                            "description": "No bullet points",
                                                            "params": {},
                                                        },
                                                        {
                                                            "id": "H2",
                                                            "kind": "word_limit",
                                                            "description": "Under 25 words",
                                                            "params": {"max_words": 25},
                                                        },
                                                    ],
                                                    "soft_constraints": [
                                                        {"id": "S1", "rule": "Concise technical tone"}
                                                    ],
                                                    "requires_citations": False,
                                                    "requires_science_script": False,
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )

        solver_calls += 1
        if solver_calls == 1:
            # First draft violates H1 (has a bullet!) -> Gate 1 MUST reject and trigger repair!
            draft = "- Bullet violation\n- Second bullet"
        else:
            # Repair pass fixes H1 & H2
            draft = "TCP congestion control adapts window size using additive increase and multiplicative decrease."
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"index": 0, "delta": {"reasoning_content": f"Drafting pass {solver_calls}.\n"}}]},
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "id": f"sub_{solver_calls}",
                                            "type": "function",
                                            "function": {
                                                "name": "submit_artifact",
                                                "arguments": json.dumps({"content": draft}),
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            ),
        )

    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(side_effect=chat_handler)

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    app = create_app(cfg)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "local:auto",
                "stream": False,
                "messages": [{"role": "user", "content": "Explain TCP congestion control in <25 words, no bullets."}],
            },
        )
        assert resp.status_code == 200
        msg = resp.json()["choices"][0]["message"]
        assert "Bullet violation" not in msg["content"]
        assert "additive increase" in msg["content"]
        assert "[Gate 1] FAIL" in msg["reasoning_content"]
        assert "[Repair] pass 1/3" in msg["reasoning_content"]
        assert "[Gate 2] 3-band audit PASS" in msg["reasoning_content"]

        # Verify GET /v1/runs/{task_id}
        run_dirs = list((tmp_path / "runs").iterdir())
        assert len(run_dirs) == 1
        inspect_resp = await client.get(f"/v1/runs/{run_dirs[0].name}")
        assert inspect_resp.status_code == 200
        run_data = inspect_resp.json()
        assert run_data["state"]["allow_exit"] is True
        assert run_data["verification_report"]["gate1_pass"] is True
        assert run_data["verification_report"]["gate2_pass"] is True


@respx.mock
async def test_e2e_science_bwrap_plus_deadband_critic_isolation(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-model", "active": True, "decode_lanes": 2}]}
        )
    )

    def systemone_handler(request: httpx.Request) -> httpx.Response:
        qs = json.loads(request.content)["questions"]
        if "pipeline" in qs:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "pipeline": {"type": "choice", "choice": "science_grounded", "confidence": 0.95},
                        "difficulty": {"type": "score", "score": 2.6, "confidence": 0.9},
                        "needs_retrieval": {"type": "noul", "noul": 0.1},
                        "needs_sandbox": {"type": "noul", "noul": 0.96},
                        "dense_constraints": {"type": "noul", "noul": 0.2},
                    }
                },
            )
        if "requires_user_approval" in qs:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "requires_user_approval": {"type": "noul", "noul": 0.02},
                        "blast_radius": {"type": "score", "score": 0.1, "confidence": 0.97},
                    }
                },
            )
        # Gate 2: put task_actually_finished in uncertainty dead-band (0.55) to trigger stateless critic!
        return httpx.Response(
            200,
            json={"answers": {k: {"type": "noul", "noul": 0.55} for k in qs}},
        )

    respx.post("http://127.0.0.1:8080/v1/systemone").mock(side_effect=systemone_handler)

    critic_requests: list[dict] = []
    solver_turn = 0

    def chat_handler(request: httpx.Request) -> httpx.Response:
        nonlocal solver_turn
        body = json.loads(request.content)
        tc = body.get("tool_choice")
        if isinstance(tc, dict) and tc.get("function", {}).get("name") == "emit_contract":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c0",
                                        "type": "function",
                                        "function": {
                                            "name": "emit_contract",
                                            "arguments": json.dumps(
                                                {
                                                    "hard_constraints": [],
                                                    "soft_constraints": [],
                                                    "requires_citations": False,
                                                    "requires_science_script": True,
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )

        if isinstance(tc, dict) and tc.get("function", {}).get("name") == "emit_critic_verdict":
            critic_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "crit0",
                                        "type": "function",
                                        "function": {
                                            "name": "emit_critic_verdict",
                                            "arguments": json.dumps({"passed": True, "failed_items": []}),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )

        solver_turn += 1
        if solver_turn == 1:
            # Solver writes & runs tests/verify_science.py via bwrap!
            sci_code = (
                "import sympy as sp, pint\n"
                "u = pint.UnitRegistry()\n"
                "f = (2 * u.kg * 3 * u.m / u.s**2).to(u.newton)\n"
                "assert abs(f.magnitude - 6.0) < 1e-9\n"
                "print('FORCE_OK', f)\n"
            )
            return httpx.Response(
                200,
                content=_sse_bytes(
                    [
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "Secret solver CoT."}}]},
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "id": "py1",
                                                "type": "function",
                                                "function": {
                                                    "name": "run_python",
                                                    "arguments": json.dumps(
                                                        {"code": sci_code, "filename": "tests/verify_science.py"}
                                                    ),
                                                },
                                            }
                                        ]
                                    },
                                }
                            ]
                        },
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                    ]
                ),
            )
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "id": "sub1",
                                            "type": "function",
                                            "function": {
                                                "name": "submit_artifact",
                                                "arguments": json.dumps(
                                                    {"content": "Force is F = m*a = 6.0 N (verified via Pint)."}
                                                ),
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            ),
        )

    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(side_effect=chat_handler)

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    app = create_app(cfg)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "local:auto",
                "stream": False,
                "messages": [{"role": "user", "content": "Compute F=ma for 2 kg at 3 m/s^2 with units."}],
            },
        )
    assert resp.status_code == 200
    msg = resp.json()["choices"][0]["message"]
    assert "6.0 N" in msg["content"]
    assert len(critic_requests) == 1
    # Reasoning Isolation Law: critic MUST have preserve_thinking=False and zero solver CoT!
    assert critic_requests[0]["preserve_thinking"] is False
    assert "Secret solver CoT" not in json.dumps(critic_requests[0]["messages"])


@respx.mock
async def test_e2e_hallucinated_citation_triggers_circuit_breaker_warning(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-model", "active": True, "decode_lanes": 2}]}
        )
    )
    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "pipeline": {"type": "choice", "choice": "verified", "confidence": 0.95},
                    "difficulty": {"type": "score", "score": 1.0, "confidence": 0.9},
                    "needs_retrieval": {"type": "noul", "noul": 0.1},
                    "needs_sandbox": {"type": "noul", "noul": 0.1},
                    "dense_constraints": {"type": "noul", "noul": 0.9},
                }
            },
        )
    )

    def chat_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tc = body.get("tool_choice")
        if isinstance(tc, dict) and tc.get("function", {}).get("name") == "emit_contract":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c0",
                                        "type": "function",
                                        "function": {
                                            "name": "emit_contract",
                                            "arguments": json.dumps(
                                                {
                                                    "hard_constraints": [],
                                                    "soft_constraints": [],
                                                    "requires_citations": True,
                                                    "requires_science_script": False,
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        # Stubbornly cites nonexistent [E99] every pass -> hits 3-repair circuit breaker!
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"index": 0, "delta": {"content": "Claim supported by [E99]."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            ),
        )

    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(side_effect=chat_handler)

    cfg = Settings(data_dir=tmp_path, jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    app = create_app(cfg)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "local:auto", "stream": False, "messages": [{"role": "user", "content": "Cite paper."}]},
        )
    assert resp.status_code == 200
    msg = resp.json()["choices"][0]["message"]
    assert "Verification Warning" in msg["content"]
    assert "H_CITATIONS" in msg["content"]
    assert "[Circuit Breaker]" in msg["reasoning_content"]


@respx.mock
async def test_e2e_two_simultaneous_concurrent_requests_with_jev_overflow(tmp_path: Path) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "any-model", "active": True, "decode_lanes": 2}]}
        )
    )
    # Simulate Ignis returning engine_full on one call while Jev seamlessly handles overflow
    call_num = 0

    def ignis_sysone(_req: httpx.Request) -> httpx.Response:
        nonlocal call_num
        call_num += 1
        if call_num == 2:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        k: {"type": "error", "code": "engine_full", "message": "all lanes in use"}
                        for k in (
                            "pipeline",
                            "difficulty",
                            "needs_retrieval",
                            "needs_sandbox",
                            "dense_constraints",
                        )
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "pipeline": {"type": "choice", "choice": "passthrough", "confidence": 0.96},
                    "difficulty": {"type": "score", "score": 0.1, "confidence": 0.95},
                    "needs_retrieval": {"type": "noul", "noul": 0.05},
                    "needs_sandbox": {"type": "noul", "noul": 0.05},
                    "dense_constraints": {"type": "noul", "noul": 0.05},
                }
            },
        )

    respx.post("http://127.0.0.1:8080/v1/systemone").mock(side_effect=ignis_sysone)
    jev_route = respx.post("https://api.typesafe.ai/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "pipeline": {"type": "choice", "choice": "passthrough", "confidence": 0.96},
                    "difficulty": {"type": "score", "score": 0.1, "confidence": 0.95},
                    "needs_retrieval": {"type": "noul", "noul": 0.05},
                    "needs_sandbox": {"type": "noul", "noul": 0.05},
                    "dense_constraints": {"type": "noul", "noul": 0.05},
                }
            },
        )
    )

    async def slow_chat(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tag = body["messages"][-1]["content"]
        await asyncio.sleep(0.05)
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"index": 0, "delta": {"content": f"Reply to {tag}"}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            ),
        )

    respx.post("http://127.0.0.1:8080/v1/chat/completions").mock(side_effect=slow_chat)

    cfg = Settings(
        data_dir=tmp_path,
        max_upstream_lanes=2,
        jev_api_token=SecretStr("jev-secret"),
        jev_env_file=None,
    )
    app = create_app(cfg)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r1, r2 = await asyncio.gather(
            client.post(
                "/v1/chat/completions",
                json={"model": "local:auto", "messages": [{"role": "user", "content": "req-A"}]},
            ),
            client.post(
                "/v1/chat/completions",
                json={"model": "local:auto", "messages": [{"role": "user", "content": "req-B"}]},
            ),
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["choices"][0]["message"]["content"] == "Reply to req-A"
    assert r2.json()["choices"][0]["message"]["content"] == "Reply to req-B"
    assert jev_route.called
    assert app.state.lane_scheduler.active_lanes == 0
    assert app.state.lane_scheduler.active_requests == 0
