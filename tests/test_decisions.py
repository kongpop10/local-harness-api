import json
from pathlib import Path

import aiosqlite
import httpx
import respx
from pydantic import SecretStr

from harness.config import Settings
from harness.decisions import (
    CascadeDecisionBackend,
    ChoiceQ,
    DecisionBand,
    DecisionTelemetryStore,
    NoulQ,
    ScoreQ,
    build_ingress_triage_questions,
    difficulty_to_ignis_controls,
    evaluate_band,
    resolve_jev_credentials,
)
from harness.lane_scheduler import LanePriority, LaneScheduler


def test_3band_confidence_math() -> None:
    # noul: PASS >= 0.85, FAIL <= 0.30, ESCALATE in between; certainty = max(p, 1-p)
    hi = evaluate_band("q1", {"type": "noul", "noul": 0.91}, backend="ignis_systemone")
    assert hi.band == DecisionBand.PASS
    assert abs(hi.certainty - 0.91) < 1e-6

    lo = evaluate_band("q2", {"type": "noul", "noul": 0.12}, backend="ignis_systemone")
    assert lo.band == DecisionBand.FAIL
    assert abs(lo.certainty - 0.88) < 1e-6

    mid = evaluate_band("q3", {"type": "noul", "noul": 0.62}, backend="ignis_systemone")
    assert mid.band == DecisionBand.ESCALATE
    assert abs(mid.certainty - 0.62) < 1e-6

    # choice & score use confidence
    ch = evaluate_band(
        "q4",
        {"type": "choice", "choice": "verified", "confidence": 0.72},
        backend="ignis_systemone",
    )
    assert ch.band == DecisionBand.ESCALATE

    sc = evaluate_band(
        "q5",
        {"type": "score", "score": 2.6, "confidence": 0.86},
        backend="ignis_systemone",
    )
    assert sc.band == DecisionBand.PASS
    assert difficulty_to_ignis_controls(sc.score or 0.0)["reasoning_effort"] == "xhigh"


def test_jev_credentials_load_from_env_file_without_double_suffix(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        'JEV_API_TOKEN="tok_test_123"\n'
        "JEV_BASE_URL=https://api.typesafe.ai/v1/systemone\n"
        "JEV_MODEL=jev-1.14.0\n",
        encoding="utf-8",
    )
    cfg = Settings(jev_api_token=None, jev_env_file=env_file)
    token, endpoint, model = resolve_jev_credentials(cfg)
    assert token == "tok_test_123"
    assert endpoint == "https://api.typesafe.ai/v1/systemone"
    assert model == "jev-1.14.0"


@respx.mock
async def test_ignis_primary_disables_thinking_and_omits_model_when_auto(tmp_path: Path) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "any-served-model",
                "answers": {
                    "needs_sandbox": {"type": "noul", "noul": 0.94},
                    "pipeline": {
                        "type": "choice",
                        "choice": "science_grounded",
                        "confidence": 0.96,
                    },
                },
                "usage": {"input_tokens": 120, "output_tokens": 0},
            },
        )

    respx.post("http://127.0.0.1:8080/v1/systemone").mock(side_effect=handler)

    cfg = Settings(
        upstream_model="",
        decision_disable_thinking=True,
        jev_api_token=SecretStr("jev-secret"),
        jev_env_file=None,
    )
    sched = LaneScheduler(cfg)
    db_path = tmp_path / "telemetry.sqlite"
    telemetry = DecisionTelemetryStore(db_path)

    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched, telemetry=telemetry)
        res = await engine.decide(
            "Derive Alfven wave dispersion",
            {
                "needs_sandbox": NoulQ(instructions="Needs SymPy?"),
                "pipeline": ChoiceQ(
                    instructions="Pick pipeline",
                    criteria={"passthrough": "Simple", "science_grounded": "Science"},
                ),
            },
            task_id="task-1",
            stage="ingress",
        )

    assert "model" not in captured
    assert captured["enable_thinking"] is False
    assert res.backend == "ignis_systemone"
    assert res.route_reason == "primary"
    assert res.answers["needs_sandbox"].band == DecisionBand.PASS

    # Verify telemetry written without secrets
    async with aiosqlite.connect(db_path) as db:
        rows = await (await db.execute("SELECT task_id, stage, backend FROM decision_events")).fetchall()
    assert rows == [("task-1", "ingress", "ignis_systemone")]


@respx.mock
async def test_engine_full_overflows_to_jev_automatically() -> None:
    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "needs_sandbox": {
                        "type": "error",
                        "code": "engine_full",
                        "message": "all lanes in use",
                    }
                }
            },
        )
    )
    jev_route = respx.post("https://api.typesafe.ai/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={"answers": {"needs_sandbox": {"type": "noul", "noul": 0.91}}},
        )
    )

    cfg = Settings(jev_api_token=SecretStr("jev-secret"), jev_env_file=None)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        res = await engine.decide(
            "Check units",
            {"needs_sandbox": NoulQ(instructions="Needs sandbox?")},
            stage="ingress",
        )

    assert jev_route.called
    assert res.backend == "jev_api"
    assert res.route_reason == "engine_full_overflow"
    assert res.answers["needs_sandbox"].band == DecisionBand.PASS


@respx.mock
async def test_saturated_lanes_fast_path_overflow_to_jev() -> None:
    ignis_route = respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(503)
    )
    jev_route = respx.post("https://api.typesafe.ai/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={"answers": {"difficulty": {"type": "score", "score": 2.1, "confidence": 0.89}}},
        )
    )

    cfg = Settings(max_upstream_lanes=2, jev_api_token=SecretStr("jev-secret"), jev_env_file=None)
    sched = LaneScheduler(cfg)
    async with (
        httpx.AsyncClient() as client,
        sched.acquire(LanePriority.INTERACTIVE),
        sched.acquire(LanePriority.INTERACTIVE),
    ):
        engine = CascadeDecisionBackend(cfg, client, sched)
        res = await engine.decide(
            "Hard task",
            {"difficulty": ScoreQ(instructions="Rate", criteria=["0", "1", "2", "3"])},
        )

    assert not ignis_route.called  # skipped Ignis round-trip immediately
    assert jev_route.called
    assert res.route_reason == "lanes_saturated"
    assert res.backend == "jev_api"


@respx.mock
async def test_dead_band_escalates_only_uncertain_question_to_jev() -> None:
    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "certain_q": {"type": "noul", "noul": 0.95},
                    "uncertain_q": {"type": "noul", "noul": 0.54},
                }
            },
        )
    )
    jev_seen_keys: list[str] = []

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        jev_seen_keys.extend(body["questions"].keys())
        return httpx.Response(
            200,
            json={"answers": {"uncertain_q": {"type": "noul", "noul": 0.89}}},
        )

    respx.post("https://api.typesafe.ai/v1/systemone").mock(side_effect=jev_handler)

    cfg = Settings(jev_api_token=SecretStr("jev-secret"), jev_env_file=None)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        res = await engine.decide(
            "Check claims",
            {
                "certain_q": NoulQ(instructions="Clear rule"),
                "uncertain_q": NoulQ(instructions="Borderline rule"),
            },
        )

    assert jev_seen_keys == ["uncertain_q"]
    assert res.route_reason == "dead_band_escalation"
    assert res.escalated_ids == ["uncertain_q"]
    assert res.answers["certain_q"].backend == "ignis_systemone"
    assert res.answers["uncertain_q"].backend == "jev_api"
    assert res.answers["uncertain_q"].band == DecisionBand.PASS


def test_ingress_triage_schema_builds() -> None:
    qs = build_ingress_triage_questions()
    assert set(qs.keys()) == {
        "pipeline",
        "difficulty",
        "needs_retrieval",
        "needs_sandbox",
        "dense_constraints",
    }
