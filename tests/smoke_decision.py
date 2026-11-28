"""Live smoke check for Phase 1 against http://127.0.0.1:8080 (model-agnostic Ignis /v1/systemone).

Run with: uv run python tests/smoke_decision.py
"""

import asyncio

import httpx

from harness.config import Settings
from harness.decisions import (
    CascadeDecisionBackend,
    build_ingress_triage_questions,
    difficulty_to_ignis_controls,
)
from harness.lane_scheduler import LaneScheduler


async def main() -> None:
    cfg = Settings(privacy_local_only=True)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        info = await sched.resolve_upstream_model(client, force=True)
        print(
            f"Discovered upstream: model={info.model_id!r}, "
            f"lanes={info.decode_lanes}, max_ctx={info.max_model_len}"
        )

        engine = CascadeDecisionBackend(cfg, client, sched)
        prompt = (
            "USER_PROMPT: Derive the dispersion relation for torsional Alfven waves in a "
            "conducting fluid with conductivity sigma, verify units with Pint, and output "
            "strictly under 400 words with no bullet lists."
        )
        res = await engine.decide(
            prompt,
            build_ingress_triage_questions(),
            stage="smoke_ingress",
            privacy_local_only=True,
            escalate_dead_band=False,
        )
        print(
            f"Decision result: backend={res.backend} reason={res.route_reason} "
            f"latency={res.latency_ms:.1f}ms"
        )
        for qid, ans in res.answers.items():
            val = ans.choice if ans.type == "choice" else (
                f"{ans.score:.2f}" if ans.type == "score" else f"{ans.noul:.3f}"
            )
            print(f"  - {qid}: {ans.type}={val} band={ans.band} certainty={ans.certainty:.3f}")
        diff = res.answers["difficulty"].score or 1.0
        print("Mapped Ignis controls:", difficulty_to_ignis_controls(diff))


if __name__ == "__main__":
    asyncio.run(main())
