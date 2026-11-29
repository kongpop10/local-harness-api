import asyncio
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

import aiosqlite
import httpx
import websockets
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import JSONResponse, Response, StreamingResponse

from harness import __version__
from harness.config import Settings
from harness.constraint_compiler import ConstraintCompiler
from harness.decisions import CascadeDecisionBackend, DecisionTelemetryStore
from harness.lane_scheduler import LanePriority, LaneScheduler, UpstreamBusyError
from harness.orchestrator import HarnessOrchestrator, has_client_tool_loop
from harness.retrieval import RetrievalEngine
from harness.safety import SafetyGate
from harness.sandbox import BwrapSandbox
from harness.stream_mux import StreamMux
from harness.tool_router import ToolRouter
from harness.upstream import IgnisClient
from harness.verifier import DualVerifier
from harness.workspace import RunWorkspace

VIRTUAL_MODELS = ("local:auto", "local:raw", "local:auto+debug")


def _check_bearer_token(cfg: Settings, authorization: str | None) -> bool:
    if not cfg.gateway_api_key:
        return True
    expected = cfg.gateway_api_key.get_secret_value()
    if not expected:
        return True
    if not authorization or not authorization.startswith("Bearer "):
        return False
    token = authorization.removeprefix("Bearer ").strip()
    return secrets.compare_digest(token, expected)


def create_app(
    settings: Settings | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        limits=httpx.Limits(max_connections=24, max_keepalive_connections=12)
    )
    lane_scheduler = LaneScheduler(cfg)
    telemetry = DecisionTelemetryStore(cfg.data_dir / "decision_telemetry.sqlite")
    decision_engine = CascadeDecisionBackend(cfg, client, lane_scheduler, telemetry=telemetry)
    upstream = IgnisClient(cfg, client, lane_scheduler)
    sandbox = BwrapSandbox(cfg)
    safety_gate = SafetyGate(decision_engine)
    retrieval = RetrievalEngine(cfg, client, decision_engine, upstream=upstream)
    tool_router = ToolRouter()
    compiler = ConstraintCompiler(upstream)
    verifier = DualVerifier(sandbox, decision_engine, upstream, lane_scheduler)
    orchestrator = HarnessOrchestrator(
        settings=cfg,
        upstream=upstream,
        decision_engine=decision_engine,
        lane_scheduler=lane_scheduler,
        sandbox=sandbox,
        safety_gate=safety_gate,
        retrieval=retrieval,
        tool_router=tool_router,
        compiler=compiler,
        verifier=verifier,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await lane_scheduler.resolve_upstream_model(client, force=True)
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    app = FastAPI(title="local-harness-api", version=__version__, lifespan=lifespan)
    app.state.settings = cfg
    app.state.http_client = client
    app.state.lane_scheduler = lane_scheduler
    app.state.decision_engine = decision_engine
    app.state.orchestrator = orchestrator
    app.state.tool_router = tool_router

    async def verify_auth(authorization: str | None = Header(default=None)) -> None:
        if not _check_bearer_token(cfg, authorization):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Bearer token",
            )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        info = await lane_scheduler.resolve_upstream_model(client)
        return {
            "status": "ok",
            "version": __version__,
            "gateway_port": cfg.gateway_port,
            "upstream_base_url": cfg.upstream_base_url,
            "upstream_model": info.model_id or None,
            "decision_backend": cfg.decision_backend,
            "privacy_local_only": cfg.privacy_local_only,
            "systemone_supported": decision_engine.systemone_supported,
            "jev_overflow_configured": decision_engine.jev_available,
            "max_upstream_lanes": lane_scheduler.max_lanes,
            "active_lanes": lane_scheduler.active_lanes,
            "active_requests": lane_scheduler.active_requests,
        }

    @app.get("/v1/models", dependencies=[Depends(verify_auth)])
    async def list_models() -> dict[str, Any]:
        info = await lane_scheduler.resolve_upstream_model(client)
        model_ids = list(VIRTUAL_MODELS)
        if info.model_id and info.model_id not in model_ids:
            model_ids.append(info.model_id)
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "owned_by": "local-harness-api" if mid.startswith("local:") else "ignis",
                }
                for mid in model_ids
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(verify_auth)])
    async def chat_completions(request: Request) -> Response:
        payload: dict[str, Any] = await request.json()
        requested_model = str(payload.get("model") or "local:auto")
        stream = bool(payload.get("stream", False))
        client_tool_loop = has_client_tool_loop(payload)

        # Auto-bypass inner verification loop when an outer harness drives its own tools,
        # preserving KV prefix cache, zero triage latency, and full delta.tool_calls streaming.
        is_harness_mode = (
            requested_model in ("local:auto", "local:auto+debug") and not client_tool_loop
        )
        debug = requested_model == "local:auto+debug" and not client_tool_loop
        mode = orchestrator.resolve_reasoning_mode(requested_model) if is_harness_mode else "verbose"
        extra_headers = {"X-Harness-Route": "tool_loop_passthrough"} if client_tool_loop else {}
        mux = StreamMux(
            model=requested_model,
            mode=mode,
            barrier_open=not is_harness_mode,
        )

        async def _drive() -> None:
            async with lane_scheduler.track_request():
                try:
                    if is_harness_mode:
                        await orchestrator.run_auto(payload, mux, debug=debug)
                    else:
                        await orchestrator.run_passthrough(payload, mux)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    mux.fail(str(exc))

        if stream:
            task = asyncio.create_task(_drive())

            async def _sse_gen() -> AsyncIterator[str]:
                try:
                    async for frame in mux.iter_sse():
                        yield frame
                finally:
                    if not task.done():
                        task.cancel()
                        with suppress(asyncio.CancelledError):
                            await task

            return StreamingResponse(
                _sse_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **extra_headers},
            )

        await _drive()
        return JSONResponse(mux.to_completion_dict(), headers=extra_headers)

    @app.post("/v1/responses", dependencies=[Depends(verify_auth)])
    async def responses_passthrough(request: Request) -> Response:
        """Transparent HTTP passthrough to Ignis /v1/responses coordinated with LaneScheduler."""
        payload: dict[str, Any] = await request.json()
        req_model = payload.get("model")
        if not req_model or str(req_model).startswith("local:"):
            payload["model"] = await upstream.resolve_model()
        url = f"{cfg.upstream_base_url.rstrip('/')}/responses"
        is_stream = bool(payload.get("stream", False))

        if is_stream:
            async def _stream_resp() -> AsyncIterator[bytes]:
                async with (
                    lane_scheduler.track_request(),
                    lane_scheduler.acquire(LanePriority.INTERACTIVE),
                ):
                    async def _open() -> httpx.Response:
                        req = client.build_request("POST", url, json=payload, timeout=None)
                        r = await client.send(req, stream=True)
                        if r.status_code == 503:
                            await r.aclose()
                            raise UpstreamBusyError("Ignis /v1/responses 503")
                        return r

                    resp = await lane_scheduler.run_with_503_retry(_open)
                    try:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                    finally:
                        await resp.aclose()

            return StreamingResponse(
                _stream_resp(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        async with (
            lane_scheduler.track_request(),
            lane_scheduler.acquire(LanePriority.INTERACTIVE),
        ):
            async def _post_once() -> httpx.Response:
                r = await client.post(url, json=payload, timeout=180.0)
                if r.status_code == 503:
                    raise UpstreamBusyError("Ignis /v1/responses 503")
                return r

            resp = await lane_scheduler.run_with_503_retry(_post_once)
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    @app.websocket("/v1/responses")
    async def responses_websocket_passthrough(ws: WebSocket) -> None:
        """Transparent bidirectional WebSocket passthrough to Ignis /v1/responses."""
        if not _check_bearer_token(cfg, ws.headers.get("authorization")):
            await ws.close(code=1008)
            return
        await ws.accept()
        ws_base = cfg.upstream_base_url.rstrip("/")
        ws_url = ws_base.replace("https://", "wss://").replace("http://", "ws://") + "/responses"

        async with lane_scheduler.track_request():
            try:
                async with websockets.connect(ws_url, max_size=None) as upstream_ws:
                    async def _c2u() -> None:
                        try:
                            while True:
                                msg = await ws.receive_text()
                                await upstream_ws.send(msg)
                        except WebSocketDisconnect:
                            await upstream_ws.close()

                    async def _u2c() -> None:
                        async for msg in upstream_ws:
                            if isinstance(msg, bytes):
                                await ws.send_bytes(msg)
                            else:
                                await ws.send_text(msg)

                    tasks = [asyncio.create_task(_c2u()), asyncio.create_task(_u2c())]
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for p in pending:
                        p.cancel()
                        with suppress(asyncio.CancelledError):
                            await p
                    for d in done:
                        with suppress(Exception):
                            d.result()
            except Exception:  # noqa: BLE001
                with suppress(Exception):
                    await ws.close(code=1011)

    @app.get("/v1/runs/{task_id}", dependencies=[Depends(verify_auth)])
    async def inspect_run(task_id: str) -> dict[str, Any]:
        summary = RunWorkspace.load_summary(cfg.data_dir, task_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {task_id}")

        db_path = cfg.data_dir / "decision_telemetry.sqlite"
        events: list[dict[str, Any]] = []
        if db_path.is_file():
            async with aiosqlite.connect(db_path) as db:
                db.row_factory = aiosqlite.Row
                cursor = await db.execute(
                    "SELECT ts_utc, stage, backend, route_reason, latency_ms, escalated "
                    "FROM decision_events WHERE task_id = ? ORDER BY id ASC",
                    (task_id,),
                )
                events = [dict(row) for row in await cursor.fetchall()]
        summary["decision_events"] = events
        return summary

    return app


app = create_app()
