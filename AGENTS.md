# AGENTS.md — `local-harness-api`

Read this file before any edit. Keep changes minimal, verified, and aligned with the live Ignis runtime on this workstation.

## Target Environment (Reference Case Study Verified 2026-11-28)

- **Host (Case Study)**: Linux (Pop!_OS), RTX 5060 Ti 16 GB (`~1.5 GiB` free VRAM), Ryzen 9 7940HS, 29 GiB RAM.
- **Upstream Inference**: `ignis-server` v0.9.6+ on `http://127.0.0.1:8080/v1` (configurable via `UPSTREAM_BASE_URL`).
  - **Model-agnostic**: Auto-discover the active model ID, `decode_lanes`, and `max_model_len` dynamically from `GET /v1/models` so swapping models on `:8080` requires zero code changes (case study verified on `daisyrose-heretic-v2-27b-ignis-16g`, 262,144 max context, **2 decode lanes**, `311,360` shared KV tokens, host vision enabled).
- **Gateway Port**: Default **`8092`** (`127.0.0.1:8092` + optional auto-discovered Tailscale interface; configurable via `GATEWAY_PORT`).
- **Decision Plane**: Ignis native `POST /v1/systemone` with `enable_thinking: false` and omitted `model` (primary, 0 extra RAM/VRAM, routes to active loaded model) → automatic overflow/escalation to hosted Jev API (env or `~/.jive/.env`) when all Ignis lanes are busy (`engine_full`) or uncertain. **No separate local classifier worker.**

## Tech Stack

- Python `3.12+` managed with `uv`
- FastAPI, `uvicorn[standard]`, `httpx` (async streaming + WS), Pydantic v2 + `pydantic-settings`, `aiosqlite`
- Neuro-symbolic & docs: `sympy`, `pint`, `numpy`, `scipy`, `pymupdf`
- Tests & lint: `pytest`, `pytest-asyncio`, `respx`, `ruff`
- Sandbox: `/usr/bin/bwrap` (bubblewrap) with `--unshare-all --unshare-net` (no Docker/Podman installed)

## Hard Invariants (Never Violate)

1. **No `response_format: json_schema` on Ignis**: Ignis v0.9.6 rejects `json_schema` with HTTP `400`. Always use **forced named `tool_choice`** (`{"type":"function","function":{"name":"..."}}`) + Pydantic validation/retry for structured extraction.
2. **2-Lane Concurrency Budget**: Never let one client request hold 2 Ignis lanes simultaneously while another client request is active. Release the lane slot during `bwrap`, retrieval, and Jev overflow I/O. Tag idle-lane helper bursts with `class: "agent"`; foreground calls use `class: "interactive"`. Retry upstream `503` with backoff while emitting SSE keep-alives.
3. **Plain-String `delta.reasoning_content` Law**: Outbound SSE `delta.reasoning_content` MUST always be a plain string (never a JSON object/array). Normalize native `reasoning_content`, legacy `reasoning`, and inline `<think>...</think>` blocks.
4. **Content Barrier Law**: In `local:auto` and `local:auto+debug` modes (when not short-circuited to `passthrough`), **zero bytes** may reach `delta.content` until Verification Gate 1 + Gate 2 allow exit (or the 3-repair circuit breaker emits the partial artifact + failure ledger).
5. **Reasoning Isolation Law**: Preserve multi-turn reasoning (`preserve_thinking: true`) inside one solver pass; strip prior reasoning and set `preserve_thinking: false` on fresh-context critic calls.
6. **Sandbox & Non-Interactive Safety Law**: Never execute model-generated code directly on the host. Always execute inside `bwrap --unshare-all --unshare-net` mounted read-only except the per-run workspace (`data/runs/{task_id}/workspace`). Flagged commands are denied immediately with feedback to the solver — never hang an OpenAI HTTP stream waiting for interactive approval.
7. **Secret Hygiene**: Never print, log, commit, or copy `JEV_API_TOKEN`, `GATEWAY_API_KEY`, or `~/.jive/.env` contents into responses, SQLite telemetry, or run workspaces.
8. **Verification Gate**: Every milestone MUST pass `uv run pytest` (mocked `:8080` / Jev HTTP fixtures via `respx` without burning GPU) plus one targeted live smoke check against `http://127.0.0.1:8080` at phase completion.

## Specs & Execution Guides

- [Upstream Live Probe](docs/upstream-probe.md)
- [Decision Plane & 2-Lane Spec](docs/decision-plane-spec.md)
- [Gateway & Streaming Architecture](docs/architecture-spec.md)
- [Constraint Compiler, `bwrap` Sandbox & Retrieval](docs/constraint-sandbox-spec.md)
- [Dual Verification Gate, Critic & Deployment](docs/verification-critic-spec.md)
