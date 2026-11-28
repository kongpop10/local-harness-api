# Gateway & Streaming Architecture Spec (`:8092`)

## 1. Network Binding & Auth

- **Listeners**:
  - Primary loopback: `127.0.0.1:8092` (configurable via `GATEWAY_HOST` / `GATEWAY_PORT`)
  - Optional Tailscale interface: `<tailscale-ip>:8092` (auto-discovered via `tailscale ip -4` / `-6` when `GATEWAY_BIND_TAILSCALE=true`, mirroring `:8080`'s Tailscale reachability without binding `0.0.0.0` on public LAN).
- **Optional Bearer Auth**: If `GATEWAY_API_KEY` is non-empty in `.env`, require `Authorization: Bearer <key>` on `/v1/*` (exempt `GET /health` on loopback). If unset, allow trusted local/Tailscale access like `:8080`.

---

## 2. HTTP & WebSocket Routes

| Method & Path | Behavior |
|---|---|
| `GET /health` | Returns `{"status":"ok","gateway_port":8092,"upstream_status":...,"active_requests":N,"active_lanes":M,"decision_backend":"cascade"}`. |
| `GET /v1/models` | Advertises `local:auto`, `local:raw`, `local:auto+debug`, plus the live upstream model ID probed from `:8080/v1/models` (`daisyrose-heretic-v2-27b-ignis-16g`). |
| `POST /v1/chat/completions` | Full harness orchestration (`local:auto`, `local:auto+debug`) or direct normalized proxy (`local:raw`, or explicit upstream model ID). Supports `stream: true` and `stream: false`. |
| `POST /v1/responses` | **Transparent streaming/non-streaming passthrough** to `http://127.0.0.1:8080/v1/responses` (acquires a `LaneScheduler` slot so Codex/Agents SDK traffic coordinates cleanly with harness traffic). |
| `GET /v1/responses` (WebSocket) | **Transparent WebSocket passthrough** to `ws://127.0.0.1:8080/v1/responses` (tracks connection in `LaneScheduler` metrics). |
| `GET /v1/runs/{task_id}` | Returns persisted `state.json`, `contract.json`, `verification_report.json`, and decision telemetry summary for debugging/auditing. |

### Virtual Model Routing Table (`/v1/chat/completions`)

| Client `model` | Pipeline | `delta.reasoning_content` Mode |
|---|---|---|
| `local:auto` *(default)* | Decision Plane ingress triage → `passthrough`, `verified`, or `science_grounded` | **Hybrid** (stage telemetry + throttled sentence-buffered solver CoT) |
| `local:auto+debug` | Same adaptive pipeline + persist full raw stage traces & stdout | **Verbose** (stage telemetry + full solver/critic CoT + summarized tool stdout) |
| `local:raw` | Direct passthrough to `:8080` (skip Decision Plane & gates) | Normalized upstream reasoning stream |
| `<upstream model id>` (e.g. `daisyrose-heretic-v2-27b-ignis-16g`) | Same as `local:raw` (preserves drop-in client compatibility) | Normalized upstream reasoning stream |

---

## 3. Upstream Client & `ReasoningNormalizer` (`src/harness/upstream.py`)

- Uses a shared `httpx.AsyncClient` pool (`limits=httpx.Limits(max_connections=16)`).
- **`ReasoningNormalizer`** converts any upstream SSE delta into typed `(reasoning_delta: str | None, content_delta: str | None, tool_calls: list | None)`:
  1. Native `delta.reasoning_content` (Ignis primary) → plain `str`.
  2. Legacy `delta.reasoning` → plain `str`.
  3. Inline `<think>...</think>` state machine (handles split tag fragments across chunk boundaries such as `"<thi"` + `"nk>"`).
  4. Never emits non-string values into `delta.reasoning_content`.
- **Reasoning channel separation**:
  - **Solver loop**: Sends `preserve_thinking: true` and re-injects verbatim assistant `reasoning_content` across tool turns within one solve pass.
  - **Fresh-context critic / contract compiler**: Sets `preserve_thinking: false` and strips all prior assistant reasoning.
- **Ignis parameter translation**:
  - Strips unsupported `response_format: {"type": "json_schema", ...}` if a client sends it (or warns in `local:auto` by compiling it into a Hard Constraint schema validator!).
  - Injects `class` (`"interactive"` / `"agent"`), `reasoning_effort`, and `thinking_budget` from the Decision Plane difficulty mapping.
  - Records Ignis `usage.prompt_tokens_details.cached_tokens` and `rewound_tokens` into run telemetry.

---

## 4. Hybrid `StreamMux` & Strict Content Barrier (`src/harness/stream_mux.py`)

Emits standard OpenAI `chat.completion.chunk` SSE frames:

### Layer 1 — Deterministic Stage Telemetry (Always On)
Single-line Markdown milestones in `delta.reasoning_content`:
```text
[Decision Plane] route=science_grounded (0.97, ignis) | difficulty=2.4/3 (high, budget=8192) | sandbox=0.92 | retrieval=0.89 | constraints=0.91
[Constraint Compiler] compiled 3 hard Python checks, 2 soft rules (1.6s)
[Retrieval] fetched 3 sources → 2 kept (E1, E2) via Decision Plane filter
[Sandbox] verify_science.py exit=0 (SymPy/Pint verified, 0.42s)
[Gate 1] deterministic audit PASS (3/3 hard checks, 2/2 citations present)
[Gate 2] 3-band audit PASS (2/2 soft rules >=0.85, entailment >=0.88, finished=0.94)
```

### Layer 2 — Throttled Solver CoT Relay (Hybrid Default)
- Buffers incoming solver `reasoning_content` tokens and flushes at sentence/clause boundaries (`.\n`, `. `, `\n`) throttled to at most once every `400 ms` (max ~240 chars per flush), prefixed cleanly during active solve turns.
- Suppressed in `telemetry_only` mode; flushed verbatim (plus summarized tool stdout) in `local:auto+debug`.

### Layer 3 — Heartbeats & Strict Content Barrier
- Background task emits silent SSE comment `: keep-alive\n\n` every **`3.0 s`** during non-LLM waits (`bwrap`, retrieval, 503 queue wait).
- After **`10.0 s`** of silence during a single wait, emits one visible elapsed line in `delta.reasoning_content` (e.g., `[Waiting] sandbox running (10s)...`).
- **Content Barrier**: `emit_content()` raises `RuntimeError` if called while `barrier_open == False`. Barrier opens ONLY on:
  1. `passthrough` / `local:raw` mode, OR
  2. Gate 1 + Gate 2 pass, OR
  3. Circuit breaker exit (after emitting explicit failure ledger in `delta.reasoning_content` and a brief warning header).
- Non-streaming (`stream: false`) collects the final `StreamMux` buffers into one standard `chat.completion` JSON response with `message.reasoning_content` and `message.content`.
