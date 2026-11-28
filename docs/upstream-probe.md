# Reference Case Study: Upstream Live Probe — Ignis v0.9.6 (`http://127.0.0.1:8080`)

Recorded on **2026-11-28** against the reference workstation hardware used for the published benchmark case study. `local-harness-api` itself is model-agnostic and auto-discovers any model/lane configuration from `GET /v1/models`.

## Host & Engine Snapshot

- **GPU**: NVIDIA GeForce RTX 5060 Ti (`16,311 MiB` total; `14,262 MiB` used by `ignis-server`; `1,574 MiB` free)
- **CPU / RAM**: AMD Ryzen 9 7940HS (8C / 16T); `29 GiB` RAM (`~9.8 GiB` available, `11 GiB` swap used)
- **Server binary**: `ignis-server` v0.9.6 (`x86_64-unknown-linux-gnu`)
- **Upstream listener**: `127.0.0.1:8080` (+ optional Tailscale interface)
- **Active flags (case study model)**:
  - `--model-artifact /path/to/daisyrose-heretic-v2-trellis-3bpw.ninfer`
  - `--model-id daisyrose-heretic-v2-27b-ignis-16g`
  - `--profile rtx50-16gb --model-max-context 262144 --spec-backend dflash2 --spec-draft-tokens 7 --spec-decode-lanes 2 --qwen38-reuse-kv-host-pool-bytes 0`
- **KV pool**: `311,360` tokens total (`hq-e8-2b`, `9,216` bytes/token, `2.67 GiB` VRAM, `4` retained host slots)
- **Measured speed**: `~946 tok/s` cold prefill, `~147 tok/s` decode (DFlash2)
- **Vision**: Enabled on host (`vision_residency: host`, `max_tokens: 4096`)
- **Gateway port**: **`8092`** (configurable via `GATEWAY_PORT`)

## Endpoint Probe Results

### 1. `GET /v1/models` → `200 OK`
```json
{
  "object": "list",
  "data": [
    {
      "id": "daisyrose-heretic-v2-27b-ignis-16g",
      "object": "model",
      "owned_by": "ignis",
      "active": true,
      "kind": "text",
      "max_model_len": 262144,
      "decode_lanes": 2,
      "adapted": "",
      "available": true
    }
  ],
  "status": "serving"
}
```
Also served: `/health` (`200`), `/v1/openapi.json` (`200`), `/v1/chat/completions`, `/v1/responses` (HTTP + WS), `/v1/decide` (alias `/v1/systemone`), `/v1/tokenize`, `/v1/detokenize`, `/v1/config`. Prometheus metrics on `127.0.0.1:9464/metrics`.

### 2. Streaming Reasoning Format (`POST /v1/chat/completions`, `stream: true`)
- Emits native **`delta.reasoning_content`** as plain string chunks, followed by `delta.content`.
- Thinking controls accepted (`200 OK`): `enable_thinking`, `reasoning_effort` (`low`/`medium`/`high`/`xhigh`), `thinking_budget` (int tokens; Ignis appends a clean close nudge when hit), `preserve_thinking`, `chat_template_kwargs`.
- Built-in reasoning loop guard active in Ignis (reports `rewound_tokens` in usage).
- Lane admission extension field: `class` (`"interactive"` default or `"agent"`).

### 3. Native System One (`POST /v1/systemone` / `/v1/decide`)
- **Solo (0–1 lanes busy)**: `200 OK` in `~511–845 ms`, `output_tokens: 0`.
  - Supports batched `choice` (returns `choice`, `probabilities`, `confidence`), `score` (returns expected `score`, `legend`, `probabilities`, `confidence`), `noul` (returns `noul` float in `[0, 1]`), plus `number`, `scalar`, `point`, `box`.
  - Note: `locate` is unavailable on this artifact (no calibrated locate heads).
- **Under full 2-lane saturation (2 concurrent chats active)**: Returns HTTP `200` with per-question error payload:
  ```json
  {"type": "error", "code": "engine_full", "message": "the engine could not admit this question (all lanes in use)"}
  ```
  **Consequence**: `DecisionEngine` MUST detect per-question `type == "error"` / `code == "engine_full"` (not just HTTP 503!) and overflow transparently to `JevApiBackend`.

### 4. Structured Outputs vs. Forced `tool_choice`
- `response_format: {"type": "json_schema", ...}` → **HTTP `400`**:
  `"response_format: structured output is not served, this server returns plain text only; send {\"type\": \"text\"} or omit it (GitHub #287)"`
- Forced named `tool_choice: {"type": "function", "function": {"name": "emit_contract"}}` with `enable_thinking: false` → **HTTP `200`** in `1,602 ms`, returning complete parsed `tool_calls[0].function.arguments` JSON cleanly.
  **Consequence**: Use forced named `tool_choice` + Pydantic v2 validation (1 repair retry) for `contract.json` and any structured extraction.

### 5. Local Sandbox & Libraries
- `docker` / `podman`: Not installed.
- `/usr/bin/bwrap`: **Verified live** (`bwrap --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --ro-bind /bin /bin --unshare-net --unshare-pid --proc /proc --dev /dev --tmpfs /tmp --die-with-parent -- /usr/bin/python3 ...` → exit 0, PID 2).
- Optional Jev credentials file supported: `~/.jive/.env` (keys: `JEV_API_TOKEN`, `JEV_BASE_URL`, `JEV_MODEL`; values never logged).
