# Decision Plane & 2-Lane Concurrency Spec

## 1. Architecture Overview

No separate `:8081` System One worker is needed on this workstation. Instead, `DecisionEngine` runs a two-tier cascade backed by:
1. **Primary (`IgnisSystemOneBackend`)**: `POST http://127.0.0.1:8080/v1/systemone` targeting whichever model Ignis currently serves (omitting `model` unless `UPSTREAM_MODEL` is explicitly pinned), with **`enable_thinking: false`** (verified live: `0` extra VRAM, `0` extra RAM, `0` output tokens, fast non-thinking readout).
2. **Overflow & Escalation (`JevApiBackend`)**: Hosted TypeSafe Jev API (`POST {JEV_BASE_URL}/systemone`, default `https://api.typesafe.ai/v1/systemone`), reading `JEV_API_TOKEN`, `JEV_BASE_URL`, `JEV_MODEL` from `.env` or optional fallback `JEV_ENV_FILE=~/.jive/.env` (values never logged).

`CascadeDecisionBackend` (default when `DECISION_BACKEND=cascade`) routes every batched decision call as follows:
- If `privacy_local_only=True` or Jev credentials are unset → run strictly on `IgnisSystemOneBackend` (waiting on `LaneScheduler` if both lanes are busy).
- If `LaneScheduler.active_lanes >= 2` (fast-path detection before burning an Ignis round-trip) → route directly to `JevApiBackend` with `reason="lanes_saturated"`.
- Otherwise → call `IgnisSystemOneBackend`.
  - If any question returns `{"type": "error", "code": "engine_full"}` or HTTP 503/timeout → immediately retry those questions on `JevApiBackend` (`reason="engine_full_overflow"`).
  - If `escalate_dead_band=True` and any question lands in the uncertainty band → escalate **only those uncertain question IDs** to `JevApiBackend` (`reason="dead_band_escalation"`).

---

## 2. Protocol & Pydantic Schemas (`src/harness/decisions.py`)

```python
class ChoiceQ(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str]  # max 255 options

class ScoreQ(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str]       # 2..10 ordered levels

class NoulQ(BaseModel):
    type: Literal["noul"] = "noul"
    instructions: str

QuestionSpec = ChoiceQ | ScoreQ | NoulQ

class DecisionBand(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    ESCALATE = "ESCALATE"

class DecisionEngine(Protocol):
    async def decide(
        self,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        *,
        task_id: str | None = None,
        stage: str = "generic",
        privacy_local_only: bool = False,
        escalate_dead_band: bool = True,
    ) -> DecisionBatchResult: ...
```

### 3-Band Confidence Math
- **`noul`**: Returns probability $p \in [0, 1]$ (no separate `confidence` field).
  - Certainty $= \max(p, 1 - p)$.
  - `p >= NOUL_PASS_THRESHOLD` (default `0.85`) → `PASS`.
  - `p <= NOUL_FAIL_THRESHOLD` (default `0.30`) → `FAIL`.
  - `0.30 < p < 0.85` → `ESCALATE` (dead-band).
- **`choice` / `score`**: Uses returned `confidence` (or top probability if absent).
  - `confidence >= CHOICE_CONFIDENCE_THRESHOLD` (default `0.80`) → `PASS` (trusted winner/score).
  - Otherwise → `ESCALATE`.

---

## 3. Standard Batched Decision Schemas

### 3.1 Ingress Triage (`stage="ingress"`)
Runs once on every `local:auto` / `local:auto+debug` request over `USER_PROMPT` + last 2 turn summaries:
- `pipeline` (`ChoiceQ`):
  - `passthrough`: Casual chat, simple Q&A, quick rewrite with no strict constraints, math verification, or external citations needed.
  - `verified`: Multi-constraint formatting, structured writing, code/debugging requiring deterministic checks or strict verification.
  - `science_grounded`: Quantitative derivation, dimensional/unit analysis, literature citation, or scientific/engineering reasoning needing sandbox math and/or source retrieval.
- `difficulty` (`ScoreQ`, 4 levels `0..3`):
  - `0`: Trivial single-step recall or rewrite → `reasoning_effort="low"`, `thinking_budget=1024`, `max_tokens=2048`
  - `1`: Standard multi-step task → `reasoning_effort="medium"`, `thinking_budget=4096`, `max_tokens=6144`
  - `2`: Complex derivation, debugging, or multi-constraint synthesis → `reasoning_effort="high"`, `thinking_budget=8192`, `max_tokens=12288`
  - `3`: Research-grade analysis prone to subtle mathematical or factual errors → `reasoning_effort="xhigh"`, `thinking_budget=16384`, `max_tokens=20480`
- `needs_retrieval` (`NoulQ`): Requires citing external literature, current specs, or URLs/PDFs not safely recalled from memory.
- `needs_sandbox` (`NoulQ`): Requires executing Python (`SymPy`/`Pint`/`NumPy`/`SciPy`) or shell checks to verify math, units, or code.
- `dense_constraints` (`NoulQ`): Contains strict formatting, length, structural, schema, or negative constraints that benefit from compiled checks.

**Short-circuit rule**: If `pipeline == "passthrough"` AND `dense_constraints < 0.65` AND `needs_sandbox < 0.65` AND `needs_retrieval < 0.65`, bypass the harness and stream directly from `:8080`.

### 3.2 Dynamic Tool Pruning (`stage="tool_prune"`)
- Registry holds all available tools/skills; never pass >6 tools to DaisyRose 27B.
- If registry size ≤6 → pass directly.
- If >6 → single batched `NoulQ` / `ChoiceQ` call scoring tool descriptions against current task state; select top ≤5 domain tools + mandatory `submit_artifact` (cap strictly ≤6) plus explicit `"none"` fallback.

### 3.3 Loop Watchdog (`stage="watchdog"`)
Fires after **2nd repeated tool failure** or **4th solver turn** (Ignis handles token-level reasoning loops natively):
- `loop_action` (`ChoiceQ`): `continue`, `pivot_strategy`, `raise_effort`, `abort_with_ledger`.
- `made_progress` (`NoulQ`): Did the last 2 turns produce genuinely new verified evidence or fix a concrete error?

### 3.4 Safety Gate (`stage="safety"`) & Gate 2 Verification (`stage="verify_gate2"`)
Defined in `docs/constraint-sandbox-spec.md` and `docs/verification-critic-spec.md`.

---

## 4. Dynamic 2-Lane Scheduler (`src/harness/lane_scheduler.py`)

Ignis serves `2` decode lanes (`MAX_UPSTREAM_LANES=2`) and `311,360` KV tokens.

```python
class LanePriority(StrEnum):
    INTERACTIVE = "interactive"   # foreground user step (max 1 per client request)
    AGENT_BURST = "agent"         # optional lane-2 helper burst only when active_requests == 1
```

### Rules
1. `active_requests` tracks live in-flight client requests on `:8092`.
2. **Foreground acquire (`INTERACTIVE`)**: Each request acquires a semaphore slot (`max=2`), sets Ignis request field `"class": "interactive"`, executes **one** upstream LLM call, and releases immediately in `finally` before any `bwrap`/retrieval/Jev I/O.
3. **Idle-lane burst (`AGENT_BURST`)**: Helper tasks (e.g., compaction or parallel critic check) call `try_acquire_burst()`. Succeeds **only** if `active_requests == 1` and a 2nd lane slot is immediately free; tags request `"class": "agent"`. Otherwise runs serially after the foreground slot releases.
4. **External `:8080` contention (`503`)**: If Ignis returns HTTP `503` (e.g., direct `:8080` client holds a lane), retry with exponential jittered backoff (`0.4s → 0.8s → 1.6s → 3.0s`, max 60s wait) while `StreamMux` keeps the client SSE connection alive.
5. **Adaptive KV cap**: When `active_requests >= 2`, `Orchestrator` enforces a soft working-context budget of `128,000` tokens per request so two concurrent runs fit inside the `311K` VRAM KV pool without thrashing.

---

## 5. Telemetry Store (`data/decision_telemetry.sqlite`)

Async SQLite table (`WAL` mode):
```sql
CREATE TABLE IF NOT EXISTS decision_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    task_id TEXT,
    stage TEXT NOT NULL,
    backend TEXT NOT NULL,          -- ignis_systemone | jev_api
    route_reason TEXT NOT NULL,     -- primary | lanes_saturated | engine_full_overflow | dead_band_escalation
    state_sha256 TEXT NOT NULL,
    state_chars INTEGER NOT NULL,
    questions_json TEXT NOT NULL,
    answers_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    escalated INTEGER NOT NULL DEFAULT 0
);
```
Never store raw secrets or authorization headers.
