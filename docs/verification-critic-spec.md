# Dual Verification Gate, Fresh Critic & Deployment Spec

## 1. Gate 1 — Deterministic Audit (`src/harness/verifier.py`)

Runs inside `bwrap` immediately when the solver invokes `submit_artifact` (or attempts direct completion in `verified`/`science_grounded` mode):
1. **Hard constraints (`tests/check_constraints.py`)**: Rerun from scratch against `artifact.md`. Any non-zero exit records exact `AssertionError` line & failure ID.
2. **Science verification (`tests/verify_science.py`)**: If `contract.requires_science_script` is true, require script presence and exit code `0` (SymPy/Pint/SciPy checks pass with zero uncaught exceptions).
3. **Citation presence audit**: Parse all `[E\d+]` tokens in `artifact.md`. Every cited ID MUST exist in `evidence_store.json`. If `contract.requires_citations` is true and `evidence_store.json` is non-empty, require ≥1 valid citation.

If Gate 1 fails → skip Gate 2 and bounce exact Gate 1 tracebacks straight to a targeted solver repair pass (saves latency).

---

## 2. Gate 2 — 3-Band Confidence Soft Verification

Runs only after Gate 1 passes. Sends **one batched `DecisionEngine.decide()` call** (`stage="verify_gate2"`) over `{original_prompt, contract.soft_constraints, evidence_store_used, raw_sandbox_stdout_and_exit_codes, artifact_md}`:
- One `NoulQ` per soft rubric item (`soft_S1`, `soft_S2`, ...): *"Does `artifact.md` satisfy this rubric requirement?"*
- One `NoulQ` per cited claim (`cite_E1`, ...): *"Is the claim citing `[E1]` in `artifact.md` strictly entailed by the verbatim excerpt stored for `E1`?"*
- One `NoulQ` (`task_actually_finished`): *"Based solely on the raw tool stdout, exit codes, and `artifact.md`, are all claimed calculations and checks actually verified with no fabricated results?"*

### 3-Band Gating Decision Table
| `noul` Probability $p$ | Verdict | Action |
|---|---|---|
| `p >= 0.85` | **PASS** | Mark passed immediately (~500ms total; zero generative critic latency). |
| `p <= 0.30` | **FAIL** | Mark failed immediately; send ONLY the failed rule IDs + evidence mismatch to solver repair. |
| `0.30 < p < 0.85` | **ESCALATE (Dead-Band)** | Step A: `CascadeDecisionBackend` checks Jev API (if allowed and not already Jev). Step B: If still in `(0.30, 0.85)`, escalate **ONLY those uncertain items** to the Fresh-Context Generative Critic. |

---

## 3. Fresh-Context Adversarial Critic

Invoked ONLY for unresolved dead-band items:
- Runs via `LaneScheduler` (uses idle-lane `class="agent"` burst if `active_requests == 1`, else foreground slot).
- **Strict context isolation**:
  - `preserve_thinking: false`
  - Zero prior solver chain-of-thought or multi-turn history.
  - Input contains ONLY: original prompt, uncertain criteria list, relevant raw sandbox stdout/exit codes, cited verbatim excerpts, and `artifact.md`.
- Uses forced `tool_choice` (`emit_critic_verdict`) returning:
  ```json
  {
    "pass": false,
    "failed_items": [
      {"id": "cite_E1", "reason": "Equation sign differs from E1 excerpt", "repair_hint": "Fix negative sign in Eq. 4"}
    ]
  }
  ```

---

## 4. Repair Loop & Circuit Breaker

- `MAX_REPAIR_CYCLES = 3`.
- Each repair turn appends ONLY the minimal failing Gate 1 traceback / Gate 2 failed item hints to the prefix-stable solver messages (preserving KV cache prefix).
- **On PASS**: Open `StreamMux` content barrier and release `artifact.md` to `delta.content`. Persist `verification_report.json` (`allow_exit: true`).
- **On 3-pass circuit breaker exhaustion**:
  1. Emit structured failure ledger into `delta.reasoning_content` listing passed vs unresolved check IDs.
  2. Open content barrier and stream `artifact.md` prefixed with a concise verification warning banner so the user gets the best partial output with zero masked errors.

---

## 5. Run Inspection (`GET /v1/runs/{task_id}`)

Returns JSON summary of `data/runs/{task_id}/`:
- `task_id`, `created_at`, `model`, `pipeline`, `repair_iterations`, `allow_exit`
- `contract`, `evidence_count`, `verification_report`, `decision_events` (queried from SQLite by `task_id`)
- Never exposes API keys or auth headers.

---

## 6. Workstation Deployment (`systemd --user` + Tailscale)

Service file (`deploy/local-harness-api.service`, copy to `~/.config/systemd/user/local-harness-api.service`):
- `After=network-online.target`
- `Wants=network-online.target`
- Launches `uv run python -m harness.server` binding `127.0.0.1:8092` + optional auto-discovered Tailscale IP (`<tailscale-ip>:8092`, and IPv6 if present).
- Resource guardrails matching workstation hygiene (`Nice=5`, `MemoryHigh=2G`, `MemoryMax=3G`, `Restart=on-failure`, `RestartSec=5`).
- Leaves the upstream Ignis server on `:8080` completely untouched.
