# Constraint Compiler, `bwrap` Sandbox & Grounded Retrieval Spec

## 1. Per-Run Workspace (`src/harness/workspace.py`)

Every non-passthrough request creates an isolated directory `data/runs/{task_id}/`:
```text
data/runs/{task_id}/
├── state.json                  # Unified versioned run ledger
├── contract.json               # Compiled Hard + Soft constraints
├── evidence_store.json         # Compacted verbatim excerpts + source IDs
├── verification_report.json    # Gate 1 + Gate 2 outcomes & probabilities
├── artifact.md                 # Candidate final output submitted by solver
├── tests/
│   ├── check_constraints.py    # Generated deterministic hard-constraint suite
│   └── verify_science.py       # Solver-written SymPy/Pint/SciPy verification script
└── workspace/                  # Writable scratch directory mounted into bwrap
```
Retention: keep last `MAX_RUN_HISTORY` runs (default `200`, configurable in `.env`) to protect disk space.

---

## 2. Constraint Compiler (`src/harness/constraint_compiler.py`)

Runs when ingress Decision Plane flags `dense_constraints >= 0.65` OR `pipeline in {"verified", "science_grounded"}` (also automatically captures client-supplied `response_format` JSON schemas if present).

### Forced `tool_choice` Extraction (Ignis Compatibility)
Because Ignis v0.9.6 returns HTTP 400 on `response_format: json_schema`, the compiler calls `:8080/v1/chat/completions` with:
- `enable_thinking: false` (fast ~1.6s extraction)
- `preserve_thinking: false`
- `tools: [emit_contract]` + `tool_choice: {"type": "function", "function": {"name": "emit_contract"}}`
- Validates `tool_calls[0].function.arguments` via Pydantic v2 `ConstraintContract` (1 corrective retry if JSON/schema invalid; falls back to soft-only contract if still unparseable rather than crashing the request).

### `ConstraintContract` Schema
```json
{
  "hard_constraints": [
    {
      "id": "H1",
      "kind": "word_limit | char_limit | regex_must_match | regex_forbidden | json_schema | required_headings | exact_count | custom_python",
      "description": "Output strictly under 600 words",
      "params": {"max_words": 600}
    }
  ],
  "soft_constraints": [
    {
      "id": "S1",
      "rule": "Maintain journal-ready technical register without unsupported speculation"
    }
  ],
  "requires_citations": true,
  "requires_science_script": true
}
```
Deterministic compiler translates built-in `hard_constraints` kinds directly into standard Python `assert` checks inside `tests/check_constraints.py` (no arbitrary untrusted LLM code executed outside `bwrap`; even `custom_python` checks execute strictly inside `bwrap`).

---

## 3. Bounded Solver Loop (`src/harness/orchestrator.py`)

1. **KV-Cache Prefix Stability**: Pin static harness system instructions + serialized `contract.json` verbatim in `messages[0]` so every tool turn and repair pass reuses Ignis's KV prefix (`cached_tokens`).
2. **Active Tool Cap (≤6 tools)**: Selected by `tool_router.py` from:
   - `run_python` (executes Python in `bwrap` with SymPy/Pint/NumPy/SciPy)
   - `workspace_fs` (read/write files strictly inside `data/runs/{task_id}/workspace` and `tests/verify_science.py`)
   - `search_academic` (arXiv / Crossref / Semantic Scholar)
   - `fetch_document` (URL / PDF text + optional Ignis vision page extract)
   - `read_local_doc` (read-only allowed local paths when explicitly provided by user)
   - `submit_artifact` *(always included — Stop-Hook terminator)*
3. **Stop-Hook Interception**: Direct text completion without `submit_artifact` is intercepted in `verified`/`science_grounded` modes — the harness writes the candidate to `artifact.md` and still enforces Gate 1 + Gate 2 before opening the `StreamMux` content barrier.
4. **Loop Controls**:
   - Token-level loops: delegated to Ignis's built-in loop guard + `thinking_budget`.
   - Tool-level loops: after **2nd repeated tool error** or **4th turn**, query Decision Plane `loop_action` (`continue | pivot_strategy | raise_effort | abort_with_ledger`).
   - Repair cap: `MAX_REPAIR_CYCLES = 3`. On repair, feed ONLY the minimal failing diff + exact verifier traceback + failing rule IDs.

---

## 4. `bwrap` Neuro-Symbolic Sandbox (`src/harness/sandbox.py`)

Verified live on this Pop!_OS workstation (`/usr/bin/bwrap`).

### Invocation Contract (Verified Live with `uv` `.venv`)
Note: `uv` manages a standalone CPython via a two-step symlink (`.venv/bin/python -> .../cpython-3.13-linux-x86_64-gnu/... -> .../cpython-3.13.14-linux-x86_64-gnu/...`). Bind the resolved Python root read-only, recreate the intermediate symlink (when `py_link_root != py_real_root`), and bind `.venv` at its real host path so `pyvenv.cfg` resolves cleanly:
```bash
bwrap \
  --unshare-all \
  --die-with-parent \
  --new-session \
  --ro-bind /usr /usr \
  --ro-bind /lib /lib \
  --ro-bind /lib64 /lib64 \
  --ro-bind /bin /bin \
  --ro-bind <py_real_root> <py_real_root> \
  --symlink <py_real_root> <py_link_root> \
  --ro-bind <venv_path> <venv_path> \
  --bind <run_dir>/workspace /workspace \
  --ro-bind <run_dir>/tests /tests \
  --ro-bind <run_dir>/artifact.md /artifact.md \
  --proc /proc --dev /dev --tmpfs /tmp \
  --chdir /workspace \
  --setenv PATH <venv_path>/bin:/usr/bin:/bin \
  --setenv HOME /tmp \
  --setenv PYTHONDONTWRITEBYTECODE 1 \
  -- <venv_path>/bin/python -I <script>
```
(`--unshare-all` disables network, PID, IPC, UTS, and user namespaces in one flag.)
- **Resource limits** (applied inside child `preexec` or wrapper before running user script):
  - `RLIMIT_AS`: `2 GiB` (`SANDBOX_MAX_MEM_MB=2048`)
  - `RLIMIT_CPU`: `20 s` (`SANDBOX_CPU_SEC=20`)
  - `RLIMIT_FSIZE`: `32 MiB`
  - Async wall-clock timeout: `30 s` (`SANDBOX_TIMEOUT_SEC=30`) with process-group SIGKILL.
- **Preloaded libraries**: `sympy`, `pint`, `numpy`, `scipy`, `pytest`.
- **Stdout/stderr truncation**: Cap returned observation at `8,192` chars in active prompt while persisting full logs under `data/runs/{task_id}/logs/`.

---

## 5. Non-Interactive Safety Gate (`src/harness/safety.py`)

Runs before executing any model-generated Python/command in the sandbox:
1. Fast static denylist check (e.g., attempts to escape `/workspace`, access `/proc/self/environ`, fork bombs, raw socket/subprocess exfil patterns).
2. Batched Decision Plane check (`stage="safety"`):
   - `requires_user_approval` (`NoulQ`): Command attempts destructive mutations, credential access, privilege escalation, or external side effects beyond isolated workspace computation.
   - `blast_radius` (`ScoreQ`, `0..3`): `0=Read/pure math`, `1=Workspace scratch write`, `2=Broad filesystem/state change`, `3=Irreversible host/network impact`.
3. **Non-interactive policy**:
   - If `requires_user_approval >= 0.70` OR `blast_radius >= 2.0` → **deny immediately** (`allowed=False`), emit `[Safety Gate] blocked risky script (...)` to `delta.reasoning_content`, and return a structured tool error so the solver rewrites safely without hanging the HTTP client.

---

## 6. Grounded Retrieval & Evidence Store (`src/harness/retrieval.py`)

Enabled when `needs_retrieval >= 0.65` or `pipeline == "science_grounded"`.

- **Zero-key sources (default)**:
  1. `arXiv` Atom API (`export.arxiv.org/api/query`)
  2. `Crossref` REST API (`api.crossref.org/works`)
  3. `Semantic Scholar` Graph API (`api.semanticscholar.org/graph/v1/paper/search`, optional API key header if set)
  4. Direct HTTP/HTTPS URL & PDF fetcher (`httpx` + `pymupdf`)
  5. Local read-only document loader (strictly allowlisted paths/user-referenced files)
- **Pluggable Web Search slot**: `WEB_SEARCH_PROVIDER=none|tavily|brave|searxng` + `WEB_SEARCH_API_KEY` / `SEARXNG_URL` in `.env` (no-op when `none`).
- **PDF & Vision Compaction**:
  - Extract clean page text with `pymupdf`.
  - If a page has low text density or dense equation/table figures (`VISION_PDF_FALLBACK=true`), render up to 4 relevant pages to PNG (`150 DPI`) and send to DaisyRose's Ignis vision tower (`class="agent"` when bursting or foreground lane) to transcribe formulas/tables verbatim.
  - Score candidate passages via a single batched Decision Plane call (`relevance: ScoreQ`, `keep: NoulQ`); persist only kept verbatim excerpts into `evidence_store.json`:
    ```json
    [
      {
        "id": "E1",
        "source": "arxiv:2401.12345 (p. 4, Eq. 12)",
        "url": "https://arxiv.org/abs/2401.12345",
        "excerpt": "Exact verbatim snippet or extracted LaTeX equation",
        "verified_by_script": false
      }
    ]
    ```
  - Discard raw full-paper text from active solver context after compaction to protect the 311K shared KV pool.
