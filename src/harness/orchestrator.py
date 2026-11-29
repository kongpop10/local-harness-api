import json
import time
from datetime import UTC, datetime
from typing import Any

from harness.config import Settings
from harness.constraint_compiler import (
    ConstraintCompiler,
    ConstraintContract,
    write_contract_and_checks,
)
from harness.decisions import (
    ChoiceQ,
    DecisionEngine,
    NoulQ,
    build_ingress_triage_questions,
    difficulty_to_ignis_controls,
)
from harness.lane_scheduler import LanePriority, LaneScheduler
from harness.retrieval import RetrievalEngine
from harness.safety import SafetyGate
from harness.sandbox import BwrapSandbox
from harness.stream_mux import ReasoningMode, StreamMux
from harness.tool_router import ToolRouter
from harness.upstream import IgnisClient
from harness.verifier import DualVerifier, VerificationReport
from harness.workspace import RunWorkspace

MAX_REPAIR_CYCLES = 3
MAX_SOLVER_TURNS = 5


def _add_usage(total: dict[str, int], delta_usage: dict[str, Any]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = delta_usage.get(key)
        if isinstance(val, int | float):
            total[key] = total.get(key, 0) + int(val)


def has_client_tool_loop(payload: dict[str, Any]) -> bool:
    """Return True when an outer harness is driving its own OpenAI tool-calling loop."""
    tools = payload.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        return True
    tool_choice = payload.get("tool_choice")
    if tool_choice not in (None, "none"):
        return True
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "tool" or msg.get("tool_calls"):
                return True
    return False


def _extract_user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("text")
                )
    return ""


def _recent_context_summary(messages: list[dict[str, Any]]) -> str:
    tail = messages[-4:]
    parts: list[str] = []
    for m in tail:
        role = m.get("role", "user")
        txt = m.get("content")
        if isinstance(txt, list):
            txt = " ".join(str(p.get("text", "")) for p in txt if isinstance(p, dict))
        parts.append(f"{role.upper()}: {str(txt or '')[:600]}")
    return "\n".join(parts)


class HarnessOrchestrator:
    """Adaptive request controller for local:auto and local:auto+debug."""

    def __init__(
        self,
        *,
        settings: Settings,
        upstream: IgnisClient,
        decision_engine: DecisionEngine,
        lane_scheduler: LaneScheduler,
        sandbox: BwrapSandbox,
        safety_gate: SafetyGate,
        retrieval: RetrievalEngine,
        tool_router: ToolRouter,
        compiler: ConstraintCompiler,
        verifier: DualVerifier,
    ) -> None:
        self._settings = settings
        self._upstream = upstream
        self._decisions = decision_engine
        self._lanes = lane_scheduler
        self._sandbox = sandbox
        self._safety = safety_gate
        self._retrieval = retrieval
        self._tool_router = tool_router
        self._compiler = compiler
        self._verifier = verifier

    async def run_passthrough(
        self,
        payload: dict[str, Any],
        mux: StreamMux,
    ) -> None:
        """Direct normalized stream from Ignis :8080 with barrier open."""
        mux.open_barrier()
        last_finish = "stop"
        last_usage: dict[str, Any] | None = None

        async def _on_retry(attempt: int, delay: float) -> None:
            mux.set_waiting(f"Ignis lanes busy (retry #{attempt}, {delay:.1f}s)")

        async for delta in self._upstream.stream_chat(
            payload, priority=LanePriority.INTERACTIVE, preserve_thinking=True, on_retry=_on_retry
        ):
            mux.set_waiting(None)
            if delta.reasoning:
                mux.emit_solver_reasoning(delta.reasoning)
            if delta.content:
                mux.emit_content(delta.content)
            if delta.tool_calls:
                mux.emit_tool_calls(delta.tool_calls)
            if delta.finish_reason:
                last_finish = delta.finish_reason
            if delta.usage:
                last_usage = delta.usage
        mux.finish(finish_reason=last_finish, usage=last_usage)

    async def run_auto(
        self,
        payload: dict[str, Any],
        mux: StreamMux,
        *,
        debug: bool = False,
    ) -> str | None:
        """Execute full adaptive Decision-Plane harness; returns task_id if non-passthrough."""
        messages = payload.get("messages") or []
        user_prompt = _extract_user_prompt(messages)
        client_rf = payload.get("response_format")
        has_client_schema = isinstance(client_rf, dict) and client_rf.get("type") in (
            "json_object",
            "json_schema",
        )

        # 1. Single batched Ingress Triage call
        triage_state = f"USER_PROMPT: {user_prompt[:3000]}\n\nRECENT_TURNS:\n{_recent_context_summary(messages)}"
        triage = await self._decisions.decide(
            triage_state,
            build_ingress_triage_questions(),
            stage="ingress",
            escalate_dead_band=False,
        )

        pipeline = triage.answers["pipeline"].choice or "verified"
        pipe_conf = triage.answers["pipeline"].confidence or 0.0
        diff_score = triage.answers["difficulty"].score or 1.0
        needs_retrieval = triage.answers["needs_retrieval"].noul or 0.0
        needs_sandbox = triage.answers["needs_sandbox"].noul or 0.0
        dense_constraints = triage.answers["dense_constraints"].noul or 0.0

        controls = difficulty_to_ignis_controls(diff_score)
        mux.emit_telemetry(
            "Decision Plane",
            (
                f"route={pipeline} ({pipe_conf:.2f}, {triage.backend}/{triage.route_reason}) | "
                f"difficulty={diff_score:.1f}/3 ({controls['reasoning_effort']}, "
                f"budget={controls['thinking_budget']}) | sandbox={needs_sandbox:.2f} | "
                f"retrieval={needs_retrieval:.2f} | constraints={dense_constraints:.2f}"
            ),
        )

        # Short-circuit trivial chat directly to :8080 with zero verification overhead
        if (
            pipeline == "passthrough"
            and not has_client_schema
            and dense_constraints < 0.65
            and needs_sandbox < 0.65
            and needs_retrieval < 0.65
        ):
            passthrough_payload = {
                **payload,
                "reasoning_effort": controls["reasoning_effort"],
                "thinking_budget": controls["thinking_budget"],
            }
            await self.run_passthrough(passthrough_payload, mux)
            return None

        # 2. Initialize isolated run workspace
        ws = RunWorkspace(self._settings.data_dir).ensure()
        RunWorkspace.prune_old_runs(self._settings.data_dir, self._settings.max_run_history)
        state_record: dict[str, Any] = {
            "task_id": ws.task_id,
            "created_at": datetime.now(UTC).isoformat(),
            "model": payload.get("model", "local:auto"),
            "pipeline": pipeline,
            "triage": {k: v.model_dump() for k, v in triage.answers.items()},
            "controls": controls,
            "repair_iterations": 0,
            "allow_exit": False,
        }
        ws.write_json(ws.state_path, state_record)
        ws.write_json(ws.evidence_path, [])

        # 3. Compile Constraint Contract via forced tool_choice (enable_thinking=False)
        t_comp = time.perf_counter()
        contract = await self._compiler.compile(
            user_prompt,
            client_response_format=client_rf if has_client_schema else None,
            requires_citations_hint=(needs_retrieval >= 0.65),
            requires_science_hint=(needs_sandbox >= 0.65),
        )
        write_contract_and_checks(ws, contract)
        mux.emit_telemetry(
            "Constraint Compiler",
            (
                f"compiled {len(contract.hard_constraints)} hard checks, "
                f"{len(contract.soft_constraints)} soft rules "
                f"({time.perf_counter() - t_comp:.2f}s)"
            ),
        )

        # 4. Select <=6 active tools via ToolRouter
        allowed_tool_names = {"submit_artifact", "workspace_fs"}
        if (
            needs_sandbox >= 0.45
            or contract.requires_science_script
            or pipeline == "science_grounded"
            or len(contract.hard_constraints) >= 2
        ):
            allowed_tool_names.add("run_python")
        if needs_retrieval >= 0.45 or contract.requires_citations:
            allowed_tool_names.update({"search_academic", "fetch_document"})

        active_tools = await self._tool_router.select_tools(
            triage_state,
            self._decisions,
            task_id=ws.task_id,
            allowed_names=allowed_tool_names,
        )
        openai_tools = [t.to_openai_tool() for t in active_tools]

        # 5. Build prefix-stable solver messages (pin static instructions + contract.json at index 0)
        ctx_cap = self._lanes.recommended_context_budget()
        pinned_system = self._build_pinned_system_prompt(contract, ctx_cap)
        solver_messages: list[dict[str, Any]] = [
            {"role": "system", "content": pinned_system},
            *[m for m in messages if m.get("role") != "system"],
        ]

        raw_tool_logs: list[str] = []
        last_report: VerificationReport | None = None
        last_usage: dict[str, Any] = {}
        repeated_tool_errors: dict[str, int] = {}

        # 6. Bounded solver + verification repair loop (max 3 repair passes)
        for repair_idx in range(MAX_REPAIR_CYCLES + 1):
            state_record["repair_iterations"] = repair_idx
            ws.write_json(ws.state_path, state_record)

            is_patch_only = bool(
                repair_idx > 0
                and last_report is not None
                and not any(c.id.startswith("H_SCIENCE") for c in last_report.failed_checks)
            )
            candidate_text = await self._run_solver_pass(
                ws=ws,
                solver_messages=solver_messages,
                openai_tools=openai_tools,
                controls=controls,
                mux=mux,
                raw_tool_logs=raw_tool_logs,
                repeated_tool_errors=repeated_tool_errors,
                last_usage=last_usage,
                debug=debug,
                allow_retrieval=(repair_idx == 0),
                force_submit_only=is_patch_only,
            )
            ws.write_artifact(candidate_text)

            # Dual Verification Gate (Gate 1 deterministic + Gate 2 3-band/critic)
            mux.set_waiting("running verification gates")
            report = await self._verifier.verify(
                ws,
                user_prompt,
                contract,
                raw_tool_logs=raw_tool_logs,
                task_id=ws.task_id,
            )
            mux.set_waiting(None)
            last_report = report

            if report.gate1_pass:
                mux.emit_telemetry("Gate 1", "deterministic audit PASS")
            else:
                mux.emit_telemetry(
                    "Gate 1",
                    f"FAIL ({len(report.failed_checks)} checks: "
                    f"{', '.join(c.id for c in report.failed_checks)})",
                )

            if report.gate2_pass is True:
                critic_note = f", critic audited {len(report.critic_items)}" if report.critic_invoked else ""
                mux.emit_telemetry("Gate 2", f"3-band audit PASS{critic_note}")
            elif report.gate2_pass is False:
                mux.emit_telemetry(
                    "Gate 2",
                    f"FAIL ({', '.join(c.id for c in report.failed_checks)})",
                )

            if report.allow_exit:
                state_record["allow_exit"] = True
                ws.write_json(ws.state_path, state_record)
                mux.open_barrier()
                mux.emit_content(candidate_text)
                mux.finish(finish_reason="stop", usage=last_usage or None)
                return ws.task_id

            if repair_idx < MAX_REPAIR_CYCLES:
                diff_lines = "\n".join(
                    f"- [{c.id}] ({c.gate}): {c.reason}"
                    + (f" | Hint: {c.repair_hint}" if c.repair_hint else "")
                    for c in report.failed_checks
                )
                mux.emit_telemetry(
                    "Repair",
                    f"pass {repair_idx + 1}/{MAX_REPAIR_CYCLES} targeting "
                    f"{', '.join(c.id for c in report.failed_checks)}",
                )
                solver_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Verification failed (repair pass {repair_idx + 1}/{MAX_REPAIR_CYCLES}). "
                            "Fix ONLY the failing checks below and call submit_artifact again:\n"
                            f"{diff_lines}"
                        ),
                    }
                )

        # 7. Circuit breaker exhausted: emit explicit failure ledger + partial artifact with warning
        ledger = "\n".join(
            f"- [{c.id}] ({c.gate}): {c.reason}"
            for c in (last_report.failed_checks if last_report else [])
        )
        mux.emit_telemetry(
            "Circuit Breaker",
            f"max {MAX_REPAIR_CYCLES} repairs reached; releasing partial artifact with ledger:\n{ledger}",
        )
        warning_banner = (
            "> **Verification Warning**: Automated verification did not fully pass after "
            f"{MAX_REPAIR_CYCLES} repair cycles (task `{ws.task_id}`). Unresolved checks:\n"
            + "\n".join(
                f"> - `{c.id}`: {c.reason}"
                for c in (last_report.failed_checks if last_report else [])
            )
            + "\n\n"
        )
        mux.open_barrier()
        mux.emit_content(warning_banner + ws.read_artifact())
        mux.finish(finish_reason="stop", usage=last_usage or None)
        return ws.task_id

    async def _run_solver_pass(
        self,
        *,
        ws: RunWorkspace,
        solver_messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        controls: dict[str, Any],
        mux: StreamMux,
        raw_tool_logs: list[str],
        repeated_tool_errors: dict[str, int],
        last_usage: dict[str, Any],
        debug: bool,
        allow_retrieval: bool = True,
        force_submit_only: bool = False,
    ) -> str:
        """Multi-turn solver loop; releases LaneScheduler slot during every tool execution."""
        cur_controls = dict(controls)
        if force_submit_only:
            cur_controls["thinking_budget"] = min(cur_controls["thinking_budget"], 1024)
        last_text = ""
        retrieval_calls = 0 if allow_retrieval else 99

        for turn in range(1, MAX_SOLVER_TURNS + 1):
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            async def _on_retry(attempt: int, delay: float) -> None:
                mux.set_waiting(f"Ignis lanes busy (retry #{attempt}, {delay:.1f}s)")

            ev_count = len(ws.read_json(ws.evidence_path, default=[]) or [])
            has_python = any(t["function"]["name"] == "run_python" for t in openai_tools)
            retrieval_done_only_synth = (ev_count >= 2 and retrieval_calls >= 2 and not has_python)
            if turn == MAX_SOLVER_TURNS or force_submit_only or retrieval_done_only_synth:
                turn_tools = [
                    t for t in openai_tools if t["function"]["name"] == "submit_artifact"
                ]
                turn_tool_choice: Any = (
                    {"type": "function", "function": {"name": "submit_artifact"}}
                    if turn_tools
                    else "auto"
                )
            elif ev_count >= 2 or retrieval_calls >= 2:
                turn_tools = [
                    t
                    for t in openai_tools
                    if t["function"]["name"] not in ("search_academic", "fetch_document")
                ]
                turn_tool_choice = "auto"
            else:
                turn_tools = openai_tools
                turn_tool_choice = "auto"

            # Stream solver turn (lane held ONLY during this upstream stream!)
            turn_usage: dict[str, Any] = {}
            async for delta in self._upstream.stream_chat(
                {
                    "messages": solver_messages,
                    "tools": turn_tools,
                    "tool_choice": turn_tool_choice,
                    "reasoning_effort": cur_controls["reasoning_effort"],
                    "thinking_budget": cur_controls["thinking_budget"],
                    "max_tokens": cur_controls["max_tokens"],
                },
                priority=LanePriority.INTERACTIVE,
                preserve_thinking=True,
                on_retry=_on_retry,
            ):
                mux.set_waiting(None)
                if delta.reasoning:
                    reasoning_parts.append(delta.reasoning)
                    mux.emit_solver_reasoning(delta.reasoning)
                if delta.content:
                    content_parts.append(delta.content)
                if delta.tool_calls:
                    tool_calls.extend(delta.tool_calls)
                if delta.usage:
                    turn_usage = dict(delta.usage)
            if turn_usage:
                _add_usage(last_usage, turn_usage)

            # Lane slot is now RELEASED for all tool/sandbox/retrieval/watchdog work
            assistant_text = "".join(content_parts).strip()
            assistant_reasoning = "".join(reasoning_parts)
            if assistant_text:
                last_text = assistant_text

            asst_msg: dict[str, Any] = {"role": "assistant", "content": assistant_text}
            if assistant_reasoning:
                asst_msg["reasoning_content"] = assistant_reasoning
            if tool_calls:
                asst_msg["tool_calls"] = tool_calls
            solver_messages.append(asst_msg)

            # Stop-hook interception: direct text with no tool call goes to verification gates
            if not tool_calls:
                return last_text

            submitted_content: str | None = None
            any_tool_error = False

            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                tc_id = str(tc.get("id") or f"call_{turn}")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except (json.JSONDecodeError, TypeError):
                    args = {}

                if name == "submit_artifact":
                    submitted_content = str(args.get("content") or last_text)
                    solver_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": "Artifact received; running Gate 1 + Gate 2 verification.",
                        }
                    )
                    continue

                if name in ("search_academic", "fetch_document"):
                    ev_now = len(ws.read_json(ws.evidence_path, default=[]) or [])
                    if retrieval_calls >= 2 and ev_now >= 2:
                        obs = json.dumps(
                            {
                                "error": "Retrieval cap reached; synthesize using existing [E#] items and call submit_artifact.",
                                "available_ids": [
                                    e.get("id")
                                    for e in (ws.read_json(ws.evidence_path, default=[]) or [])
                                ],
                            }
                        )
                        had_err = True
                        solver_messages.append(
                            {"role": "tool", "tool_call_id": tc_id, "content": obs}
                        )
                        continue
                    retrieval_calls += 1

                obs, had_err = await self._execute_tool(
                    ws=ws, name=name, args=args, mux=mux, debug=debug
                )
                raw_tool_logs.append(f"TOOL {name} (err={had_err}):\n{obs[:1500]}")
                if had_err:
                    any_tool_error = True
                    repeated_tool_errors[name] = repeated_tool_errors.get(name, 0) + 1
                solver_messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs})

            if submitted_content is not None:
                return submitted_content

            # Mid-loop Decision Plane tool-failure watchdog (after 2nd repeated failure or turn 4)
            should_watch = (turn % 4 == 0) or (
                any_tool_error and any(cnt >= 2 for cnt in repeated_tool_errors.values())
            )
            if should_watch and turn < MAX_SOLVER_TURNS:
                action = await self._run_watchdog(ws, raw_tool_logs, turn)
                mux.emit_telemetry("Watchdog", f"turn={turn} -> action={action}")
                if action == "abort_with_ledger":
                    return last_text
                if action == "raise_effort":
                    cur_controls["reasoning_effort"] = "xhigh"
                    cur_controls["thinking_budget"] = max(cur_controls["thinking_budget"], 16384)
                elif action == "pivot_strategy":
                    solver_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Loop watchdog detected repeated tool issues. Pivot strategy: "
                                "simplify your script/query and converge toward submit_artifact."
                            ),
                        }
                    )

        return last_text

    async def _execute_tool(
        self,
        *,
        ws: RunWorkspace,
        name: str,
        args: dict[str, Any],
        mux: StreamMux,
        debug: bool,
    ) -> tuple[str, bool]:
        if name == "run_python":
            code = str(args.get("code") or "")
            filename = str(args.get("filename") or "run_snippet.py")
            verdict = await self._safety.check_code(code, task_id=ws.task_id)
            if not verdict.allowed:
                mux.emit_telemetry("Safety Gate", verdict.reason)
                return json.dumps({"ok": False, "error": verdict.reason}), True

            mux.set_waiting(f"bwrap sandbox running {filename}")
            res = await self._sandbox.run_python_code(ws, code, filename=filename)
            mux.set_waiting(None)
            mux.emit_telemetry(
                "Sandbox",
                f"{filename} exit={res.exit_code} ({res.duration_ms:.0f}ms"
                + (", TIMED OUT" if res.timed_out else "")
                + ")",
            )
            if debug:
                mux.emit_debug("Sandbox Output", (res.stdout or res.stderr)[:800])
            obs = json.dumps(
                {
                    "ok": res.ok,
                    "exit_code": res.exit_code,
                    "timed_out": res.timed_out,
                    "stdout": res.stdout[:4000],
                    "stderr": res.stderr[:2000],
                }
            )
            return obs, (not res.ok)

        if name == "workspace_fs":
            action = str(args.get("action") or "list")
            rel = str(args.get("path") or ".")
            try:
                if action == "list":
                    files = sorted(
                        str(p.relative_to(ws.root))
                        for p in (*ws.workspace_dir.rglob("*"), *ws.tests_dir.rglob("*"))
                        if p.is_file()
                    )
                    return json.dumps({"files": files}), False
                target = ws.resolve_workspace_file(rel)
                if action == "read":
                    if not target.is_file():
                        return json.dumps({"error": f"File not found: {rel}"}), True
                    return target.read_text(encoding="utf-8", errors="replace")[:6000], False
                if action == "write":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(args.get("content") or ""), encoding="utf-8")
                    return json.dumps({"ok": True, "path": rel}), False
            except ValueError as exc:
                return json.dumps({"error": str(exc)}), True
            return json.dumps({"error": f"Unknown action: {action}"}), True

        if name == "search_academic":
            query = str(args.get("query") or "")
            max_r = min(8, max(1, int(args.get("max_results") or 4)))
            mux.set_waiting(f"searching academic sources for '{query[:40]}'")
            cands = await self._retrieval.search_academic(query, max_results=max_r)
            kept = await self._retrieval.filter_and_store(ws, query, cands, task_id=ws.task_id)
            mux.set_waiting(None)
            mux.emit_telemetry(
                "Retrieval",
                f"searched '{query[:40]}' -> {len(cands)} candidates, {len(kept)} kept "
                f"({', '.join(e.id for e in kept) or 'none'})",
            )
            all_ev = ws.read_json(ws.evidence_path, default=[]) or []
            return json.dumps(
                {
                    "kept": [e.model_dump() for e in kept],
                    "total_evidence_count": len(all_ev),
                    "hint": (
                        "Sufficient sources stored; cite [E#] IDs and call submit_artifact now."
                        if len(all_ev) >= 3
                        else ""
                    ),
                },
                ensure_ascii=False,
            ), False

        if name == "fetch_document":
            source = str(args.get("source") or "")
            query = str(args.get("query") or source)
            mux.set_waiting(f"fetching document {source[:50]}")
            cands = await self._retrieval.fetch_document(source)
            kept = await self._retrieval.filter_and_store(ws, query, cands, task_id=ws.task_id)
            mux.set_waiting(None)
            mux.emit_telemetry(
                "Retrieval",
                f"fetched '{source[:50]}' -> {len(kept)} evidence chunks kept",
            )
            return json.dumps([e.model_dump() for e in kept], ensure_ascii=False), (len(cands) == 0)

        return json.dumps({"error": f"Unknown tool: {name}"}), True

    async def _run_watchdog(
        self, ws: RunWorkspace, raw_tool_logs: list[str], turn: int
    ) -> str:
        state = f"TURN: {turn}\nRECENT_TOOL_LOGS:\n" + "\n---\n".join(raw_tool_logs[-4:])[:3000]
        res = await self._decisions.decide(
            state,
            {
                "loop_action": ChoiceQ(
                    instructions="Select the best next controller action for this solver loop.",
                    criteria={
                        "continue": "Solver is making clear progress; keep going.",
                        "pivot_strategy": "Solver is repeating errors; inject a pivot hint.",
                        "raise_effort": "Problem is harder than expected; escalate reasoning effort.",
                        "abort_with_ledger": "Unrecoverable loop; stop and emit best partial artifact.",
                    },
                ),
                "made_progress": NoulQ(
                    instructions="Did the recent tool calls produce genuinely new verified progress?"
                ),
            },
            task_id=ws.task_id,
            stage="watchdog",
            escalate_dead_band=False,
        )
        return res.answers["loop_action"].choice or "continue"

    @staticmethod
    def _build_pinned_system_prompt(contract: ConstraintContract, ctx_cap: int) -> str:
        contract_blob = json.dumps(contract.model_dump(), indent=2, ensure_ascii=False)
        return (
            "You are operating inside a verified neuro-symbolic harness.\n"
            f"Working context budget: <= {ctx_cap} tokens.\n"
            "Rules:\n"
            "1. Satisfy EVERY hard and soft constraint in CONTRACT below.\n"
            "2. If requires_science_script=true, write and run tests/verify_science.py via "
            "run_python using SymPy/Pint/NumPy/SciPy to verify equations and units.\n"
            "3. If citing external sources, run 1-2 retrieval calls, prefer [E#] items that include "
            "substantive abstracts/findings, base EVERY claim citing [E#] strictly on that record's "
            "stored excerpt without adding uncited facts, and call submit_artifact promptly.\n"
            "4. When ready, call submit_artifact(content=...) with the complete final answer.\n\n"
            f"CONTRACT:\n{contract_blob}"
        )

    def resolve_reasoning_mode(self, model: str) -> ReasoningMode:
        if model == "local:auto+debug":
            return "verbose"
        return self._settings.default_reasoning_mode
