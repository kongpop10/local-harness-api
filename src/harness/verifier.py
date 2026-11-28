import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from harness.constraint_compiler import ConstraintContract
from harness.decisions import DecisionBand, DecisionEngine, NoulQ
from harness.lane_scheduler import LanePriority, LaneScheduler
from harness.sandbox import BwrapSandbox
from harness.upstream import IgnisClient
from harness.workspace import RunWorkspace

_CITATION_RE = re.compile(r"\[E(\d+)\]")


class FailedCheck(BaseModel):
    id: str
    gate: str
    reason: str
    repair_hint: str = ""


class VerificationReport(BaseModel):
    allow_exit: bool
    gate1_pass: bool
    gate2_pass: bool | None = None
    failed_checks: list[FailedCheck] = Field(default_factory=list)
    gate2_probabilities: dict[str, float] = Field(default_factory=dict)
    critic_invoked: bool = False
    critic_items: list[str] = Field(default_factory=list)


_EMIT_CRITIC_TOOL = {
    "type": "function",
    "function": {
        "name": "emit_critic_verdict",
        "description": "Report pass/fail verdict and targeted repair diffs for uncertain criteria.",
        "parameters": {
            "type": "object",
            "properties": {
                "passed": {"type": "boolean"},
                "failed_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "reason": {"type": "string"},
                            "repair_hint": {"type": "string"},
                        },
                        "required": ["id", "reason"],
                    },
                },
            },
            "required": ["passed", "failed_items"],
        },
    },
}


class CriticVerdict(BaseModel):
    passed: bool
    failed_items: list[dict[str, str]] = Field(default_factory=list)


class DualVerifier:
    """Gate 1 deterministic bwrap audit + Gate 2 3-band Decision Plane & stateless fresh critic."""

    def __init__(
        self,
        sandbox: BwrapSandbox,
        decision_engine: DecisionEngine,
        upstream: IgnisClient,
        lane_scheduler: LaneScheduler,
    ) -> None:
        self._sandbox = sandbox
        self._decisions = decision_engine
        self._upstream = upstream
        self._lanes = lane_scheduler

    async def verify(
        self,
        ws: RunWorkspace,
        original_prompt: str,
        contract: ConstraintContract,
        *,
        raw_tool_logs: list[str],
        task_id: str | None = None,
    ) -> VerificationReport:
        failures: list[FailedCheck] = []
        artifact = ws.read_artifact()
        evidence_list: list[dict[str, Any]] = ws.read_json(ws.evidence_path, default=[]) or []
        evidence_by_id = {str(e["id"]): e for e in evidence_list if "id" in e}

        # --- GATE 1: Deterministic Audit ---
        check_script = ws.tests_dir / "check_constraints.py"
        if check_script.is_file():
            res = await self._sandbox.run_script(
                ws,
                check_script,
                sandbox_mount_path="/tests/check_constraints.py",
                extra_args=["/artifact.md"],
                log_name="gate1_constraints.log",
            )
            if not res.ok:
                failures.append(
                    FailedCheck(
                        id="H_CONSTRAINTS",
                        gate="gate1",
                        reason=(res.stderr or res.stdout or "check_constraints.py failed")[:1000],
                        repair_hint="Fix every FAIL line reported by check_constraints.py.",
                    )
                )

        science_script = ws.tests_dir / "verify_science.py"
        if contract.requires_science_script:
            if not science_script.is_file():
                failures.append(
                    FailedCheck(
                        id="H_SCIENCE_SCRIPT",
                        gate="gate1",
                        reason="Missing required tests/verify_science.py script.",
                        repair_hint=(
                            "Create and run tests/verify_science.py using run_python with SymPy/Pint "
                            "assertions verifying all equations and units."
                        ),
                    )
                )
            else:
                sci_res = await self._sandbox.run_script(
                    ws,
                    science_script,
                    sandbox_mount_path="/tests/verify_science.py",
                    log_name="gate1_science.log",
                )
                if not sci_res.ok:
                    failures.append(
                        FailedCheck(
                            id="H_SCIENCE_EXEC",
                            gate="gate1",
                            reason=(sci_res.stderr or sci_res.stdout or "verify_science.py failed")[:1000],
                            repair_hint="Fix mathematical/unit assertion failure in tests/verify_science.py and artifact.",
                        )
                    )

        # Citation integrity: every [E#] cited in artifact must exist in evidence_store.json
        cited_ids = [f"E{m.group(1)}" for m in _CITATION_RE.finditer(artifact)]
        missing_cites = sorted({cid for cid in cited_ids if cid not in evidence_by_id})
        if missing_cites:
            failures.append(
                FailedCheck(
                    id="H_CITATIONS",
                    gate="gate1",
                    reason=f"Hallucinated or missing citation IDs not in evidence_store.json: {missing_cites}",
                    repair_hint="Cite ONLY verified [E#] IDs present in evidence_store.json.",
                )
            )
        elif contract.requires_citations and evidence_by_id and not cited_ids:
            low_art = artifact.lower()
            is_abstention = any(
                p in low_art
                for p in (
                    "does not exist",
                    "cannot be verified",
                    "could not be verified",
                    "could not verify",
                    "could not find",
                    "could not be retrieved",
                    "no such paper",
                )
            )
            if not is_abstention:
                ev_map = ", ".join(
                    f"{eid}: {str(evidence_by_id[eid].get('source', ''))[:60]}"
                    for eid in sorted(evidence_by_id.keys())[:8]
                )
                failures.append(
                    FailedCheck(
                        id="H_CITATIONS_MISSING",
                        gate="gate1",
                        reason="Prompt requires citations and evidence_store.json has sources, but artifact cites none.",
                        repair_hint=f"Cite supporting sources inline using [E#] tokens ({ev_map}).",
                    )
                )

        if failures:
            report = VerificationReport(
                allow_exit=False,
                gate1_pass=False,
                gate2_pass=None,
                failed_checks=failures,
            )
            ws.write_json(ws.report_path, report.model_dump())
            return report

        # --- GATE 2: 3-Band Batched Soft, Citation Entailment & Completion Audit ---
        questions: dict[str, NoulQ] = {}
        item_descriptions: dict[str, str] = {}

        for sc in contract.soft_constraints:
            qid = f"soft_{sc.id}"
            questions[qid] = NoulQ(
                instructions=(
                    f"Considering any conditional fallbacks in ORIGINAL_PROMPT (such as abstaining "
                    f"when a cited source does not exist), does ARTIFACT appropriately satisfy or "
                    f"honestly address soft requirement '{sc.rule}'?"
                )
            )
            item_descriptions[qid] = sc.rule

        for cid in sorted(set(cited_ids)):
            qid = f"cite_{cid}"
            ex = evidence_by_id[cid]
            questions[qid] = NoulQ(
                instructions=(
                    f"Using the full [{cid}] ({ex.get('source')}) record in EVIDENCE_EXCERPTS, "
                    f"is every claim citing [{cid}] in ARTIFACT grounded in and consistent with "
                    f"that record (no fabricated numbers, authors, or unsupported attributions)?"
                )
            )
            item_descriptions[qid] = f"Citation [{cid}] entailment against {ex.get('source')}"

        has_exec_logs = any(log.startswith("TOOL run_python") for log in raw_tool_logs)
        if has_exec_logs or contract.requires_science_script:
            questions["task_actually_finished"] = NoulQ(
                instructions=(
                    "Based on RAW_TOOL_LOGS, EVIDENCE_EXCERPTS, ARTIFACT, and ORIGINAL_PROMPT, "
                    "are all computed results and script assertions actually verified with no "
                    "fabricated numbers or unexecuted checks?"
                )
            )
            item_descriptions["task_actually_finished"] = (
                "Task completed accurately with zero mismatch against raw tool outputs"
            )
        elif not questions:
            questions["task_completed_accurately"] = NoulQ(
                instructions=(
                    "Does ARTIFACT directly and accurately answer ORIGINAL_PROMPT with no missing parts?"
                )
            )
            item_descriptions["task_completed_accurately"] = (
                "Artifact directly and accurately answers the prompt"
            )

        logs_summary = "\n---\n".join(raw_tool_logs[-6:])[:3000] if raw_tool_logs else "(none)"
        ev_blocks = [
            f"[{cid}] source={evidence_by_id[cid].get('source', '')} "
            f"url={evidence_by_id[cid].get('url', '')}\n"
            f"{str(evidence_by_id[cid].get('excerpt', ''))[:1400]}"
            for cid in sorted(set(cited_ids))
            if cid in evidence_by_id
        ]
        ev_summary = "\n\n".join(ev_blocks)[:8000] if ev_blocks else "(none)"
        state = (
            f"ORIGINAL_PROMPT:\n{original_prompt[:2000]}\n\n"
            f"RAW_TOOL_LOGS:\n{logs_summary}\n\n"
            f"EVIDENCE_EXCERPTS:\n{ev_summary}\n\n"
            f"ARTIFACT:\n{artifact[:6000]}"
        )

        batch = await self._decisions.decide(
            state,
            questions,
            task_id=task_id,
            stage="verify_gate2",
            escalate_dead_band=True,
        )

        probs: dict[str, float] = {}
        dead_band_ids: list[str] = []
        for qid, ans in batch.answers.items():
            p = ans.noul if ans.noul is not None else 0.0
            probs[qid] = round(p, 4)
            if ans.band == DecisionBand.FAIL:
                failures.append(
                    FailedCheck(
                        id=qid,
                        gate="gate2_decision",
                        reason=f"High-confidence fail (p={p:.2f}): {item_descriptions.get(qid, qid)}",
                        repair_hint=f"Fix violation of: {item_descriptions.get(qid, qid)}",
                    )
                )
            elif ans.band == DecisionBand.ESCALATE:
                dead_band_ids.append(qid)

        critic_invoked = False
        if dead_band_ids:
            critic_invoked = True
            critic_failures = await self._run_fresh_critic(
                original_prompt=original_prompt,
                artifact=artifact,
                logs_summary=logs_summary,
                ev_summary=ev_summary,
                uncertain_items={qid: item_descriptions[qid] for qid in dead_band_ids},
            )
            failures.extend(critic_failures)

        gate2_pass = len(failures) == 0
        report = VerificationReport(
            allow_exit=gate2_pass,
            gate1_pass=True,
            gate2_pass=gate2_pass,
            failed_checks=failures,
            gate2_probabilities=probs,
            critic_invoked=critic_invoked,
            critic_items=dead_band_ids,
        )
        ws.write_json(ws.report_path, report.model_dump())
        return report

    async def _run_fresh_critic(
        self,
        *,
        original_prompt: str,
        artifact: str,
        logs_summary: str,
        ev_summary: str,
        uncertain_items: dict[str, str],
    ) -> list[FailedCheck]:
        """Stateless adversarial critic: zero prior CoT, preserve_thinking=False, forced tool_choice."""
        criteria_lines = "\n".join(f"- {k}: {v}" for k, v in uncertain_items.items())
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a stateless adversarial verifier. Find ANY violated constraint, "
                    "unsupported factual claim, unexecuted check, or mismatch between raw tool "
                    "stdout and the candidate artifact. Call emit_critic_verdict with exact IDs."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"ORIGINAL PROMPT:\n{original_prompt[:2000]}\n\n"
                    f"CRITERIA TO AUDIT:\n{criteria_lines}\n\n"
                    f"RAW TOOL STDOUT/EXIT CODES:\n{logs_summary}\n\n"
                    f"EVIDENCE EXCERPTS:\n{ev_summary}\n\n"
                    f"CANDIDATE ARTIFACT:\n{artifact[:6000]}"
                ),
            },
        ]

        # Burst onto idle lane (class="agent") if single request active, else interactive
        priority = (
            LanePriority.AGENT_BURST
            if self._lanes.active_requests <= 1
            else LanePriority.INTERACTIVE
        )
        res = await self._upstream.complete_chat(
            {
                "messages": messages,
                "reasoning_effort": "high",
                "thinking_budget": 4096,
                "max_tokens": 2048,
                "tools": [_EMIT_CRITIC_TOOL],
                "tool_choice": {"type": "function", "function": {"name": "emit_critic_verdict"}},
            },
            priority=priority,
            preserve_thinking=False,
        )

        raw_args = ""
        if res.tool_calls:
            raw_args = res.tool_calls[0].get("function", {}).get("arguments", "")
        try:
            verdict = CriticVerdict.model_validate(json.loads(raw_args))
        except (json.JSONDecodeError, ValidationError, TypeError):
            return []

        if verdict.passed:
            return []
        return [
            FailedCheck(
                id=item.get("id", "critic"),
                gate="gate2_critic",
                reason=item.get("reason", "Critic flagged violation"),
                repair_hint=item.get("repair_hint", ""),
            )
            for item in verdict.failed_items
        ]
