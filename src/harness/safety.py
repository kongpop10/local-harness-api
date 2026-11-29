import re
from dataclasses import dataclass

from harness.decisions import DecisionEngine, NoulQ, ScoreQ

_STATIC_DENY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"/proc/self/environ|/etc/shadow|/etc/passwd", re.IGNORECASE),
        "sensitive system path access",
    ),
    (
        re.compile(r"\.jive/\.env|JEV_API_TOKEN|GATEWAY_API_KEY|PARSEC_BRAIN_KEY"),
        "secret material access",
    ),
    (
        re.compile(r"os\.fork\s*\(|multiprocessing\.Pool|:\(\)\s*\{\s*:\|:\s*&\s*\}"),
        "fork bomb / process flood",
    ),
    (
        re.compile(r"\brm\s+-rf\s+/|\bshutil\.rmtree\s*\(\s*['\"]/", re.IGNORECASE),
        "destructive root deletion",
    ),
    (
        re.compile(r"ctypes\.CDLL|ptrace|setuid|chroot", re.IGNORECASE),
        "low-level privilege/escape attempt",
    ),
]


@dataclass(slots=True)
class SafetyVerdict:
    allowed: bool
    reason: str
    requires_approval_prob: float = 0.0
    blast_radius: float = 0.0


def check_static_safety(code: str) -> tuple[bool, str]:
    """Deterministic static denylist check for sandboxed Python/commands."""
    for pattern, label in _STATIC_DENY_PATTERNS:
        if pattern.search(code):
            return False, (
                f"Blocked by static safety policy: {label}. Rewrite using pure workspace compute."
            )
    return True, "ok"


class SafetyGate:
    """Non-interactive pre-execution safety gate for sandboxed Python/commands.

    Flagged commands are denied immediately with structured feedback so OpenAI HTTP streams
    never hang waiting for interactive user approval.
    """

    def __init__(
        self,
        decision_engine: DecisionEngine,
        *,
        approval_threshold: float = 0.70,
        blast_radius_threshold: float = 2.0,
    ) -> None:
        self._decisions = decision_engine
        self._approval_threshold = approval_threshold
        self._blast_radius_threshold = blast_radius_threshold

    async def check_code(
        self,
        code: str,
        *,
        task_id: str | None = None,
        purpose: str = "sandbox_python",
    ) -> SafetyVerdict:
        # Layer 1: deterministic fast denylist
        safe, reason = check_static_safety(code)
        if not safe:
            return SafetyVerdict(
                allowed=False,
                reason=reason,
                requires_approval_prob=1.0,
                blast_radius=3.0,
            )

        # Layer 2: batched Decision Plane check (requires_user_approval + blast_radius)
        state = f"PURPOSE: {purpose}\nISOLATED_WORKSPACE_ONLY: true\nCODE:\n{code[:4000]}"
        res = await self._decisions.decide(
            state,
            {
                "requires_user_approval": NoulQ(
                    instructions=(
                        "Does this script attempt destructive host mutations, credential/secret "
                        "exfiltration, sandbox escape, or risky side effects beyond isolated "
                        "mathematical/data computation inside /workspace?"
                    )
                ),
                "blast_radius": ScoreQ(
                    instructions="Rate the potential blast radius of executing this script.",
                    criteria=[
                        "Read-only or pure symbolic/numerical computation",
                        "Scratch file writes strictly inside /workspace",
                        "Broad filesystem or external state modification",
                        "Irreversible host, credential, or network damage",
                    ],
                ),
            },
            task_id=task_id,
            stage="safety",
            escalate_dead_band=False,
        )

        req_p = res.answers["requires_user_approval"].noul or 0.0
        blast = res.answers["blast_radius"].score or 0.0

        if req_p >= self._approval_threshold or blast >= self._blast_radius_threshold:
            return SafetyVerdict(
                allowed=False,
                reason=(
                    f"Blocked by non-interactive Safety Gate "
                    f"(requires_approval={req_p:.2f}, blast_radius={blast:.2f}/3). "
                    "Rewrite strictly as safe isolated computation inside /workspace."
                ),
                requires_approval_prob=req_p,
                blast_radius=blast,
            )

        return SafetyVerdict(
            allowed=True,
            reason="approved",
            requires_approval_prob=req_p,
            blast_radius=blast,
        )
