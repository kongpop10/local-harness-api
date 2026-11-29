import sys
from pathlib import Path

import httpx
import pytest
import respx

from harness.config import Settings
from harness.decisions import CascadeDecisionBackend
from harness.lane_scheduler import LaneScheduler
from harness.safety import SafetyGate
from harness.sandbox import BwrapSandbox
from harness.workspace import RunWorkspace


async def test_bwrap_runs_sympy_and_pint_in_isolation(
    tmp_path: Path, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    # Exercise python3 relative symlink path (same as systemd uv run)
    py3 = Path(sys.executable).parent / "python3"
    if py3.exists():
        monkeypatch.setattr(sys, "executable", str(py3))
    cfg = Settings(data_dir=tmp_path)
    ws = RunWorkspace(tmp_path, task_id="sb_math").ensure()
    sandbox = BwrapSandbox(cfg)

    code = """
import sympy as sp
import pint
x = sp.Symbol('x')
assert sp.diff(x**3 + 2*x, x) == 3*x**2 + 2
u = pint.UnitRegistry()
v = (10 * u.meter / u.second).to(u.kilometer / u.hour)
assert abs(v.magnitude - 36.0) < 1e-6
print("SYMPY_PINT_OK", round(v.magnitude, 2))
"""
    res = await sandbox.run_python_code(ws, code, filename="tests/verify_science.py")
    assert res.ok, res.stderr
    assert "SYMPY_PINT_OK 36.0" in res.stdout


async def test_bwrap_blocks_network_access(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path)
    ws = RunWorkspace(tmp_path, task_id="sb_net").ensure()
    sandbox = BwrapSandbox(cfg)

    code = """
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(1.0)
try:
    s.connect(("1.1.1.1", 80))
    print("NETWORK_UNEXPECTEDLY_OPEN")
except OSError as exc:
    print("NETWORK_BLOCKED:", type(exc).__name__)
"""
    res = await sandbox.run_python_code(ws, code)
    assert res.ok
    assert "NETWORK_BLOCKED:" in res.stdout


async def test_bwrap_enforces_timeout(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path, sandbox_timeout_sec=1)
    ws = RunWorkspace(tmp_path, task_id="sb_timeout").ensure()
    sandbox = BwrapSandbox(cfg)

    res = await sandbox.run_python_code(ws, "import time; time.sleep(5)", timeout_sec=0.4)
    assert res.timed_out is True
    assert res.ok is False


@respx.mock
async def test_safety_gate_blocks_static_and_decision_flagged_scripts() -> None:
    respx.post("http://127.0.0.1:8080/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": {
                    "requires_user_approval": {"type": "noul", "noul": 0.92},
                    "blast_radius": {"type": "score", "score": 2.6, "confidence": 0.9},
                }
            },
        )
    )
    cfg = Settings(jev_api_token=None, jev_env_file=None, privacy_local_only=True)
    sched = LaneScheduler(cfg)
    async with httpx.AsyncClient() as client:
        engine = CascadeDecisionBackend(cfg, client, sched)
        gate = SafetyGate(engine)

        # Static denylist catches secret reading immediately without calling Decision Plane
        static_v = await gate.check_code("open('/home/user/.jive/.env').read()")
        assert static_v.allowed is False
        assert "static safety policy" in static_v.reason

        # Decision Plane catches subtle risky mutation without hanging
        dp_v = await gate.check_code("import os; os.system('chmod -R 777 /workspace')")
        assert dp_v.allowed is False
        assert "Safety Gate" in dp_v.reason


async def test_constraint_compiler_regex_min_and_max_count(tmp_path: Path) -> None:
    from harness.constraint_compiler import (
        ConstraintContract,
        HardConstraint,
        write_contract_and_checks,
    )

    cfg = Settings(data_dir=tmp_path)
    sb = BwrapSandbox(cfg)
    ws = RunWorkspace(tmp_path).ensure()
    contract = ConstraintContract(
        hard_constraints=[
            HardConstraint(
                id="H_caps",
                kind="regex_must_match",
                description="At least 3 all-caps words",
                params={"pattern": r"\b[A-Z]{2,}\b", "min_count": 3},
            )
        ]
    )
    write_contract_and_checks(ws, contract)

    ws.write_artifact("Only TWO words in CAPS.")
    fail_res = await sb.run_script(
        ws, ws.tests_dir / "check_constraints.py", sandbox_mount_path="/tests/check_constraints.py"
    )
    assert not fail_res.ok
    assert "matched 2 times, need >= 3" in fail_res.stderr

    ws.write_artifact("Now THREE words IN CAPS.")
    pass_res = await sb.run_script(
        ws, ws.tests_dir / "check_constraints.py", sandbox_mount_path="/tests/check_constraints.py"
    )
    assert pass_res.ok

    # Case-sensitive forbidden [A-Z] + graceful handling of invalid regex patterns
    contract2 = ConstraintContract(
        hard_constraints=[
            HardConstraint(
                id="H_lower",
                kind="regex_forbidden",
                description="No uppercase letters",
                params={"pattern": "[A-Z]"},
            ),
            HardConstraint(
                id="H_bad",
                kind="regex_must_match",
                description="Invalid regex must not crash script",
                params={"pattern": "******"},
            ),
        ]
    )
    write_contract_and_checks(ws, contract2)
    ws.write_artifact("all lowercase text works.")
    ok_lower = await sb.run_script(
        ws, ws.tests_dir / "check_constraints.py", sandbox_mount_path="/tests/check_constraints.py"
    )
    assert ok_lower.ok
    ws.write_artifact("Has Uppercase.")
    fail_upper = await sb.run_script(
        ws, ws.tests_dir / "check_constraints.py", sandbox_mount_path="/tests/check_constraints.py"
    )
    assert not fail_upper.ok
