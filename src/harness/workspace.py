import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class RunWorkspace:
    """Isolated per-request run folder under data/runs/{task_id}/."""

    def __init__(self, root: Path, task_id: str | None = None) -> None:
        self.task_id = task_id or f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        self.root = root.resolve() / "runs" / self.task_id
        self.workspace_dir = self.root / "workspace"
        self.tests_dir = self.root / "tests"
        self.logs_dir = self.root / "logs"

    def ensure(self) -> "RunWorkspace":
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.tests_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    @property
    def contract_path(self) -> Path:
        return self.root / "contract.json"

    @property
    def evidence_path(self) -> Path:
        return self.root / "evidence_store.json"

    @property
    def report_path(self) -> Path:
        return self.root / "verification_report.json"

    @property
    def artifact_path(self) -> Path:
        return self.root / "artifact.md"

    def write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def read_json(self, path: Path, default: Any = None) -> Any:
        if not path.is_file():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    def write_artifact(self, text: str) -> None:
        self.artifact_path.write_text(text, encoding="utf-8")

    def read_artifact(self) -> str:
        if not self.artifact_path.is_file():
            return ""
        return self.artifact_path.read_text(encoding="utf-8")

    def write_log(self, name: str, text: str) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        p = self.logs_dir / name
        p.write_text(text, encoding="utf-8")
        return p

    def resolve_workspace_file(self, rel_path: str) -> Path:
        """Resolve a path strictly inside workspace/ or tests/ (prevents traversal)."""
        clean = rel_path.lstrip("/")
        if clean.startswith("tests/"):
            target = (self.root / clean).resolve()
            if self.tests_dir.resolve() not in (target, *target.parents):
                raise ValueError("Path escapes tests/ directory")
            return target
        target = (self.workspace_dir / clean).resolve()
        if self.workspace_dir.resolve() not in (target, *target.parents):
            raise ValueError("Path escapes workspace/ directory")
        return target

    @staticmethod
    def prune_old_runs(data_dir: Path, keep: int) -> None:
        runs_dir = data_dir.resolve() / "runs"
        if not runs_dir.is_dir() or keep <= 0:
            return
        entries = sorted(
            (p for p in runs_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in entries[keep:]:
            shutil.rmtree(stale, ignore_errors=True)

    @staticmethod
    def load_summary(data_dir: Path, task_id: str) -> dict[str, Any] | None:
        run_dir = (data_dir.resolve() / "runs" / task_id).resolve()
        runs_root = (data_dir.resolve() / "runs").resolve()
        if runs_root not in run_dir.parents or not run_dir.is_dir():
            return None
        ws = RunWorkspace(data_dir, task_id=task_id)
        evidence = ws.read_json(ws.evidence_path, default=[])
        return {
            "task_id": task_id,
            "state": ws.read_json(ws.state_path),
            "contract": ws.read_json(ws.contract_path),
            "evidence_count": len(evidence) if isinstance(evidence, list) else 0,
            "evidence_store": evidence,
            "verification_report": ws.read_json(ws.report_path),
            "artifact_preview": ws.read_artifact()[:2000],
        }
