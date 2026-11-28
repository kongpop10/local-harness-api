import asyncio
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from harness.config import Settings
from harness.workspace import RunWorkspace

_RLIMIT_WRAPPER = """
import resource, runpy, sys
mem_bytes = int(sys.argv[1]) * 1024 * 1024
cpu_sec = int(sys.argv[2])
fsize_bytes = 32 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
target = sys.argv[3]
sys.argv = [target, *sys.argv[4:]]
runpy.run_path(target, run_name="__main__")
""".strip()


@dataclass(slots=True)
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float
    log_path: str | None = None

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.exit_code == 0


class BwrapSandbox:
    """Isolated Python/SymPy/Pint runner using Linux bubblewrap (--unshare-all, no network)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _build_command(
        self,
        ws: RunWorkspace,
        script_in_sandbox: str,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        bwrap_bin = str(self._settings.sandbox_bwrap_bin)
        venv_python = Path(sys.executable)
        venv_root = venv_python.parent.parent.resolve()

        # Walk full symlink chain (.venv/bin/python3 -> python -> .../cpython-3.13/... -> .../cpython-3.13.X/...)
        py_real_root = venv_python.resolve().parent.parent
        extra_symlinks: list[tuple[Path, Path]] = []
        cur = venv_python
        seen: set[Path] = set()
        while cur.is_symlink() and cur not in seen:
            seen.add(cur)
            raw = Path(os.readlink(cur))
            nxt = raw if raw.is_absolute() else (cur.parent / raw)
            # Check if an intermediate parent directory (e.g. cpython-3.13-linux-x86_64-gnu) is a symlink
            cand_root = nxt.parent.parent
            if cand_root != venv_root and cand_root != py_real_root and cand_root.is_symlink():
                pair = (cand_root.resolve(), cand_root)
                if pair not in extra_symlinks:
                    extra_symlinks.append(pair)
            cur = nxt

        cmd: list[str] = [
            bwrap_bin,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/bin", "/bin",
        ]
        if Path("/lib64").exists():
            cmd.extend(["--ro-bind", "/lib64", "/lib64"])

        cmd.extend(["--ro-bind", str(py_real_root), str(py_real_root)])
        for target_root, link_root in extra_symlinks:
            if target_root != py_real_root:
                cmd.extend(["--ro-bind", str(target_root), str(target_root)])
            cmd.extend(["--symlink", str(target_root), str(link_root)])

        cmd.extend([
            "--ro-bind", str(venv_root), str(venv_root),
            "--bind", str(ws.workspace_dir.resolve()), "/workspace",
            "--ro-bind", str(ws.tests_dir.resolve()), "/tests",
        ])
        if ws.artifact_path.is_file():
            cmd.extend(["--ro-bind", str(ws.artifact_path.resolve()), "/artifact.md"])
        if ws.evidence_path.is_file():
            cmd.extend(["--ro-bind", str(ws.evidence_path.resolve()), "/evidence_store.json"])

        cmd.extend([
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--chdir", "/workspace",
            "--clearenv",
            "--setenv", "PATH", f"{venv_root / 'bin'}:/usr/bin:/bin",
            "--setenv", "HOME", "/tmp",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--",
            str(venv_python),
            "-I",
            "-c",
            _RLIMIT_WRAPPER,
            str(self._settings.sandbox_max_mem_mb),
            str(self._settings.sandbox_cpu_sec),
            script_in_sandbox,
            *(extra_args or []),
        ])
        return cmd

    async def run_script(
        self,
        ws: RunWorkspace,
        script_path: Path,
        *,
        sandbox_mount_path: str,
        extra_args: list[str] | None = None,
        timeout_sec: float | None = None,
        log_name: str | None = None,
        max_output_chars: int = 8192,
    ) -> SandboxResult:
        if not script_path.is_file():
            return SandboxResult(
                exit_code=127,
                stdout="",
                stderr=f"Script not found: {script_path.name}",
                timed_out=False,
                duration_ms=0.0,
            )

        cmd = self._build_command(ws, sandbox_mount_path, extra_args=extra_args)
        timeout = timeout_sec or float(self._settings.sandbox_timeout_sec)
        t0 = time.perf_counter()

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            timed_out = True
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            stdout_b, stderr_b = await proc.communicate()

        duration_ms = (time.perf_counter() - t0) * 1000.0
        full_out = stdout_b.decode("utf-8", errors="replace")
        full_err = stderr_b.decode("utf-8", errors="replace")
        if timed_out:
            full_err = f"{full_err}\n[Sandbox] killed after {timeout:.1f}s timeout".strip()

        log_path: str | None = None
        if log_name:
            lp = ws.write_log(
                log_name,
                f"EXIT: {proc.returncode}\nTIMED_OUT: {timed_out}\n"
                f"--- STDOUT ---\n{full_out}\n--- STDERR ---\n{full_err}\n",
            )
            log_path = str(lp)

        return SandboxResult(
            exit_code=-1 if timed_out else (proc.returncode if proc.returncode is not None else -1),
            stdout=full_out[:max_output_chars],
            stderr=full_err[:max_output_chars],
            timed_out=timed_out,
            duration_ms=duration_ms,
            log_path=log_path,
        )

    async def run_python_code(
        self,
        ws: RunWorkspace,
        code: str,
        *,
        filename: str = "run_snippet.py",
        timeout_sec: float | None = None,
    ) -> SandboxResult:
        target = ws.resolve_workspace_file(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")
        mount_path = (
            f"/tests/{target.relative_to(ws.tests_dir.resolve())}"
            if filename.lstrip("/").startswith("tests/")
            else f"/workspace/{target.relative_to(ws.workspace_dir.resolve())}"
        )
        return await self.run_script(
            ws,
            target,
            sandbox_mount_path=mount_path,
            timeout_sec=timeout_sec,
            log_name=f"{target.stem}.log",
        )
