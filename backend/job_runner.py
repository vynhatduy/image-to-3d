"""JobRunner interface and LocalSubprocessRunner bridging to core3d_worker."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import json
from pathlib import Path
import signal
from typing import Any, Awaitable, Callable, Optional
import uuid

ProgressCallback = Callable[[str, int, str], Awaitable[None]]


class JobRunner(ABC):
    """Abstract job execution engine (swappable for distributed queues later)."""

    @abstractmethod
    async def run_validate(
        self,
        session_id: str,
        config: dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """Run core3d_worker --mode validate."""

    @abstractmethod
    async def run_reconstruct(
        self,
        session_id: str,
        config: dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """Run core3d_worker --mode reconstruct (serialized on local CPU)."""

    @abstractmethod
    async def cancel_job(self, session_id: str) -> bool:
        """Safely cancel an active worker job using SIGTERM."""


class LocalSubprocessRunner(JobRunner):
    """Executes /usr/local/bin/core3d_worker via asyncio.create_subprocess_exec.

    Uses asyncio.Semaphore(1) to serialize heavy 3D reconstruction jobs on CPU-only
    machines, parses JSON-lines from stdout in real time, and supports safe SIGTERM.
    """

    def __init__(
        self,
        worker_bin: Path | str = "/usr/local/bin/core3d_worker",
        work_dir: Path | str = "/tmp/core3d_jobs",
        max_concurrent_reconstruct: int = 1,
    ) -> None:
        self._worker_bin = Path(worker_bin)
        self._work_dir = Path(work_dir)
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._reconstruct_semaphore = asyncio.Semaphore(max_concurrent_reconstruct)
        self._active_procs: dict[str, asyncio.subprocess.Process] = {}
        self._cancelled_sessions: set[str] = set()

    async def _run_mode(
        self,
        session_id: str,
        mode: str,
        config: dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        cfg_file = self._work_dir / f"{session_id}_{mode}_{uuid.uuid4().hex[:8]}.json"
        cfg_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

        self._cancelled_sessions.discard(session_id)

        try:
            proc = await asyncio.create_subprocess_exec(
                str(self._worker_bin),
                "--mode",
                mode,
                "--config",
                str(cfg_file),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._active_procs[session_id] = proc

            result_payload: Optional[dict[str, Any]] = None
            assert proc.stdout is not None

            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                ev_type = event.get("type")
                if ev_type == "progress" and progress_cb is not None:
                    await progress_cb(
                        str(event.get("stage", "WORKING")),
                        int(event.get("progress", 0)),
                        str(event.get("message", "")),
                    )
                elif ev_type == "result":
                    result_payload = event

            stderr_bytes = await proc.stderr.read() if proc.stderr is not None else b""
            rc = await proc.wait()

            if result_payload is not None:
                return result_payload

            if session_id in self._cancelled_sessions or rc == 143 or rc == -signal.SIGTERM:
                return {"type": "result", "status": "cancelled", "mode": mode}

            return {
                "type": "result",
                "status": "error",
                "mode": mode,
                "error": stderr_bytes.decode("utf-8", errors="replace").strip()
                or f"core3d_worker exited with code {rc}",
            }
        finally:
            self._active_procs.pop(session_id, None)
            try:
                cfg_file.unlink(missing_ok=True)
            except OSError:
                pass

    async def run_validate(
        self,
        session_id: str,
        config: dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        return await self._run_mode(session_id, "validate", config, progress_cb=progress_cb)

    async def run_reconstruct(
        self,
        session_id: str,
        config: dict[str, Any],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        async with self._reconstruct_semaphore:
            return await self._run_mode(session_id, "reconstruct", config, progress_cb=progress_cb)

    async def cancel_job(self, session_id: str) -> bool:
        proc = self._active_procs.get(session_id)
        if proc is None or proc.returncode is not None:
            return False
        self._cancelled_sessions.add(session_id)
        try:
            proc.send_signal(signal.SIGTERM)
            return True
        except ProcessLookupError:
            return False
