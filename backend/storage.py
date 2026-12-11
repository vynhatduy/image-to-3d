"""StorageAdapter interface and LocalDiskStorage implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
import re

VALID_BUCKETS: frozenset[str] = frozenset({"inputs", "ai_generated", "intermediate", "output"})
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class StorageAdapter(ABC):
    """Abstract storage layer enabling drop-in replacement (e.g. S3/GCS) later."""

    @abstractmethod
    def ensure_session_dirs(self, session_id: str) -> dict[str, Path]:
        """Create and return the canonical directories for a session."""

    @abstractmethod
    def save_bytes(self, session_id: str, bucket: str, filename: str, data: bytes) -> str:
        """Persist bytes into a session bucket and return relative path '<bucket>/<filename>'."""

    @abstractmethod
    def read_bytes(self, session_id: str, relative_path: str) -> bytes:
        """Read bytes from a session-relative path safely."""

    @abstractmethod
    def delete_file(self, session_id: str, relative_path: str) -> bool:
        """Delete a file within a session safely. Returns True if removed."""

    @abstractmethod
    def resolve_safe_path(self, session_id: str, relative_path: str) -> Path:
        """Resolve a session-relative path, rejecting any path traversal attempts."""

    @abstractmethod
    def session_root(self, session_id: str) -> Path:
        """Return the root directory for a session."""


class LocalDiskStorage(StorageAdapter):
    """Local-first disk storage under <workspace>/sessions/<session_id>/."""

    def __init__(self, workspace_dir: Path | str) -> None:
        self._workspace_dir = Path(workspace_dir).resolve()
        self._sessions_dir = self._workspace_dir / "sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        if not session_id or not _SESSION_ID_RE.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        return session_id

    @staticmethod
    def _validate_bucket(bucket: str) -> str:
        if bucket not in VALID_BUCKETS:
            raise ValueError(f"Invalid storage bucket: {bucket!r}")
        return bucket

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
            raise ValueError(f"Invalid filename: {filename!r}")
        return filename

    def session_root(self, session_id: str) -> Path:
        sid = self._validate_session_id(session_id)
        root = (self._sessions_dir / sid).resolve()
        if not root.is_relative_to(self._sessions_dir):
            raise ValueError("Session root escapes workspace directory")
        return root

    def ensure_session_dirs(self, session_id: str) -> dict[str, Path]:
        root = self.session_root(session_id)
        dirs: dict[str, Path] = {}
        for bucket in VALID_BUCKETS:
            bdir = root / bucket
            bdir.mkdir(parents=True, exist_ok=True)
            dirs[bucket] = bdir
        return dirs

    def resolve_safe_path(self, session_id: str, relative_path: str) -> Path:
        if not relative_path or "\\" in relative_path or relative_path.startswith("/"):
            raise ValueError(f"Unsafe relative path: {relative_path!r}")

        posix = PurePosixPath(relative_path)
        parts = posix.parts
        if len(parts) < 2 or any(p in {"", ".", ".."} for p in parts):
            raise ValueError(f"Path traversal or malformed path rejected: {relative_path!r}")

        bucket = parts[0]
        self._validate_bucket(bucket)

        root = self.session_root(session_id)
        candidate = (root / Path(*parts)).resolve()
        bucket_root = (root / bucket).resolve()
        if not candidate.is_relative_to(bucket_root):
            raise ValueError(f"Resolved path escapes bucket root: {relative_path!r}")
        return candidate

    def save_bytes(self, session_id: str, bucket: str, filename: str, data: bytes) -> str:
        self._validate_bucket(bucket)
        clean_name = self._sanitize_filename(filename)
        self.ensure_session_dirs(session_id)
        rel_path = f"{bucket}/{clean_name}"
        target = self.resolve_safe_path(session_id, rel_path)
        target.write_bytes(data)
        return rel_path

    def read_bytes(self, session_id: str, relative_path: str) -> bytes:
        target = self.resolve_safe_path(session_id, relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {relative_path}")
        return target.read_bytes()

    def delete_file(self, session_id: str, relative_path: str) -> bool:
        target = self.resolve_safe_path(session_id, relative_path)
        if target.is_file():
            target.unlink()
            return True
        return False
