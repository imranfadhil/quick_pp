"""Shared Disk-Backed Asynchronous Job Manager for Heavy Subsurface Workloads.

Provides a lightweight, multi-worker-safe job queue backed by atomic JSON
manifests and optional binary artifact files (e.g., streamed ``.zip`` exports)
under a dedicated temporary directory:

- Eliminates reverse-proxy / Cloudflare HTTP 524 (100 s) timeouts on large
  project exports, pre-flight checks, handover imports, and multi-well compute.
- Bounds concurrent heavy jobs via a small ``ThreadPoolExecutor`` queue
  (default ``QPP_MAX_HEAVY_JOBS=2``) to protect memory-constrained deployments
  (e.g., 4 GB RAM droplets) from OOM kills.
- Enforces project-scoped tenant ownership, cooperative cancellation, TTL
  expiration, and bounded disk capacity cleanup.
"""

from __future__ import annotations

import atexit
import contextvars
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value

logger = logging.getLogger(__name__)

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{12,128}$")
DEFAULT_JOB_TTL_SECONDS = 3600
DEFAULT_MAX_JOBS = 64
DEFAULT_MAX_DISK_BYTES = 1536 * 1024 * 1024  # 1.5 GiB


class JobCancelledError(RuntimeError):
    """Raised cooperatively inside a background job when cancellation is requested."""


def _default_jobs_root() -> Path:
    env_dir = os.environ.get("QPP_ASYNC_JOBS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "quick_pp_async_jobs"


def _default_max_workers() -> int:
    raw = os.environ.get("QPP_MAX_HEAVY_JOBS", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return min(8, int(raw))
    return 2


def _safe_filename(name: str, fallback: str = "artifact.bin") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._")
    return cleaned[:160] if cleaned else fallback


class JobContext:
    """Execution handle passed to background job workers for progress, artifacts, and cancellation."""

    def __init__(
        self,
        manager: "AsyncJobManager",
        *,
        job_id: str,
        project_id: int,
        job_dir: Path,
    ) -> None:
        self._manager = manager
        self.job_id = job_id
        self.project_id = int(project_id)
        self.job_dir = job_dir
        self._artifact: Optional[Dict[str, Any]] = None
        self._last_progress_write = 0.0

    def artifact_path(self, filename: str = "artifact.zip") -> Path:
        """Return a containment-verified path inside this job's directory for streaming output."""
        safe = _safe_filename(filename, fallback="artifact.zip")
        target = (self.job_dir / safe).resolve()
        if target.parent != self.job_dir.resolve():
            raise ValueError("Invalid artifact path")
        return target

    def register_artifact(
        self,
        path: Path,
        *,
        download_filename: str,
        media_type: str = "application/zip",
    ) -> None:
        """Attach a completed disk artifact to the job for streaming download."""
        resolved = path.resolve()
        if resolved.parent != self.job_dir.resolve() or not resolved.is_file():
            raise ValueError("Artifact must exist inside the job directory")
        self._artifact = {
            "artifact_file": resolved.name,
            "artifact_filename": _safe_filename(
                download_filename, fallback=resolved.name
            ),
            "artifact_media_type": str(media_type or "application/octet-stream"),
            "artifact_size_bytes": int(resolved.stat().st_size),
        }

    def update_progress(
        self, progress: int, stage: str, *, force: bool = False
    ) -> None:
        """Persist job progress percentage (0-100) and human-readable stage text."""
        now = time.monotonic()
        clamped = max(0, min(100, int(progress)))
        if not force and clamped < 100 and (now - self._last_progress_write) < 0.25:
            return
        self._last_progress_write = now
        self._manager.update_manifest(
            self.project_id,
            self.job_id,
            progress=clamped,
            stage=str(stage or ""),
        )

    def is_cancelled(self) -> bool:
        """Return True if the job was cancelled or deleted."""
        return self._manager.is_cancelled(self.project_id, self.job_id)

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelledError` if cancellation was requested."""
        if self.is_cancelled():
            raise JobCancelledError(f"Job '{self.job_id}' was cancelled by user.")


class AsyncJobManager:
    """Disk-backed, bounded-concurrency async job queue safe across Gunicorn workers."""

    def __init__(
        self,
        root_dir: Optional[str | Path] = None,
        *,
        max_workers: Optional[int] = None,
        ttl_seconds: int = DEFAULT_JOB_TTL_SECONDS,
        max_jobs: int = DEFAULT_MAX_JOBS,
        max_disk_bytes: int = DEFAULT_MAX_DISK_BYTES,
    ) -> None:
        self.root_dir = (
            Path(root_dir) if root_dir is not None else _default_jobs_root()
        ).resolve()
        self.max_workers = max(
            1, int(max_workers if max_workers is not None else _default_max_workers())
        )
        self.ttl_seconds = int(ttl_seconds)
        self.max_jobs = int(max_jobs)
        self.max_disk_bytes = int(max_disk_bytes)
        self._lock = threading.RLock()
        self._executor: Optional[ThreadPoolExecutor] = None

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.max_workers,
                    thread_name_prefix="qpp-heavy-job",
                )
            return self._executor

    def shutdown(self, *, wait: bool = False) -> None:
        """Shut down the background worker pool cleanly without holding the state lock."""
        with self._lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=False)

    def _validate_job_id(self, job_id: str) -> str:
        if not JOB_ID_RE.match(job_id or ""):
            raise ValueError("Invalid job identifier")
        return job_id

    def _job_dir(self, job_id: str) -> Path:
        safe_id = self._validate_job_id(job_id)
        target = (self.root_dir / safe_id).resolve()
        if target.parent != self.root_dir:
            raise ValueError("Invalid job path")
        return target

    def _manifest_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "manifest.json"

    def _write_manifest_unlocked(self, job_id: str, manifest: Dict[str, Any]) -> None:
        mpath = self._manifest_path(job_id)
        clean = sanitize_json_value(manifest)
        tmp_path = mpath.with_suffix(f".{secrets.token_hex(4)}.json.tmp")
        tmp_path.write_text(json.dumps(clean, allow_nan=False), encoding="utf-8")
        os.replace(str(tmp_path), str(mpath))

    def _dir_size_bytes(self, directory: Path) -> int:
        total = 0
        if not directory.exists():
            return 0
        for child in directory.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    continue
        return total

    def cleanup_expired(self) -> int:
        """Delete expired finished jobs and reclaim stale directories."""
        removed = 0
        now = time.time()
        with self._lock:
            if not self.root_dir.exists():
                return 0
            for child in list(self.root_dir.iterdir()):
                if not child.is_dir():
                    continue
                mfile = child / "manifest.json"
                expired = False
                if not mfile.exists():
                    try:
                        expired = (now - child.stat().st_mtime) > self.ttl_seconds
                    except OSError:
                        expired = True
                else:
                    try:
                        data = json.loads(mfile.read_text(encoding="utf-8"))
                        status = str(data.get("status") or "")
                        if status in ("queued", "running"):
                            # Never prune actively running jobs unless abandoned > 6x TTL
                            expired = (now - float(data.get("updated_at", 0.0))) > (
                                self.ttl_seconds * 6
                            )
                        else:
                            expired = float(data.get("expires_at", 0.0)) <= now
                    except (OSError, ValueError, TypeError):
                        expired = True
                if expired:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
        return removed

    def _enforce_capacity_unlocked(self) -> None:
        if not self.root_dir.exists():
            return
        finished: List[Tuple[float, Path, int]] = []
        total_bytes = 0
        total_count = 0
        for child in self.root_dir.iterdir():
            if not child.is_dir():
                continue
            total_count += 1
            size = self._dir_size_bytes(child)
            total_bytes += size
            mfile = child / "manifest.json"
            status = ""
            created_at = 0.0
            if mfile.exists():
                try:
                    data = json.loads(mfile.read_text(encoding="utf-8"))
                    status = str(data.get("status") or "")
                    created_at = float(data.get("created_at", 0.0))
                except (OSError, ValueError, TypeError):
                    status = "failed"
            if status not in ("queued", "running"):
                finished.append((created_at, child, size))

        finished.sort(key=lambda item: item[0])
        while finished and (
            total_count >= self.max_jobs or total_bytes > self.max_disk_bytes
        ):
            _, oldest_dir, oldest_size = finished.pop(0)
            shutil.rmtree(oldest_dir, ignore_errors=True)
            total_count = max(0, total_count - 1)
            total_bytes = max(0, total_bytes - oldest_size)

    def submit(
        self,
        *,
        project_id: int,
        job_type: str,
        fn: Callable[[JobContext], Optional[Dict[str, Any]]],
        initial_stage: str = "Queued...",
    ) -> Dict[str, Any]:
        """Create a disk-backed job manifest and enqueue ``fn`` on the bounded pool."""
        job_id = f"job_{secrets.token_hex(12)}"
        now = time.time()
        manifest: Dict[str, Any] = {
            "job_id": job_id,
            "project_id": int(project_id),
            "job_type": str(job_type),
            "status": "queued",
            "progress": 0,
            "stage": str(initial_stage),
            "created_at": now,
            "updated_at": now,
            "expires_at": now + self.ttl_seconds,
            "cancel_requested": False,
            "result": None,
            "error": None,
            "error_code": None,
            "artifact_file": None,
            "artifact_filename": None,
            "artifact_media_type": None,
            "artifact_size_bytes": None,
        }
        with self._lock:
            self.cleanup_expired()
            self._enforce_capacity_unlocked()
            jdir = self._job_dir(job_id)
            jdir.mkdir(parents=True, exist_ok=True)
            self._write_manifest_unlocked(job_id, manifest)

        ctx = JobContext(
            self,
            job_id=job_id,
            project_id=int(project_id),
            job_dir=jdir,
        )
        captured_ctx = contextvars.copy_context()

        def _runner() -> None:
            if ctx.is_cancelled():
                self.update_manifest(
                    ctx.project_id,
                    ctx.job_id,
                    status="cancelled",
                    stage="Cancelled",
                )
                return
            self.update_manifest(
                ctx.project_id,
                ctx.job_id,
                status="running",
                progress=2,
                stage="Starting...",
            )
            try:
                res = captured_ctx.run(fn, ctx)
                if ctx.is_cancelled():
                    self.update_manifest(
                        ctx.project_id,
                        ctx.job_id,
                        status="cancelled",
                        stage="Cancelled",
                    )
                    return
                updates: Dict[str, Any] = {
                    "status": "completed",
                    "progress": 100,
                    "stage": "Completed",
                    "result": res,
                    "error": None,
                    "error_code": None,
                    "expires_at": time.time() + self.ttl_seconds,
                }
                if ctx._artifact:
                    updates.update(ctx._artifact)
                self.update_manifest(ctx.project_id, ctx.job_id, **updates)
            except JobCancelledError:
                self.update_manifest(
                    ctx.project_id,
                    ctx.job_id,
                    status="cancelled",
                    stage="Cancelled",
                )
            except Exception as exc:
                logger.exception(
                    "Background job %s (%s) for project %s failed: %s",
                    job_id,
                    job_type,
                    project_id,
                    exc,
                )
                err_code = getattr(exc, "error_code", None)
                err_msg = getattr(exc, "detail", None) or str(exc)
                self.update_manifest(
                    ctx.project_id,
                    ctx.job_id,
                    status="failed",
                    stage="Failed",
                    error=str(err_msg),
                    error_code=str(err_code) if err_code else None,
                    expires_at=time.time() + self.ttl_seconds,
                )

        self._get_executor().submit(_runner)
        return self.serialize_status(manifest)

    def read_manifest(
        self, project_id: int, job_id: str
    ) -> Optional[Dict[str, Any]]:
        """Read a live job manifest if owned by ``project_id`` and not expired."""
        with self._lock:
            try:
                mpath = self._manifest_path(job_id)
            except ValueError:
                return None
            if not mpath.is_file():
                return None
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if int(manifest.get("project_id", -1)) != int(project_id):
                return None
            status = str(manifest.get("status") or "")
            if (
                status not in ("queued", "running")
                and float(manifest.get("expires_at", 0.0)) <= time.time()
            ):
                shutil.rmtree(mpath.parent, ignore_errors=True)
                return None
            return manifest

    def update_manifest(
        self, project_id: int, job_id: str, **updates: Any
    ) -> Optional[Dict[str, Any]]:
        """Atomically patch fields on an existing job manifest."""
        with self._lock:
            manifest = self.read_manifest(project_id, job_id)
            if manifest is None:
                return None
            manifest.update(updates)
            manifest["updated_at"] = time.time()
            self._write_manifest_unlocked(job_id, manifest)
            return manifest

    def request_cancel(self, project_id: int, job_id: str) -> Optional[Dict[str, Any]]:
        """Flag a queued or running job for cooperative cancellation."""
        with self._lock:
            manifest = self.read_manifest(project_id, job_id)
            if manifest is None:
                return None
            manifest["cancel_requested"] = True
            if manifest.get("status") in ("queued", "running"):
                manifest["status"] = "cancelled"
                manifest["stage"] = "Cancelled"
            manifest["updated_at"] = time.time()
            self._write_manifest_unlocked(job_id, manifest)
            return self.serialize_status(manifest)

    def is_cancelled(self, project_id: int, job_id: str) -> bool:
        """Return True when cancellation has been requested or the manifest is gone."""
        manifest = self.read_manifest(project_id, job_id)
        if manifest is None:
            return True
        return bool(manifest.get("cancel_requested", False))

    def get_artifact(
        self, project_id: int, job_id: str
    ) -> Optional[Tuple[Path, str, str]]:
        """Return ``(file_path, download_filename, media_type)`` for a completed artifact job."""
        manifest = self.read_manifest(project_id, job_id)
        if manifest is None or manifest.get("status") != "completed":
            return None
        art_name = manifest.get("artifact_file")
        if not art_name:
            return None
        jdir = self._job_dir(job_id)
        art_path = (jdir / str(art_name)).resolve()
        if art_path.parent != jdir.resolve() or not art_path.is_file():
            return None
        dl_name = str(manifest.get("artifact_filename") or art_path.name)
        media = str(manifest.get("artifact_media_type") or "application/octet-stream")
        return art_path, dl_name, media

    def serialize_status(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Return the public API representation of a job manifest."""
        return sanitize_json_value(
            {
                "job_id": manifest["job_id"],
                "project_id": int(manifest["project_id"]),
                "job_type": manifest["job_type"],
                "status": manifest["status"],
                "progress": int(manifest.get("progress", 0)),
                "stage": str(manifest.get("stage") or ""),
                "cancel_requested": bool(manifest.get("cancel_requested", False)),
                "download_ready": bool(
                    manifest.get("status") == "completed"
                    and manifest.get("artifact_file")
                ),
                "artifact_filename": manifest.get("artifact_filename"),
                "artifact_size_bytes": manifest.get("artifact_size_bytes"),
                "result": manifest.get("result"),
                "error": manifest.get("error"),
                "error_code": manifest.get("error_code"),
                "created_at": manifest.get("created_at"),
                "updated_at": manifest.get("updated_at"),
                "expires_at": manifest.get("expires_at"),
            }
        )


_DEFAULT_JOB_MANAGER: Optional[AsyncJobManager] = None
_MANAGER_LOCK = threading.Lock()


def get_job_manager() -> AsyncJobManager:
    """Return the process-wide singleton :class:`AsyncJobManager`."""
    global _DEFAULT_JOB_MANAGER
    with _MANAGER_LOCK:
        if _DEFAULT_JOB_MANAGER is None:
            _DEFAULT_JOB_MANAGER = AsyncJobManager()
            atexit.register(_DEFAULT_JOB_MANAGER.shutdown, wait=False)
        return _DEFAULT_JOB_MANAGER


def reset_job_manager() -> None:
    """Reset the singleton job manager (useful for isolated tests)."""
    global _DEFAULT_JOB_MANAGER
    with _MANAGER_LOCK:
        if _DEFAULT_JOB_MANAGER is not None:
            _DEFAULT_JOB_MANAGER.shutdown(wait=False)
            _DEFAULT_JOB_MANAGER = None


__all__ = [
    "AsyncJobManager",
    "JOB_ID_RE",
    "JobCancelledError",
    "JobContext",
    "get_job_manager",
    "reset_job_manager",
]
