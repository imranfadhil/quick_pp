"""Shared Disk- and Redis-Backed Asynchronous Job Manager for Heavy Subsurface Workloads.

Provides a lightweight, multi-worker-safe job queue backed by atomic JSON
manifests and optional binary artifact files (e.g., streamed ``.zip`` exports)
under a shared directory, with two execution backends:

1. **Redis + dedicated ``qpp-worker`` container** (when ``QPP_REDIS_URL`` is set):
   Web workers enqueue tiny JSON task envelopes onto a Redis list (``RPUSH``) and
   return immediately; isolated worker processes pull jobs via ``BLPOP`` under a
   strict global concurrency cap with periodic heartbeats so a heavy export/ML run
   can never stall or OOM-kill interactive web requests.
2. **Bounded in-process ``ThreadPoolExecutor`` fallback** (when ``QPP_REDIS_URL`` is
   unset — desktop installs, SQLite, pytest): runs the exact same JSON tasks locally
   with zero external dependencies.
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
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple

from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value

logger = logging.getLogger(__name__)

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{12,128}$")
DEFAULT_JOB_TTL_SECONDS = 3600
DEFAULT_MAX_JOBS = 256
DEFAULT_MAX_DISK_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_REDIS_QUEUE_KEY = "quick_pp:heavy_jobs:queue"
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 15.0
DEFAULT_HEARTBEAT_TIMEOUT_SECONDS = 180.0


def _default_max_jobs() -> int:
    raw = os.environ.get("QPP_ASYNC_JOBS_MAX_COUNT", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    return DEFAULT_MAX_JOBS


def _default_max_disk_bytes() -> int:
    raw = os.environ.get("QPP_ASYNC_JOBS_MAX_BYTES", "").strip()
    if raw.isdigit() and int(raw) >= 1024 * 1024:
        return int(raw)
    return DEFAULT_MAX_DISK_BYTES


class JobCancelledError(RuntimeError):
    """Raised cooperatively inside a background job when cancellation is requested."""


class JobFailureError(RuntimeError):
    """Structured expected job failure (e.g., missing report prerequisites) without traceback noise."""

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.extra = dict(extra or {})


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


def _default_redis_url() -> Optional[str]:
    val = os.environ.get("QPP_REDIS_URL", "").strip()
    return val or None


def _default_heartbeat_timeout() -> float:
    raw = os.environ.get("QPP_JOB_HEARTBEAT_TIMEOUT_SECONDS", "").strip()
    if raw.isdigit() and int(raw) >= 30:
        return float(int(raw))
    return DEFAULT_HEARTBEAT_TIMEOUT_SECONDS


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
            heartbeat_at=time.time(),
        )

    def is_cancelled(self) -> bool:
        """Return True if the job was cancelled or deleted."""
        return self._manager.is_cancelled(self.project_id, self.job_id)

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelledError` if cancellation was requested."""
        if self.is_cancelled():
            raise JobCancelledError(f"Job '{self.job_id}' was cancelled by user.")


class AsyncJobManager:
    """Disk-backed, Redis-or-local bounded-concurrency async job queue."""

    def __init__(
        self,
        root_dir: Optional[str | Path] = None,
        *,
        max_workers: Optional[int] = None,
        ttl_seconds: int = DEFAULT_JOB_TTL_SECONDS,
        max_jobs: Optional[int] = None,
        max_disk_bytes: Optional[int] = None,
        redis_url: Optional[str] = None,
        redis_client: Any = None,
        queue_key: Optional[str] = None,
        heartbeat_timeout_seconds: Optional[float] = None,
    ) -> None:
        self.root_dir = (
            Path(root_dir) if root_dir is not None else _default_jobs_root()
        ).resolve()
        self.max_workers = max(
            1, int(max_workers if max_workers is not None else _default_max_workers())
        )
        self.ttl_seconds = int(ttl_seconds)
        self.max_jobs = int(max_jobs) if max_jobs is not None else _default_max_jobs()
        self.max_disk_bytes = (
            int(max_disk_bytes)
            if max_disk_bytes is not None
            else _default_max_disk_bytes()
        )
        self.redis_url = redis_url if redis_url is not None else _default_redis_url()
        self.queue_key = (
            queue_key
            or os.environ.get("QPP_REDIS_QUEUE_KEY", "").strip()
            or DEFAULT_REDIS_QUEUE_KEY
        )
        self.heartbeat_timeout_seconds = float(
            heartbeat_timeout_seconds
            if heartbeat_timeout_seconds is not None
            else _default_heartbeat_timeout()
        )
        self._redis_client: Any = redis_client
        self._lock = threading.RLock()
        self._executor: Optional[ThreadPoolExecutor] = None

    @property
    def uses_redis(self) -> bool:
        """Return True when jobs are dispatched through Redis to an external worker."""
        return self._redis_client is not None or bool(self.redis_url)

    def get_redis_client(self) -> Any:
        """Lazily initialize and return the Redis client when Redis mode is enabled."""
        if self._redis_client is not None:
            return self._redis_client
        if not self.redis_url:
            return None
        with self._lock:
            if self._redis_client is None and self.redis_url:
                import redis

                self._redis_client = redis.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=10,
                    health_check_interval=30,
                )
            return self._redis_client

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.max_workers,
                    thread_name_prefix="qpp-heavy-job",
                )
            return self._executor

    def shutdown(self, *, wait: bool = False) -> None:
        """Shut down the local background worker pool cleanly without holding the state lock."""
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

    def _create_manifest(
        self,
        *,
        project_id: int,
        job_type: str,
        initial_stage: str,
        task_name: Optional[str] = None,
        task_payload: Optional[Dict[str, Any]] = None,
        staged_upload: Optional[Tuple[str, BinaryIO]] = None,
        submitted_by_user_id: Optional[int] = None,
        submitted_by_username: Optional[str] = None,
    ) -> Tuple[str, Path, Dict[str, Any]]:
        job_id = f"job_{secrets.token_hex(12)}"
        now = time.time()
        manifest: Dict[str, Any] = {
            "job_id": job_id,
            "project_id": int(project_id),
            "job_type": str(job_type),
            "task_name": task_name,
            "task_payload": task_payload,
            "submitted_by_user_id": (
                int(submitted_by_user_id) if submitted_by_user_id is not None else None
            ),
            "submitted_by_username": submitted_by_username,
            "status": "queued",
            "progress": 0,
            "stage": str(initial_stage),
            "worker_id": None,
            "heartbeat_at": None,
            "created_at": now,
            "updated_at": now,
            "expires_at": now + self.ttl_seconds,
            "cancel_requested": False,
            "result": None,
            "error": None,
            "error_code": None,
            "error_details": None,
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
            if staged_upload is not None:
                up_name, up_stream = staged_upload
                safe_name = _safe_filename(up_name, fallback="upload.zip")
                dest = (jdir / safe_name).resolve()
                if dest.parent != jdir.resolve():
                    raise ValueError("Invalid staged upload path")
                with open(dest, "wb") as out_fh:
                    shutil.copyfileobj(up_stream, out_fh, length=1024 * 1024)
            self._write_manifest_unlocked(job_id, manifest)
        return job_id, jdir, manifest

    def _execute_callable(
        self,
        ctx: JobContext,
        job_type: str,
        fn: Callable[[JobContext], Optional[Dict[str, Any]]],
    ) -> None:
        if ctx.is_cancelled():
            self.update_manifest(
                ctx.project_id,
                ctx.job_id,
                status="cancelled",
                stage="Cancelled",
            )
            return

        worker_id = f"{socket.gethostname()}:{os.getpid()}"
        self.update_manifest(
            ctx.project_id,
            ctx.job_id,
            status="running",
            progress=2,
            stage="Starting...",
            worker_id=worker_id,
            heartbeat_at=time.time(),
        )

        stop_hb = threading.Event()

        def _heartbeat_loop() -> None:
            while not stop_hb.wait(DEFAULT_HEARTBEAT_INTERVAL_SECONDS):
                self.update_manifest(
                    ctx.project_id,
                    ctx.job_id,
                    heartbeat_at=time.time(),
                )

        hb_thread = threading.Thread(
            target=_heartbeat_loop,
            name=f"qpp-hb-{ctx.job_id[:10]}",
            daemon=True,
        )
        hb_thread.start()

        try:
            res = fn(ctx)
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
                "error_details": None,
                "heartbeat_at": time.time(),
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
        except JobFailureError as exc:
            logger.warning(
                "Background job %s (%s) for project %s blocked: %s",
                ctx.job_id,
                job_type,
                ctx.project_id,
                exc,
            )
            self.update_manifest(
                ctx.project_id,
                ctx.job_id,
                status="failed",
                stage="Failed",
                error=str(exc),
                error_code=exc.error_code,
                error_details=exc.extra or None,
                expires_at=time.time() + self.ttl_seconds,
            )
        except Exception as exc:
            logger.exception(
                "Background job %s (%s) for project %s failed: %s",
                ctx.job_id,
                job_type,
                ctx.project_id,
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
        finally:
            stop_hb.set()

    def submit(
        self,
        *,
        project_id: int,
        job_type: str,
        fn: Callable[[JobContext], Optional[Dict[str, Any]]],
        initial_stage: str = "Queued...",
    ) -> Dict[str, Any]:
        """Create a disk-backed job manifest and enqueue an in-process callable on the local pool."""
        job_id, jdir, manifest = self._create_manifest(
            project_id=project_id,
            job_type=job_type,
            initial_stage=initial_stage,
        )
        ctx = JobContext(
            self,
            job_id=job_id,
            project_id=int(project_id),
            job_dir=jdir,
        )
        captured_ctx = contextvars.copy_context()
        self._get_executor().submit(
            lambda: captured_ctx.run(self._execute_callable, ctx, job_type, fn)
        )
        return self.serialize_status(manifest)

    def count_active_jobs_for_user(self, user_id: int) -> int:
        """Count queued or running jobs currently submitted by ``user_id``."""
        if not self.root_dir.exists():
            return 0
        uid = int(user_id)
        active = 0
        for child in list(self.root_dir.iterdir()):
            if not child.is_dir():
                continue
            mfile = child / "manifest.json"
            if not mfile.is_file():
                continue
            try:
                raw = json.loads(mfile.read_text(encoding="utf-8"))
                if raw.get("submitted_by_user_id") != uid:
                    continue
                pid = int(raw.get("project_id", -1))
                jid = str(raw.get("job_id") or child.name)
            except (OSError, ValueError, TypeError):
                continue
            manifest = self.read_manifest(pid, jid)
            if manifest and manifest.get("status") in ("queued", "running"):
                active += 1
        return active

    def cancel_jobs_for_user(self, user_id: int) -> int:
        """Cooperatively cancel all queued or running jobs submitted by ``user_id``."""
        if not self.root_dir.exists():
            return 0
        uid = int(user_id)
        cancelled = 0
        for child in list(self.root_dir.iterdir()):
            if not child.is_dir():
                continue
            mfile = child / "manifest.json"
            if not mfile.is_file():
                continue
            try:
                raw = json.loads(mfile.read_text(encoding="utf-8"))
                if raw.get("submitted_by_user_id") != uid:
                    continue
                if raw.get("status") not in ("queued", "running"):
                    continue
                pid = int(raw.get("project_id", -1))
                jid = str(raw.get("job_id") or child.name)
            except (OSError, ValueError, TypeError):
                continue
            if self.request_cancel(pid, jid) is not None:
                cancelled += 1
        return cancelled

    def submit_task(
        self,
        *,
        project_id: int,
        job_type: str,
        task_name: str,
        task_payload: Dict[str, Any],
        initial_stage: str = "Queued...",
        staged_upload: Optional[Tuple[str, BinaryIO]] = None,
        submitted_by_user_id: Optional[int] = None,
        submitted_by_username: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Enqueue a JSON-serializable named task onto Redis (if configured) or the local pool."""
        job_id, jdir, manifest = self._create_manifest(
            project_id=project_id,
            job_type=job_type,
            initial_stage=initial_stage,
            task_name=task_name,
            task_payload=sanitize_json_value(task_payload),
            staged_upload=staged_upload,
            submitted_by_user_id=submitted_by_user_id,
            submitted_by_username=submitted_by_username,
        )

        if self.uses_redis:
            rcli = self.get_redis_client()
            envelope = json.dumps(
                {
                    "job_id": job_id,
                    "project_id": int(project_id),
                    "task_name": str(task_name),
                }
            )
            q_len = int(rcli.rpush(self.queue_key, envelope))
            if q_len > 1:
                manifest = (
                    self.update_manifest(
                        int(project_id),
                        job_id,
                        stage=f"Queued (position {q_len})...",
                    )
                    or manifest
                )
            return self.serialize_status(manifest, queue_position=q_len)

        captured_ctx = contextvars.copy_context()
        self._get_executor().submit(
            lambda: captured_ctx.run(self.execute_job, int(project_id), job_id)
        )
        return self.serialize_status(manifest)

    def execute_job(self, project_id: int, job_id: str) -> None:
        """Load a registered JSON task manifest from disk and execute it."""
        from quick_pp.app.backend.services.job_tasks import dispatch_registered_task

        manifest = self.read_manifest(project_id, job_id, check_stale_heartbeat=False)
        if manifest is None:
            logger.warning(
                "Skipping missing/expired job %s (project %s)", job_id, project_id
            )
            return
        task_name = str(manifest.get("task_name") or "")
        task_payload = dict(manifest.get("task_payload") or {})
        job_type = str(manifest.get("job_type") or task_name or "job")
        ctx = JobContext(
            self,
            job_id=job_id,
            project_id=int(project_id),
            job_dir=self._job_dir(job_id),
        )
        self._execute_callable(
            ctx,
            job_type,
            lambda c: dispatch_registered_task(task_name, c, task_payload),
        )

    def pop_next_job(self, timeout_seconds: int = 5) -> Optional[Tuple[int, str]]:
        """Block up to ``timeout_seconds`` waiting for the next queued Redis job."""
        rcli = self.get_redis_client()
        if rcli is None:
            return None
        popped = rcli.blpop(self.queue_key, timeout=max(1, int(timeout_seconds)))
        if not popped:
            return None
        _, raw_envelope = popped
        if isinstance(raw_envelope, bytes):
            raw_envelope = raw_envelope.decode("utf-8")
        data = json.loads(raw_envelope)
        return int(data["project_id"]), str(data["job_id"])

    def get_queue_position(self, job_id: str) -> Optional[int]:
        """Return 1-based queue position in Redis for a queued job (scans first 100 items)."""
        if not self.uses_redis:
            return None
        try:
            rcli = self.get_redis_client()
            if rcli is None:
                return None
            items = rcli.lrange(self.queue_key, 0, 99)
            for idx, raw in enumerate(items, start=1):
                txt = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                if f'"{job_id}"' in txt:
                    return idx
        except Exception as exc:
            logger.debug("Could not query Redis queue position for %s: %s", job_id, exc)
        return None

    def read_manifest(
        self,
        project_id: int,
        job_id: str,
        *,
        check_stale_heartbeat: bool = True,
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
            now = time.time()
            if (
                status not in ("queued", "running")
                and float(manifest.get("expires_at", 0.0)) <= now
            ):
                shutil.rmtree(mpath.parent, ignore_errors=True)
                return None

            # Detect dead/OOM-killed external worker via stale heartbeat
            if check_stale_heartbeat and status == "running":
                hb = manifest.get("heartbeat_at") or manifest.get("updated_at") or 0.0
                if hb and (now - float(hb)) > self.heartbeat_timeout_seconds:
                    manifest["status"] = "failed"
                    manifest["stage"] = "Worker terminated unexpectedly"
                    manifest["error"] = (
                        "Background worker stopped responding (possible out-of-memory or restart). "
                        "Please retry the operation."
                    )
                    manifest["error_code"] = "WORKER_HEARTBEAT_TIMEOUT"
                    manifest["updated_at"] = now
                    manifest["expires_at"] = now + self.ttl_seconds
                    self._write_manifest_unlocked(job_id, manifest)
            return manifest

    def update_manifest(
        self, project_id: int, job_id: str, **updates: Any
    ) -> Optional[Dict[str, Any]]:
        """Atomically patch fields on an existing job manifest."""
        with self._lock:
            manifest = self.read_manifest(
                project_id, job_id, check_stale_heartbeat=False
            )
            if manifest is None:
                return None
            manifest.update(updates)
            manifest["updated_at"] = time.time()
            self._write_manifest_unlocked(job_id, manifest)
            return manifest

    def request_cancel(self, project_id: int, job_id: str) -> Optional[Dict[str, Any]]:
        """Flag a queued or running job for cooperative cancellation."""
        with self._lock:
            manifest = self.read_manifest(
                project_id, job_id, check_stale_heartbeat=False
            )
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
        manifest = self.read_manifest(project_id, job_id, check_stale_heartbeat=False)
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

    def serialize_status(
        self,
        manifest: Dict[str, Any],
        *,
        queue_position: Optional[int] = None,
        resolve_queue_position: bool = True,
    ) -> Dict[str, Any]:
        """Return the public API representation of a job manifest."""
        q_pos = queue_position
        if (
            resolve_queue_position
            and q_pos is None
            and manifest.get("status") == "queued"
            and self.uses_redis
        ):
            q_pos = self.get_queue_position(str(manifest["job_id"]))
        stage = str(manifest.get("stage") or "")
        if manifest.get("status") == "queued" and q_pos is not None and q_pos > 1:
            stage = f"Queued (position {q_pos})..."
        return sanitize_json_value(
            {
                "job_id": manifest["job_id"],
                "project_id": int(manifest["project_id"]),
                "job_type": manifest["job_type"],
                "status": manifest["status"],
                "progress": int(manifest.get("progress", 0)),
                "stage": stage,
                "queue_position": q_pos,
                "cancel_requested": bool(manifest.get("cancel_requested", False)),
                "download_ready": bool(
                    manifest.get("status") == "completed"
                    and manifest.get("artifact_file")
                ),
                "artifact_filename": manifest.get("artifact_filename"),
                "artifact_size_bytes": manifest.get("artifact_size_bytes"),
                "submitted_by_user_id": manifest.get("submitted_by_user_id"),
                "submitted_by_username": manifest.get("submitted_by_username"),
                "result": manifest.get("result"),
                "error": manifest.get("error"),
                "error_code": manifest.get("error_code"),
                "created_at": manifest.get("created_at"),
                "updated_at": manifest.get("updated_at"),
                "expires_at": manifest.get("expires_at"),
            }
        )

    def _redis_queue_positions(self, max_scan: int = 200) -> Dict[str, int]:
        """Snapshot 1-based Redis queue positions in a single LRANGE call."""
        positions: Dict[str, int] = {}
        if not self.uses_redis:
            return positions
        try:
            rcli = self.get_redis_client()
            if rcli is None:
                return positions
            items = rcli.lrange(self.queue_key, 0, max(0, int(max_scan) - 1))
            for idx, raw in enumerate(items, start=1):
                txt = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                try:
                    env = json.loads(txt)
                    jid = str(env.get("job_id") or "")
                    if jid and jid not in positions:
                        positions[jid] = idx
                except ValueError:
                    continue
        except Exception as exc:
            logger.debug("Could not snapshot Redis queue positions: %s", exc)
        return positions

    def list_all_jobs(
        self,
        *,
        limit: int = 100,
        status_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List non-expired async jobs across all projects for admin monitoring.

        Omits bulky ``result`` payloads to keep periodic polling lightweight, while
        enriching each row with ``worker_id``, ``heartbeat_at``, ``queue_position``,
        and ``elapsed_seconds``.
        """
        if not self.root_dir.exists():
            return []

        pos_map = self._redis_queue_positions()
        now = time.time()
        rows: List[Dict[str, Any]] = []

        for child in list(self.root_dir.iterdir()):
            if not child.is_dir():
                continue
            mfile = child / "manifest.json"
            if not mfile.is_file():
                continue
            try:
                raw = json.loads(mfile.read_text(encoding="utf-8"))
                project_id = int(raw.get("project_id", -1))
                job_id = str(raw.get("job_id") or child.name)
            except (OSError, ValueError, TypeError):
                continue

            manifest = self.read_manifest(project_id, job_id)
            if manifest is None:
                continue

            status = str(manifest.get("status") or "")
            if status_filter:
                sf = status_filter.strip().lower()
                if sf == "active":
                    if status not in ("queued", "running"):
                        continue
                elif sf != "all" and status != sf:
                    continue

            q_pos = pos_map.get(job_id) if status == "queued" else None
            item = self.serialize_status(
                manifest,
                queue_position=q_pos,
                resolve_queue_position=False,
            )
            item.pop("result", None)
            item["worker_id"] = manifest.get("worker_id")
            item["heartbeat_at"] = manifest.get("heartbeat_at")

            created_at = manifest.get("created_at")
            updated_at = manifest.get("updated_at")
            if isinstance(created_at, (int, float)):
                end_ts = (
                    now
                    if status in ("queued", "running")
                    else (
                        float(updated_at)
                        if isinstance(updated_at, (int, float))
                        else now
                    )
                )
                item["elapsed_seconds"] = round(max(0.0, end_ts - float(created_at)), 2)
            else:
                item["elapsed_seconds"] = None
            rows.append(item)

        def _sort_key(row: Dict[str, Any]) -> Tuple[int, float, float]:
            st = str(row.get("status") or "")
            created = float(row.get("created_at") or 0.0)
            if st == "running":
                return (0, -created, 0.0)
            if st == "queued":
                qp = row.get("queue_position")
                return (1, float(qp) if qp is not None else 1e9, created)
            return (2, -created, 0.0)

        rows.sort(key=_sort_key)
        capped = max(1, min(500, int(limit)))
        return rows[:capped]

    def get_system_overview(
        self, *, jobs: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Return queue backend health, worker activity, job counts, and disk usage."""
        all_jobs = jobs if jobs is not None else self.list_all_jobs(limit=500)
        counts: Dict[str, int] = {
            "queued": 0,
            "running": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "total": len(all_jobs),
        }
        active_workers_set = set()
        for job in all_jobs:
            st = str(job.get("status") or "")
            if st in counts:
                counts[st] += 1
            if st == "running" and job.get("worker_id"):
                active_workers_set.add(str(job["worker_id"]))

        redis_connected = False
        redis_error: Optional[str] = None
        queue_depth = counts["queued"]

        if self.uses_redis:
            try:
                rcli = self.get_redis_client()
                if rcli is not None:
                    redis_connected = bool(rcli.ping())
                    if hasattr(rcli, "llen"):
                        queue_depth = int(rcli.llen(self.queue_key))
                    else:
                        queue_depth = len(rcli.lrange(self.queue_key, 0, -1))
            except Exception as exc:
                redis_connected = False
                redis_error = str(exc)

        jobs_dir_bytes = self._dir_size_bytes(self.root_dir)
        parquet_cache_bytes = 0
        try:
            from quick_pp.database.parquet_store import get_parquet_curve_store

            parquet_cache_bytes = self._dir_size_bytes(
                get_parquet_curve_store().root_dir
            )
        except Exception as exc:
            logger.debug("Could not measure Parquet cache size: %s", exc)

        return sanitize_json_value(
            {
                "backend_mode": "redis" if self.uses_redis else "local",
                "redis_connected": redis_connected,
                "redis_error": redis_error,
                "queue_key": self.queue_key,
                "queue_depth": int(queue_depth),
                "local_max_workers": int(self.max_workers),
                "heartbeat_timeout_seconds": float(self.heartbeat_timeout_seconds),
                "active_workers": sorted(active_workers_set),
                "counts": counts,
                "jobs_dir_bytes": int(jobs_dir_bytes),
                "parquet_cache_bytes": int(parquet_cache_bytes),
                "max_disk_bytes": int(self.max_disk_bytes),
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
    "DEFAULT_REDIS_QUEUE_KEY",
    "JOB_ID_RE",
    "JobCancelledError",
    "JobContext",
    "JobFailureError",
    "get_job_manager",
    "reset_job_manager",
]
