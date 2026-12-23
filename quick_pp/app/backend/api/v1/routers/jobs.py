"""Domain v1 Router: Asynchronous Background Jobs for Heavy Subsurface Workloads.

Provides RBAC-protected, disk- and Redis-backed job submission, progress polling,
cooperative cancellation, and streaming artifact downloads under
``/api/v1/projects/{project_id}/jobs``:

- ``POST /projects/{project_id}/jobs/export-preflight`` — Deliverables pre-flight
  (fast lightweight path for ``project_archive``/``interpretation``; async full
  validation for Static/Dynamic/PRMS/Complete packages).
- ``POST /projects/{project_id}/jobs/export-deliverables`` — Streaming disk-backed
  handover ``.zip`` export (eliminates Cloudflare HTTP 524 timeouts and peak RAM spikes).
- ``POST /projects/{project_id}/jobs/import-handover`` — Async handover ``.zip`` import
  into an existing project.
- ``POST /projects/{project_id}/jobs/multi-well-compute`` — Async multi-well compute
  (SHF fitting, multi-well FWL optimization, multi-well Conformal ML training).
- ``GET /projects/{project_id}/jobs/{job_id}`` — Poll job status, progress, and JSON result.
- ``GET /projects/{project_id}/jobs/{job_id}/download`` — Stream completed artifact file.
- ``POST /projects/{project_id}/jobs/{job_id}/cancel`` — Request cooperative cancellation.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services.demo_guard import is_demo_mode
from quick_pp.app.backend.services.job_manager import JOB_ID_RE, get_job_manager
from quick_pp.app.backend.services.storage_hygiene import run_storage_cleanup
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import (
    check_project_permission,
    get_workspace_setting,
    record_audit_event,
    require_admin,
)
from quick_pp.core.errors import TenantAccessDeniedError
from quick_pp.database import models as db_models

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/projects/{project_id}/jobs",
    tags=["Async Heavy Jobs v1"],
)

admin_router = APIRouter(
    prefix="/admin/jobs",
    tags=["Admin Job Queue v1"],
)


class AsyncJobStatusResponse(BaseModel):
    """Unified status/progress payload returned by async job submit and poll routes."""

    job_id: str
    project_id: int
    job_type: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: int = Field(ge=0, le=100)
    stage: str = ""
    queue_position: Optional[int] = None
    cancel_requested: bool = False
    download_ready: bool = False
    artifact_filename: Optional[str] = None
    artifact_size_bytes: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
    expires_at: Optional[float] = None
    submitted_by_user_id: Optional[int] = None
    submitted_by_username: Optional[str] = None


class MultiWellComputeJobRequest(BaseModel):
    """Request wrapper for launching heavy multi-well compute asynchronously."""

    operation: Literal["shf_compute", "optimize_fwl", "ml_train"]
    payload: Dict[str, Any] = Field(default_factory=dict)


def _validate_job_id_or_400(job_id: str) -> str:
    if not JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    return job_id


def _enforce_user_job_cap_and_actor(
    auth: AuthorizedProjectContext,
) -> tuple[Optional[int], Optional[str]]:
    """Enforce ``max_active_jobs_per_user`` for non-admin users and return ``(user_id, username)``."""
    user = auth.user
    if not user or user.get("user_id") is None:
        return None, None
    uid = int(user["user_id"])
    uname = str(user.get("username") or "") or None
    if user.get("role") == "admin":
        return uid, uname
    with db_utils.get_db() as session:
        cap = int(get_workspace_setting(session, "max_active_jobs_per_user", 2) or 0)
    if cap > 0:
        active = get_job_manager().count_active_jobs_for_user(uid)
        if active >= cap:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Active background job limit reached ({active}/{cap} active jobs). "
                    "Wait for an existing job to finish or cancel it before starting another."
                ),
            )
    return uid, uname


@router.post(
    "/export-preflight",
    response_model=AsyncJobStatusResponse,
    summary="Run Deliverables Pre-Flight asynchronously (avoids reverse-proxy 524 timeouts)",
    operation_id="start_export_preflight_job_v1",
)
def start_export_preflight_job_v1(
    payload: Optional[Dict[str, Any]] = None,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Start a background deliverables pre-flight check and return a pollable job handle."""
    body = dict(payload or {})
    project_id = auth.project_id
    opts = db_service._parse_deliverables_options(body)
    profile = opts.normalized_profile()
    full_validation = bool(body.get("full_validation", False))
    lightweight = (
        profile in ("project_archive", "interpretation") and not full_validation
    )

    sub_uid, sub_uname = _enforce_user_job_cap_and_actor(auth)
    return get_job_manager().submit_task(
        project_id=project_id,
        job_type="export_preflight",
        task_name="export_preflight",
        task_payload={"body": body, "lightweight": lightweight},
        initial_stage=(
            "Queued lightweight archive pre-flight..."
            if lightweight
            else "Queued subsurface pre-flight checks..."
        ),
        submitted_by_user_id=sub_uid,
        submitted_by_username=sub_uname,
    )


@router.post(
    "/export-deliverables",
    response_model=AsyncJobStatusResponse,
    summary="Build a Deliverables / Project Archive (.zip) asynchronously on disk",
    operation_id="start_export_deliverables_job_v1",
)
def start_export_deliverables_job_v1(
    payload: Optional[Dict[str, Any]] = None,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Enqueue a streaming disk-backed handover/deliverables `.zip` build job."""
    body = dict(payload or {})
    project_id = auth.project_id
    can_persist = auth.effective_role in ("editor", "admin")

    sub_uid, sub_uname = _enforce_user_job_cap_and_actor(auth)
    return get_job_manager().submit_task(
        project_id=project_id,
        job_type="export_deliverables",
        task_name="export_deliverables",
        task_payload={"body": body, "can_persist": can_persist},
        initial_stage="Queued archive export...",
        submitted_by_user_id=sub_uid,
        submitted_by_username=sub_uname,
    )


@router.post(
    "/import-handover",
    response_model=AsyncJobStatusResponse,
    summary="Import a Handover Package (.zip) into an existing project asynchronously",
    operation_id="start_import_handover_job_v1",
)
def start_import_handover_job_v1(
    file: UploadFile = File(...),
    project_name: Optional[str] = Form(None),
    overwrite_existing: bool = Form(True),
    auth: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, Any]:
    """Persist uploaded archive into the job directory and ingest asynchronously."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Importing full database handover archives is disabled in the read-only live demo.",
        )

    project_id = auth.project_id
    user_id = (
        int(auth.user["user_id"]) if auth.user and auth.user.get("user_id") else None
    )
    cleaned_name = (
        project_name.strip()
        if isinstance(project_name, str) and project_name.strip()
        else None
    )
    staged_name = "staged_handover_upload.zip"

    sub_uid, sub_uname = _enforce_user_job_cap_and_actor(auth)
    return get_job_manager().submit_task(
        project_id=project_id,
        job_type="import_handover",
        task_name="import_handover",
        task_payload={
            "staged_zip_name": staged_name,
            "project_name": cleaned_name,
            "user_id": user_id,
            "overwrite_existing": bool(overwrite_existing),
        },
        initial_stage="Queued handover archive import...",
        staged_upload=(staged_name, file.file),
        submitted_by_user_id=sub_uid,
        submitted_by_username=sub_uname,
    )


@router.post(
    "/multi-well-compute",
    response_model=AsyncJobStatusResponse,
    summary="Execute heavy multi-well computation (SHF, FWL optimization, ML training) asynchronously",
    operation_id="start_multi_well_compute_job_v1",
)
def start_multi_well_compute_job_v1(
    req: MultiWellComputeJobRequest,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Run heavy project-wide compute asynchronously on the Redis or local bounded pool."""
    project_id = auth.project_id
    body = dict(req.payload or {})
    if bool(body.get("save", False)):
        with db_utils.get_db() as session:
            try:
                check_project_permission(
                    session, auth.user, project_id, min_role="editor"
                )
            except HTTPException as exc:
                if exc.status_code == 403:
                    raise TenantAccessDeniedError(
                        str(exc.detail),
                        context={"project_id": project_id, "required_role": "editor"},
                    ) from exc
                raise

    op = req.operation
    stage_labels = {
        "shf_compute": "Computing multi-well Saturation Height Function...",
        "optimize_fwl": "Optimizing multi-well Free Water Levels (FWL)...",
        "ml_train": "Training multi-well Conformal PIML model...",
    }

    sub_uid, sub_uname = _enforce_user_job_cap_and_actor(auth)
    return get_job_manager().submit_task(
        project_id=project_id,
        job_type=f"multi_well_{op}",
        task_name="multi_well_compute",
        task_payload={"operation": op, "body": body},
        initial_stage=f"Queued: {stage_labels[op]}",
        submitted_by_user_id=sub_uid,
        submitted_by_username=sub_uname,
    )


@router.get(
    "/{job_id}",
    response_model=AsyncJobStatusResponse,
    summary="Poll status, progress, and result for an asynchronous project job",
    operation_id="get_project_job_status_v1",
)
def get_project_job_status_v1(
    job_id: str,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return current status, progress percentage, and completed payload for ``job_id``."""
    _validate_job_id_or_400(job_id)
    manager = get_job_manager()
    manifest = manager.read_manifest(auth.project_id, job_id)
    if manifest is None:
        raise HTTPException(
            status_code=404, detail=f"Job '{job_id}' not found or expired."
        )
    return manager.serialize_status(manifest)


@router.get(
    "/{job_id}/download",
    summary="Download completed binary artifact (e.g. .zip) for an asynchronous project job",
    operation_id="download_project_job_artifact_v1",
)
def download_project_job_artifact_v1(
    job_id: str,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> FileResponse:
    """Stream a completed job's disk artifact directly to the client."""
    _validate_job_id_or_400(job_id)
    artifact = get_job_manager().get_artifact(auth.project_id, job_id)
    if artifact is None:
        raise HTTPException(
            status_code=404,
            detail=f"Completed artifact for job '{job_id}' not found or expired.",
        )
    art_path, download_filename, media_type = artifact
    return FileResponse(
        path=str(art_path),
        media_type=media_type,
        filename=download_filename,
    )


@router.post(
    "/{job_id}/cancel",
    response_model=AsyncJobStatusResponse,
    summary="Request cooperative cancellation of a queued or running project job",
    operation_id="cancel_project_job_v1",
)
def cancel_project_job_v1(
    job_id: str,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Mark an active job as cancelled."""
    _validate_job_id_or_400(job_id)
    cancelled = get_job_manager().request_cancel(auth.project_id, job_id)
    if cancelled is None:
        raise HTTPException(
            status_code=404, detail=f"Job '{job_id}' not found or expired."
        )
    return cancelled


class AdminJobCounts(BaseModel):
    """Aggregate job counts by lifecycle state."""

    queued: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    total: int = 0


class AdminJobsOverview(BaseModel):
    """Queue backend health, active worker telemetry, and temp storage footprint."""

    backend_mode: Literal["redis", "local"]
    redis_connected: bool = False
    redis_error: Optional[str] = None
    queue_key: str
    queue_depth: int = 0
    local_max_workers: int = 2
    heartbeat_timeout_seconds: float = 180.0
    active_workers: List[str] = Field(default_factory=list)
    counts: AdminJobCounts
    jobs_dir_bytes: int = 0
    parquet_cache_bytes: int = 0
    max_disk_bytes: int = 0


class AdminJobItem(BaseModel):
    """Admin-facing summary row for a background job across any project."""

    job_id: str
    project_id: int
    project_name: Optional[str] = None
    job_type: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: int = Field(ge=0, le=100)
    stage: str = ""
    queue_position: Optional[int] = None
    worker_id: Optional[str] = None
    heartbeat_at: Optional[float] = None
    elapsed_seconds: Optional[float] = None
    cancel_requested: bool = False
    download_ready: bool = False
    artifact_filename: Optional[str] = None
    artifact_size_bytes: Optional[int] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
    expires_at: Optional[float] = None
    submitted_by_user_id: Optional[int] = None
    submitted_by_username: Optional[str] = None


class AdminJobsMonitorResponse(BaseModel):
    """Combined server queue health and recent/active job list for global admins."""

    overview: AdminJobsOverview
    jobs: List[AdminJobItem] = Field(default_factory=list)
    generated_at: float


class AdminStorageCleanupResponse(BaseModel):
    """Counts of stale artifacts removed by an on-demand storage hygiene sweep."""

    summary: Dict[str, int]
    total_removed: int
    overview: AdminJobsOverview


def _load_project_name_map() -> Dict[int, str]:
    """Fetch a lightweight project_id -> name map for admin job rows."""
    try:
        with db_utils.get_db() as session:
            rows = session.query(
                db_models.Project.project_id, db_models.Project.name
            ).all()
            return {int(pid): str(name) for pid, name in rows}
    except Exception as exc:
        logger.warning("Could not load project names for admin jobs monitor: %s", exc)
        return {}


@admin_router.get(
    "",
    response_model=AdminJobsMonitorResponse,
    summary="Inspect Redis/local heavy job queue, active workers, and storage usage (Global Admin only)",
    operation_id="list_admin_jobs_v1",
)
def list_admin_jobs_v1(
    limit: int = Query(
        100, ge=1, le=500, description="Maximum number of jobs to return"
    ),
    status: Optional[str] = Query(
        None,
        description="Optional filter: all, active, queued, running, completed, failed, cancelled",
    ),
    _admin: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    """Return server-wide async job telemetry and active/recent job rows for global admins."""
    manager = get_job_manager()
    all_jobs = manager.list_all_jobs(limit=500)
    overview = manager.get_system_overview(jobs=all_jobs)

    filtered = all_jobs
    if status:
        sf = status.strip().lower()
        if sf == "active":
            filtered = [j for j in all_jobs if j.get("status") in ("queued", "running")]
        elif sf != "all":
            filtered = [j for j in all_jobs if j.get("status") == sf]

    capped = filtered[:limit]
    project_names = _load_project_name_map() if capped else {}
    enriched: List[Dict[str, Any]] = []
    for row in capped:
        item = dict(row)
        pid = int(item.get("project_id", -1))
        item["project_name"] = project_names.get(pid)
        enriched.append(item)

    return {
        "overview": overview,
        "jobs": enriched,
        "generated_at": time.time(),
    }


@admin_router.post(
    "/{project_id}/{job_id}/cancel",
    response_model=AsyncJobStatusResponse,
    summary="Cancel any queued or running project job (Global Admin only)",
    operation_id="admin_cancel_job_v1",
)
def admin_cancel_job_v1(
    job_id: str,
    _admin: Dict[str, Any] = Depends(require_admin),
    auth: AuthorizedProjectContext = Depends(require_project_role("admin")),
) -> Dict[str, Any]:
    """Allow a global administrator to cancel any queued or running job."""
    _validate_job_id_or_400(job_id)
    cancelled = get_job_manager().request_cancel(auth.project_id, job_id)
    if cancelled is None:
        raise HTTPException(
            status_code=404, detail=f"Job '{job_id}' not found or expired."
        )
    return cancelled


class AdminCancelUserJobsResponse(BaseModel):
    """Count of active jobs cancelled for a specific user."""

    user_id: int
    cancelled_count: int


@admin_router.post(
    "/cancel-by-user/{user_id}",
    response_model=AdminCancelUserJobsResponse,
    summary="Cancel all queued or running jobs submitted by a user (Global Admin only)",
    operation_id="admin_cancel_user_jobs_v1",
)
def admin_cancel_user_jobs_v1(
    user_id: int,
    admin: Dict[str, Any] = Depends(require_admin),
) -> AdminCancelUserJobsResponse:
    """Cooperatively cancel all active background jobs belonging to ``user_id``."""
    cancelled = get_job_manager().cancel_jobs_for_user(int(user_id))
    with db_utils.get_db() as session:
        record_audit_event(
            session,
            user_id=int(admin["user_id"]),
            action="JOB_CANCEL",
            table_name="jobs",
            record_id=f"user:{user_id}",
            changes={"target_user_id": int(user_id), "cancelled_count": cancelled},
        )
    return AdminCancelUserJobsResponse(
        user_id=int(user_id),
        cancelled_count=cancelled,
    )


@admin_router.post(
    "/cleanup",
    response_model=AdminStorageCleanupResponse,
    summary="Trigger an immediate sweep of expired temp jobs, uploads, and caches (Global Admin only)",
    operation_id="admin_run_storage_cleanup_v1",
)
def admin_run_storage_cleanup_v1(
    _admin: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    """Run the production storage hygiene sweeper on demand and return refreshed telemetry."""
    summary = run_storage_cleanup()
    overview = get_job_manager().get_system_overview()
    return {
        "summary": summary,
        "total_removed": int(sum(summary.values())),
        "overview": overview,
    }
