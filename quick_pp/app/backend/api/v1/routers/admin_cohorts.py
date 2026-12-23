"""Domain v1 Router: University Lab Cohorts, Bulk Onboarding, Template Provisioning, Audit Log & Lab Health.

Provides modular v1 endpoints for:
- Cohort / course section CRUD & member management (student / ta / instructor + group labels)
- Bulk CSV student onboarding with dry-run validation and offline credentials CSV export
- Master Template -> Cohort project cloning (per-student or per-group), 1-click reset, freeze/unfreeze, archive
- Cohort grading progress overview & batch export grading bundle (.zip)
- Scoped TA / Instructor triage (MFA reset, unlock, reinvite strictly within their cohort)
- Paginated, filterable, exportable Security Audit Log (CSV / JSON)
- Live Lab Health summary (active users, DB pool, Redis queue, storage footprint)
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services.job_manager import get_job_manager
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import (
    DEFAULT_INVITE_TTL_HOURS,
    bump_user_token_version,
    compute_invite_expiry_iso,
    generate_temp_password,
    get_current_user,
    get_workspace_setting,
    hash_password,
    is_demo_mode,
    parse_iso_utc,
    record_audit_event,
    require_admin,
    user_is_cohort_staff,
)
from quick_pp.core.errors import TenantAccessDeniedError
from quick_pp.database import models as db_models
from quick_pp.database.db_connector import DBConnector
from quick_pp.database.parquet_store import get_parquet_curve_store
from quick_pp.database.project_clone import clone_project, reset_project_from_template

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Admin Cohorts, Audit & Lab Health v1"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_admin_or_cohort_staff(
    session: Any, user: Dict[str, Any], cohort_id: int
) -> bool:
    """Return True if global admin; verify instructor/TA membership on ``cohort_id`` otherwise."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Cohort administration is disabled in public demo mode.",
        )
    if user.get("role") == "admin":
        return True
    uid = int(user["user_id"])
    if not user_is_cohort_staff(session, uid, int(cohort_id)):
        raise TenantAccessDeniedError(
            "Administrator or cohort instructor/TA privileges are required for this action.",
            context={"cohort_id": int(cohort_id)},
        )
    return False


def _build_invite_url(
    request: Request, base_url: Optional[str], username: str, invite_token: str
) -> str:
    origin = (
        (base_url or "").strip().rstrip("/")
        or os.environ.get("PUBLIC_URL", "").strip().rstrip("/")
        or str(request.base_url).rstrip("/")
    )
    return f"{origin}/login?username={quote(username)}&invite={quote(invite_token)}"


def _dir_bytes_safe(path: Path) -> int:
    try:
        if not path.is_dir():
            return 0
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    except OSError:
        return 0


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class CohortMemberItem(BaseModel):
    """Member enrolled in a cohort."""

    user_id: int
    username: str
    email: str
    full_name: str = ""
    global_role: str = "user"
    cohort_role: Literal["student", "ta", "instructor"]
    group_label: Optional[str] = None
    status: str = "CONFIRMED"
    is_active: bool = True
    mfa_enabled: bool = False
    is_locked_out: bool = False


class CohortSummaryItem(BaseModel):
    """Cohort overview row for Admin/Instructor console."""

    cohort_id: int
    code: str
    name: str
    description: str = ""
    mfa_policy: Literal["inherit", "required", "optional"] = "inherit"
    ai_policy: Literal["inherit", "enabled", "native_only", "disabled"] = "inherit"
    default_lock_at: Optional[str] = None
    expires_at: Optional[str] = None
    is_archived: bool = False
    student_count: int = 0
    staff_count: int = 0
    project_count: int = 0
    locked_project_count: int = 0
    created_at: str = ""


class CohortListResponse(BaseModel):
    """List of cohorts visible to the caller."""

    cohorts: List[CohortSummaryItem] = Field(default_factory=list)


class CohortCreateRequest(BaseModel):
    """Create a new course/lab cohort."""

    code: str = Field(..., min_length=2, max_length=64)
    name: str = Field(..., min_length=2, max_length=255)
    description: str = ""
    mfa_policy: Literal["inherit", "required", "optional"] = "inherit"
    ai_policy: Literal["inherit", "enabled", "native_only", "disabled"] = "inherit"
    default_lock_at: Optional[str] = None
    expires_at: Optional[str] = None


class CohortUpdateRequest(BaseModel):
    """Update cohort metadata or policies."""

    name: Optional[str] = None
    description: Optional[str] = None
    mfa_policy: Optional[Literal["inherit", "required", "optional"]] = None
    ai_policy: Optional[Literal["inherit", "enabled", "native_only", "disabled"]] = None
    default_lock_at: Optional[str] = None
    clear_default_lock_at: bool = False
    expires_at: Optional[str] = None
    clear_expires_at: bool = False
    is_archived: Optional[bool] = None


class CohortMembersResponse(BaseModel):
    """Members enrolled in a cohort."""

    cohort: CohortSummaryItem
    members: List[CohortMemberItem] = Field(default_factory=list)


class CohortMemberUpsertEntry(BaseModel):
    """Enroll or update a user inside a cohort."""

    user_id: int
    role: Literal["student", "ta", "instructor"] = "student"
    group_label: Optional[str] = None


class CohortMembersUpsertRequest(BaseModel):
    """Batch upsert cohort memberships."""

    members: List[CohortMemberUpsertEntry] = Field(default_factory=list)


class BulkInviteRowInput(BaseModel):
    """One student/staff row for bulk cohort onboarding."""

    username: str = Field(..., min_length=2, max_length=50)
    email: str = Field(..., min_length=3, max_length=255)
    full_name: str = ""
    cohort_role: Literal["student", "ta", "instructor"] = "student"
    group_label: Optional[str] = None


class BulkInviteRequest(BaseModel):
    """Bulk onboard students from structured rows or raw CSV text."""

    rows: List[BulkInviteRowInput] = Field(default_factory=list)
    csv_text: Optional[str] = None
    dry_run: bool = False
    base_url: Optional[str] = None


class BulkInviteResultRow(BaseModel):
    """Per-row outcome of bulk cohort onboarding."""

    username: str
    email: str
    full_name: str = ""
    cohort_role: str = "student"
    group_label: Optional[str] = None
    outcome: Literal["created", "enrolled_existing", "error"]
    detail: str = ""
    temp_password: Optional[str] = None
    invite_url: Optional[str] = None


class BulkInviteResponse(BaseModel):
    """Aggregate bulk invite result plus downloadable CSV for offline distribution."""

    cohort_id: int
    cohort_code: str
    dry_run: bool
    created_count: int
    enrolled_existing_count: int
    error_count: int
    results: List[BulkInviteResultRow] = Field(default_factory=list)
    credentials_csv: str = ""


class CohortProvisionRequest(BaseModel):
    """Clone a Master Template project to students or lab groups in a cohort."""

    template_project_id: int
    mode: Literal["per_student", "per_group"] = "per_student"
    name_prefix: Optional[str] = None
    skip_existing: bool = True
    async_mode: bool = True


class CohortProvisionResponse(BaseModel):
    """Immediate or async job handle for cohort workspace provisioning."""

    cohort_id: int
    mode: str
    async_job: Optional[Dict[str, Any]] = None
    created_count: int = 0
    skipped_count: int = 0
    created_projects: List[Dict[str, Any]] = Field(default_factory=list)
    skipped_names: List[str] = Field(default_factory=list)


class CohortFreezeResponse(BaseModel):
    """Result of freezing or unfreezing all projects in a cohort."""

    cohort_id: int
    is_locked: bool
    affected_projects: int


class CohortArchiveRequest(BaseModel):
    """Semester-end archival options for a cohort."""

    freeze_projects: bool = True
    disable_students: bool = False


class CohortArchiveResponse(BaseModel):
    """Summary of cohort semester-end archival."""

    cohort_id: int
    is_archived: bool
    frozen_projects: int
    disabled_students: int


class CohortProgressItem(BaseModel):
    """Grading/progress row for one project in a cohort."""

    project_id: int
    project_name: str
    student_usernames: List[str] = Field(default_factory=list)
    group_label: Optional[str] = None
    well_count: int = 0
    calc_runs_count: int = 0
    completed_modules: List[str] = Field(default_factory=list)
    last_calc_at: Optional[str] = None
    is_locked: bool = False
    template_source_id: Optional[int] = None
    updated_at: str = ""


class CohortProgressResponse(BaseModel):
    """Cohort-wide grading/progress snapshot."""

    cohort: CohortSummaryItem
    items: List[CohortProgressItem] = Field(default_factory=list)


class CohortStudentTriageRequest(BaseModel):
    """Scoped TA/Instructor triage action on a student in their cohort."""

    action: Literal["reset_mfa", "unlock", "reinvite"]
    base_url: Optional[str] = None


class CohortStudentTriageResponse(BaseModel):
    """Outcome of a scoped TA/Instructor student triage action."""

    cohort_id: int
    user_id: int
    username: str
    action: str
    message: str
    invitation: Optional[Dict[str, Any]] = None


class ResetFromTemplateRequest(BaseModel):
    """Optional template override when resetting a student project."""

    template_project_id: Optional[int] = None


class ResetFromTemplateResponse(BaseModel):
    """Result of resetting a project back to its template."""

    project_id: int
    name: str
    template_source_id: int
    template_name: str
    well_count: int


class AuditLogEntryItem(BaseModel):
    """Structured security/mutation audit log row."""

    log_id: int
    user_id: Optional[int] = None
    username: str = "system"
    action: str
    table_name: str
    record_id: Optional[str] = None
    timestamp: str = ""
    changes: Dict[str, Any] = Field(default_factory=dict)


class AdminAuditLogsResponse(BaseModel):
    """Paginated & filtered audit log response."""

    total: int
    limit: int
    offset: int
    logs: List[AuditLogEntryItem] = Field(default_factory=list)


class AdminLabHealthResponse(BaseModel):
    """Live server & lab capacity health metrics."""

    active_users_15m: int = 0
    total_users: int = 0
    locked_out_users: int = 0
    total_projects: int = 0
    locked_projects: int = 0
    template_projects: int = 0
    active_cohorts: int = 0
    db_dialect: str = "sqlite"
    db_pool_size: Optional[int] = None
    db_pool_checked_out: Optional[int] = None
    db_pool_overflow: Optional[int] = None
    jobs_queue_depth: int = 0
    jobs_running: int = 0
    active_workers: List[str] = Field(default_factory=list)
    jobs_dir_bytes: int = 0
    parquet_cache_bytes: int = 0
    uploads_dir_bytes: int = 0
    generated_at: str = ""


# ---------------------------------------------------------------------------
# Cohort Serialization & CSV Parser
# ---------------------------------------------------------------------------


def _serialize_cohort_summary(
    session: Any, cohort: db_models.Cohort
) -> CohortSummaryItem:
    cid = int(cohort.cohort_id)
    members = (
        session.execute(
            select(db_models.CohortMember.role).where(
                db_models.CohortMember.cohort_id == cid
            )
        )
        .scalars()
        .all()
    )
    student_count = sum(1 for r in members if r == "student")
    staff_count = sum(1 for r in members if r in ("ta", "instructor"))
    proj_rows = session.execute(
        select(db_models.Project.is_locked).where(
            db_models.Project.cohort_id == cid,
            db_models.Project.is_template == 0,
        )
    ).all()
    project_count = len(proj_rows)
    locked_count = sum(1 for (lk,) in proj_rows if bool(lk))
    return CohortSummaryItem(
        cohort_id=cid,
        code=cohort.code,
        name=cohort.name,
        description=cohort.description or "",
        mfa_policy=cohort.mfa_policy
        if cohort.mfa_policy in ("inherit", "required", "optional")
        else "inherit",
        ai_policy=cohort.ai_policy
        if cohort.ai_policy in ("inherit", "enabled", "native_only", "disabled")
        else "inherit",
        default_lock_at=cohort.default_lock_at,
        expires_at=cohort.expires_at,
        is_archived=bool(cohort.is_archived),
        student_count=student_count,
        staff_count=staff_count,
        project_count=project_count,
        locked_project_count=locked_count,
        created_at=str(cohort.created_at or ""),
    )


def _parse_csv_bulk_rows(csv_text: str) -> List[BulkInviteRowInput]:
    """Parse flexible CSV/TSV roster text (`username,email,full_name,role,group_label`)."""
    cleaned = csv_text.strip()
    if not cleaned:
        return []
    sample = cleaned.splitlines()[0]
    delimiter = (
        "\t"
        if "\t" in sample
        else (";" if ";" in sample and "," not in sample else ",")
    )
    reader = csv.reader(io.StringIO(cleaned), delimiter=delimiter)
    raw_rows = [
        [cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)
    ]
    if not raw_rows:
        return []

    first = [c.lower() for c in raw_rows[0]]
    has_header = any(
        h in first for h in ("username", "email", "student_id", "full_name", "name")
    )
    out: List[BulkInviteRowInput] = []

    if has_header:
        header = first
        for row in raw_rows[1:]:
            rec = {
                header[i]: row[i] if i < len(row) else "" for i in range(len(header))
            }
            email = rec.get("email", "").strip()
            username = (
                rec.get("username")
                or rec.get("student_id")
                or (email.split("@")[0] if "@" in email else "")
            ).strip()
            full_name = (rec.get("full_name") or rec.get("name") or "").strip()
            role = (
                (rec.get("cohort_role") or rec.get("role") or "student").strip().lower()
            )
            if role not in ("student", "ta", "instructor"):
                role = "student"
            group_label = (
                rec.get("group_label") or rec.get("group") or rec.get("team") or ""
            ).strip() or None
            if username and email:
                out.append(
                    BulkInviteRowInput(
                        username=username[:50],
                        email=email[:255],
                        full_name=full_name[:255],
                        cohort_role=role,  # type: ignore[arg-type]
                        group_label=group_label[:64] if group_label else None,
                    )
                )
    else:
        for row in raw_rows:
            if len(row) < 2:
                continue
            username = row[0].strip()
            email = row[1].strip()
            full_name = row[2].strip() if len(row) > 2 else ""
            role = (
                row[3].strip().lower() if len(row) > 3 and row[3].strip() else "student"
            )
            if role not in ("student", "ta", "instructor"):
                role = "student"
            group_label = row[4].strip() if len(row) > 4 and row[4].strip() else None
            if username and email:
                out.append(
                    BulkInviteRowInput(
                        username=username[:50],
                        email=email[:255],
                        full_name=full_name[:255],
                        cohort_role=role,  # type: ignore[arg-type]
                        group_label=group_label[:64] if group_label else None,
                    )
                )
    return out


# ---------------------------------------------------------------------------
# Cohort CRUD & Membership Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/admin/cohorts",
    response_model=CohortListResponse,
    summary="List cohorts (Global Admin sees all; Instructors/TAs see assigned cohorts)",
    operation_id="list_admin_cohorts_v1",
)
def list_admin_cohorts_v1(
    include_archived: bool = Query(True),
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortListResponse:
    """List cohorts visible to the authenticated administrator or instructor/TA."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Cohort administration is disabled in public demo mode.",
        )
    is_global_admin = current_user.get("role") == "admin"
    uid = int(current_user["user_id"])

    with db_utils.get_db() as session:
        stmt = select(db_models.Cohort).order_by(desc(db_models.Cohort.cohort_id))
        if not include_archived:
            stmt = stmt.where(db_models.Cohort.is_archived == 0)
        all_cohorts = session.execute(stmt).scalars().all()
        if not is_global_admin:
            staff_cids = set(
                session.execute(
                    select(db_models.CohortMember.cohort_id).where(
                        db_models.CohortMember.user_id == uid,
                        db_models.CohortMember.role.in_(("instructor", "ta")),
                    )
                )
                .scalars()
                .all()
            )
            cohorts = [c for c in all_cohorts if int(c.cohort_id) in staff_cids]
        else:
            cohorts = list(all_cohorts)
        return CohortListResponse(
            cohorts=[_serialize_cohort_summary(session, c) for c in cohorts]
        )


@router.post(
    "/admin/cohorts",
    response_model=CohortSummaryItem,
    summary="Create a new course or team cohort (Global Admin)",
    operation_id="create_admin_cohort_v1",
)
def create_admin_cohort_v1(
    req: CohortCreateRequest,
    admin: Dict[str, Any] = Depends(require_admin),
) -> CohortSummaryItem:
    """Create a new cohort with scoped MFA, AI, freeze, and expiry policies."""
    code = req.code.strip().upper()
    with db_utils.get_db() as session:
        dup = session.scalar(
            select(db_models.Cohort).where(
                func.lower(db_models.Cohort.code) == code.lower()
            )
        )
        if dup is not None:
            raise HTTPException(
                status_code=409, detail=f"Cohort code '{code}' already exists."
            )
        cohort = db_models.Cohort(
            code=code,
            name=req.name.strip(),
            description=req.description.strip(),
            mfa_policy=req.mfa_policy,
            ai_policy=req.ai_policy,
            default_lock_at=(req.default_lock_at or "").strip() or None,
            expires_at=(req.expires_at or "").strip() or None,
            is_archived=0,
            created_by=int(admin["user_id"]),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        session.add(cohort)
        session.flush()
        record_audit_event(
            session,
            user_id=int(admin["user_id"]),
            action="COHORT_ADD",
            table_name="cohorts",
            record_id=str(cohort.cohort_id),
            changes={
                "code": cohort.code,
                "name": cohort.name,
                "mfa_policy": cohort.mfa_policy,
                "ai_policy": cohort.ai_policy,
            },
        )
        return _serialize_cohort_summary(session, cohort)


@router.patch(
    "/admin/cohorts/{cohort_id}",
    response_model=CohortSummaryItem,
    summary="Update cohort metadata or lab policies (Global Admin or Cohort Instructor/TA)",
    operation_id="update_admin_cohort_v1",
)
def update_admin_cohort_v1(
    cohort_id: int,
    req: CohortUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortSummaryItem:
    """Update cohort name, description, MFA policy, AI/Exam policy, or schedule."""
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        changes: Dict[str, Any] = {"code": cohort.code}
        if req.name is not None and req.name.strip():
            cohort.name = req.name.strip()
            changes["name"] = cohort.name
        if req.description is not None:
            cohort.description = req.description.strip()
            changes["description"] = cohort.description
        if req.mfa_policy is not None:
            cohort.mfa_policy = req.mfa_policy
            changes["mfa_policy"] = req.mfa_policy
        if req.ai_policy is not None:
            cohort.ai_policy = req.ai_policy
            changes["ai_policy"] = req.ai_policy
        if req.clear_default_lock_at:
            cohort.default_lock_at = None
            changes["default_lock_at"] = None
        elif req.default_lock_at is not None:
            cohort.default_lock_at = req.default_lock_at.strip() or None
            changes["default_lock_at"] = cohort.default_lock_at
        if req.clear_expires_at:
            cohort.expires_at = None
            changes["expires_at"] = None
        elif req.expires_at is not None:
            cohort.expires_at = req.expires_at.strip() or None
            changes["expires_at"] = cohort.expires_at
        if req.is_archived is not None:
            cohort.is_archived = 1 if req.is_archived else 0
            changes["is_archived"] = req.is_archived
        session.add(cohort)
        session.flush()
        record_audit_event(
            session,
            user_id=int(current_user["user_id"]),
            action="COHORT_UPD",
            table_name="cohorts",
            record_id=str(cohort.cohort_id),
            changes=changes,
        )
        return _serialize_cohort_summary(session, cohort)


@router.delete(
    "/admin/cohorts/{cohort_id}",
    summary="Delete a cohort definition (Global Admin; detaches projects without deleting them)",
    operation_id="delete_admin_cohort_v1",
)
def delete_admin_cohort_v1(
    cohort_id: int,
    admin: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    """Delete a cohort row (associated projects remain intact with ``cohort_id=NULL``)."""
    with db_utils.get_db() as session:
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        code = cohort.code
        session.delete(cohort)
        session.flush()
        record_audit_event(
            session,
            user_id=int(admin["user_id"]),
            action="COHORT_DEL",
            table_name="cohorts",
            record_id=str(cohort_id),
            changes={"code": code},
        )
        return {"deleted": True, "cohort_id": int(cohort_id), "code": code}


@router.get(
    "/admin/cohorts/{cohort_id}/members",
    response_model=CohortMembersResponse,
    summary="List students and staff in a cohort",
    operation_id="list_cohort_members_v1",
)
def list_cohort_members_v1(
    cohort_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortMembersResponse:
    """Return enrolled students, TAs, and instructors in ``cohort_id``."""
    from quick_pp.app.backend.utils.auth import is_account_locked

    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        rows = session.execute(
            select(db_models.CohortMember, db_models.User)
            .join(
                db_models.User,
                db_models.CohortMember.user_id == db_models.User.user_id,
            )
            .where(db_models.CohortMember.cohort_id == int(cohort_id))
            .order_by(db_models.CohortMember.role, db_models.User.username)
        ).all()
        members = [
            CohortMemberItem(
                user_id=int(u.user_id),
                username=u.username,
                email=u.email,
                full_name=u.full_name or "",
                global_role=u.role or "user",
                cohort_role=cm.role
                if cm.role in ("student", "ta", "instructor")
                else "student",
                group_label=cm.group_label,
                status=u.status or "FORCE_CHANGE_PASSWORD",
                is_active=bool(u.is_active),
                mfa_enabled=bool(u.mfa_enabled),
                is_locked_out=is_account_locked(u),
            )
            for cm, u in rows
        ]
        return CohortMembersResponse(
            cohort=_serialize_cohort_summary(session, cohort),
            members=members,
        )


@router.post(
    "/admin/cohorts/{cohort_id}/members",
    response_model=CohortMembersResponse,
    summary="Enroll or update users in a cohort",
    operation_id="upsert_cohort_members_v1",
)
def upsert_cohort_members_v1(
    cohort_id: int,
    req: CohortMembersUpsertRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortMembersResponse:
    """Batch enroll or update users inside a cohort."""
    with db_utils.get_db() as session:
        is_global_admin = _require_admin_or_cohort_staff(
            session, current_user, cohort_id
        )
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        for entry in req.members:
            if not is_global_admin and entry.role in ("instructor", "ta"):
                raise TenantAccessDeniedError(
                    "Only global administrators can assign instructor or TA roles.",
                    context={"cohort_id": int(cohort_id)},
                )
            if session.get(db_models.User, int(entry.user_id)) is None:
                continue
            cm = session.get(
                db_models.CohortMember, (int(cohort_id), int(entry.user_id))
            )
            g_lbl = (entry.group_label or "").strip() or None
            if cm is None:
                session.add(
                    db_models.CohortMember(
                        cohort_id=int(cohort_id),
                        user_id=int(entry.user_id),
                        role=entry.role,
                        group_label=g_lbl,
                    )
                )
            else:
                cm.role = entry.role
                cm.group_label = g_lbl
        session.flush()
        record_audit_event(
            session,
            user_id=int(current_user["user_id"]),
            action="COHORT_MEM",
            table_name="cohort_members",
            record_id=str(cohort_id),
            changes={"count": len(req.members)},
        )
    return list_cohort_members_v1(cohort_id=cohort_id, current_user=current_user)


@router.delete(
    "/admin/cohorts/{cohort_id}/members/{user_id}",
    summary="Remove a user from a cohort",
    operation_id="remove_cohort_member_v1",
)
def remove_cohort_member_v1(
    cohort_id: int,
    user_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Unenroll ``user_id`` from ``cohort_id``."""
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cm = session.get(db_models.CohortMember, (int(cohort_id), int(user_id)))
        if cm is not None:
            session.delete(cm)
            session.flush()
        record_audit_event(
            session,
            user_id=int(current_user["user_id"]),
            action="COHORT_RMV",
            table_name="cohort_members",
            record_id=f"{cohort_id}:{user_id}",
            changes={"cohort_id": int(cohort_id), "user_id": int(user_id)},
        )
        return {"removed": True, "cohort_id": int(cohort_id), "user_id": int(user_id)}


# ---------------------------------------------------------------------------
# Bulk CSV Onboarding
# ---------------------------------------------------------------------------


@router.post(
    "/admin/cohorts/{cohort_id}/bulk-invite",
    response_model=BulkInviteResponse,
    summary="Bulk onboard students/staff via CSV or structured rows with dry-run & credentials CSV",
    operation_id="bulk_invite_cohort_v1",
)
def bulk_invite_cohort_v1(
    cohort_id: int,
    req: BulkInviteRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> BulkInviteResponse:
    """Validate (dry-run) or create/enroll 50+ students into ``cohort_id`` in one call."""
    rows: List[BulkInviteRowInput] = list(req.rows)
    if req.csv_text and req.csv_text.strip():
        rows.extend(_parse_csv_bulk_rows(req.csv_text))
    if not rows:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one student row or non-empty CSV text (username,email,full_name,role,group_label).",
        )
    if len(rows) > 500:
        raise HTTPException(
            status_code=400, detail="Bulk onboarding is limited to 500 rows per batch."
        )

    results: List[BulkInviteResultRow] = []
    created_count = 0
    enrolled_existing_count = 0
    error_count = 0

    with db_utils.get_db() as session:
        is_global_admin = _require_admin_or_cohort_staff(
            session, current_user, cohort_id
        )
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")

        invite_ttl = int(
            get_workspace_setting(session, "invite_ttl_hours", DEFAULT_INVITE_TTL_HOURS)
            or DEFAULT_INVITE_TTL_HOURS
        )
        seen_batch_usernames: set[str] = set()
        seen_batch_emails: set[str] = set()

        for row in rows:
            uname = row.username.strip()
            email = row.email.strip().lower()
            full_name = row.full_name.strip()
            c_role = row.cohort_role
            g_label = (row.group_label or "").strip() or None

            if not is_global_admin and c_role in ("instructor", "ta"):
                error_count += 1
                results.append(
                    BulkInviteResultRow(
                        username=uname,
                        email=email,
                        full_name=full_name,
                        cohort_role=c_role,
                        group_label=g_label,
                        outcome="error",
                        detail="Only global admins can onboard instructors/TAs.",
                    )
                )
                continue

            if "@" not in email or len(uname) < 2:
                error_count += 1
                results.append(
                    BulkInviteResultRow(
                        username=uname,
                        email=email,
                        full_name=full_name,
                        cohort_role=c_role,
                        group_label=g_label,
                        outcome="error",
                        detail="Invalid username or email format.",
                    )
                )
                continue

            if uname.lower() in seen_batch_usernames or email in seen_batch_emails:
                error_count += 1
                results.append(
                    BulkInviteResultRow(
                        username=uname,
                        email=email,
                        full_name=full_name,
                        cohort_role=c_role,
                        group_label=g_label,
                        outcome="error",
                        detail="Duplicate username or email within this CSV batch.",
                    )
                )
                continue
            seen_batch_usernames.add(uname.lower())
            seen_batch_emails.add(email)

            existing = session.scalar(
                select(db_models.User).where(
                    (func.lower(db_models.User.username) == uname.lower())
                    | (func.lower(db_models.User.email) == email)
                )
            )

            if existing is not None:
                enrolled_existing_count += 1
                if not req.dry_run:
                    cm = session.get(
                        db_models.CohortMember, (int(cohort_id), int(existing.user_id))
                    )
                    if cm is None:
                        session.add(
                            db_models.CohortMember(
                                cohort_id=int(cohort_id),
                                user_id=int(existing.user_id),
                                role=c_role,
                                group_label=g_label,
                            )
                        )
                    else:
                        cm.role = c_role
                        if g_label is not None:
                            cm.group_label = g_label
                results.append(
                    BulkInviteResultRow(
                        username=existing.username,
                        email=existing.email,
                        full_name=existing.full_name or full_name,
                        cohort_role=c_role,
                        group_label=g_label,
                        outcome="enrolled_existing",
                        detail="Existing account enrolled in cohort.",
                    )
                )
                continue

            created_count += 1
            if req.dry_run:
                results.append(
                    BulkInviteResultRow(
                        username=uname,
                        email=email,
                        full_name=full_name,
                        cohort_role=c_role,
                        group_label=g_label,
                        outcome="created",
                        detail="Ready to create & enroll (dry run).",
                    )
                )
                continue

            temp_password = generate_temp_password()
            invite_token = secrets.token_urlsafe(24)
            new_user = db_models.User(
                username=uname,
                email=email,
                full_name=full_name,
                hashed_password=hash_password(temp_password),
                role="user",
                status="FORCE_CHANGE_PASSWORD",
                is_active=1,
                mfa_enabled=0,
                mfa_secret=None,
                invite_token=invite_token,
                invite_expires_at=compute_invite_expiry_iso(invite_ttl),
                expires_at=cohort.expires_at,
                invited_by=int(current_user["user_id"]),
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            session.add(new_user)
            session.flush()
            session.add(
                db_models.CohortMember(
                    cohort_id=int(cohort_id),
                    user_id=int(new_user.user_id),
                    role=c_role,
                    group_label=g_label,
                )
            )
            invite_url = _build_invite_url(request, req.base_url, uname, invite_token)
            results.append(
                BulkInviteResultRow(
                    username=uname,
                    email=email,
                    full_name=full_name,
                    cohort_role=c_role,
                    group_label=g_label,
                    outcome="created",
                    detail="Created and enrolled.",
                    temp_password=temp_password,
                    invite_url=invite_url,
                )
            )

        if not req.dry_run:
            session.flush()
            record_audit_event(
                session,
                user_id=int(current_user["user_id"]),
                action="BULK_INV",
                table_name="cohorts",
                record_id=str(cohort_id),
                changes={
                    "cohort_code": cohort.code,
                    "created": created_count,
                    "enrolled_existing": enrolled_existing_count,
                    "errors": error_count,
                },
            )

        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(
            [
                "username",
                "email",
                "full_name",
                "cohort_role",
                "group_label",
                "outcome",
                "temp_password",
                "invite_url",
            ]
        )
        for r in results:
            if r.outcome != "error":
                writer.writerow(
                    [
                        r.username,
                        r.email,
                        r.full_name,
                        r.cohort_role,
                        r.group_label or "",
                        r.outcome,
                        r.temp_password or "",
                        r.invite_url or "",
                    ]
                )

        return BulkInviteResponse(
            cohort_id=int(cohort_id),
            cohort_code=cohort.code,
            dry_run=req.dry_run,
            created_count=created_count,
            enrolled_existing_count=enrolled_existing_count,
            error_count=error_count,
            results=results,
            credentials_csv="" if req.dry_run else csv_buf.getvalue(),
        )


# ---------------------------------------------------------------------------
# Template Provisioning, Reset, Freeze, Archive, Progress & Batch Export
# ---------------------------------------------------------------------------


@router.post(
    "/admin/cohorts/{cohort_id}/provision-projects",
    response_model=CohortProvisionResponse,
    summary="Clone a Master Template project to every student or group in a cohort",
    operation_id="provision_cohort_projects_v1",
)
def provision_cohort_projects_v1(
    cohort_id: int,
    req: CohortProvisionRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortProvisionResponse:
    """Provision isolated student/group workspaces from a template project (sync or async worker)."""
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        template = session.get(db_models.Project, int(req.template_project_id))
        if template is None:
            raise HTTPException(status_code=404, detail="Template project not found")

        if req.async_mode:
            job = get_job_manager().submit_task(
                project_id=int(template.project_id),
                job_type="cohort_provision_projects",
                task_name="cohort_provision_projects",
                task_payload={
                    "cohort_id": int(cohort_id),
                    "template_project_id": int(req.template_project_id),
                    "mode": req.mode,
                    "name_prefix": req.name_prefix or "",
                    "skip_existing": bool(req.skip_existing),
                },
                initial_stage=f"Queued cohort workspace provisioning for {cohort.code}...",
                submitted_by_user_id=int(current_user["user_id"]),
                submitted_by_username=str(current_user.get("username") or ""),
            )
            record_audit_event(
                session,
                user_id=int(current_user["user_id"]),
                action="COHORT_PRV",
                table_name="cohorts",
                record_id=str(cohort_id),
                changes={
                    "template_project_id": int(req.template_project_id),
                    "mode": req.mode,
                    "job_id": job.get("job_id"),
                },
            )
            return CohortProvisionResponse(
                cohort_id=int(cohort_id),
                mode=req.mode,
                async_job=job,
            )

        # Synchronous execution path (fast for small cohorts and tests)
        prefix = (req.name_prefix or "").strip() or f"{cohort.code} - {template.name}"
        member_rows = session.execute(
            select(db_models.CohortMember, db_models.User)
            .join(
                db_models.User,
                db_models.CohortMember.user_id == db_models.User.user_id,
            )
            .where(db_models.CohortMember.cohort_id == int(cohort_id))
            .order_by(db_models.User.username)
        ).all()
        staff_ids = [
            int(u.user_id)
            for cm, u in member_rows
            if cm.role in ("instructor", "ta") and u.is_active
        ]
        students = [
            (cm, u) for cm, u in member_rows if cm.role == "student" and u.is_active
        ]
        existing_names = {
            str(n).strip().lower()
            for (n,) in session.execute(select(db_models.Project.name)).all()
        }

        targets: List[tuple[str, List[tuple[int, str]], Optional[int]]] = []
        if req.mode == "per_group":
            groups: Dict[str, List[db_models.User]] = {}
            for cm, u in students:
                g_key = (cm.group_label or "").strip() or f"Student-{u.username}"
                groups.setdefault(g_key, []).append(u)
            for g_label, g_users in sorted(groups.items()):
                t_name = f"{prefix} ({g_label})"
                m_roles = [(int(u.user_id), "editor") for u in g_users] + [
                    (sid, "admin") for sid in staff_ids
                ]
                owner_id = staff_ids[0] if staff_ids else int(g_users[0].user_id)
                targets.append((t_name, m_roles, owner_id))
        else:
            for _, u in students:
                t_name = f"{prefix} ({u.username})"
                m_roles = [(int(u.user_id), "editor")] + [
                    (sid, "admin") for sid in staff_ids
                ]
                owner_id = staff_ids[0] if staff_ids else int(u.user_id)
                targets.append((t_name, m_roles, owner_id))

        created: List[Dict[str, Any]] = []
        skipped: List[str] = []
        for t_name, m_roles, owner_id in targets:
            if req.skip_existing and t_name.lower() in existing_names:
                skipped.append(t_name)
                continue
            cloned = clone_project(
                session,
                source_project_id=int(req.template_project_id),
                target_name=t_name,
                owner_user_id=owner_id,
                cohort_id=int(cohort_id),
                member_roles=m_roles,
            )
            existing_names.add(t_name.lower())
            created.append(cloned)

        record_audit_event(
            session,
            user_id=int(current_user["user_id"]),
            action="COHORT_PRV",
            table_name="cohorts",
            record_id=str(cohort_id),
            changes={
                "template_project_id": int(req.template_project_id),
                "mode": req.mode,
                "created_count": len(created),
                "skipped_count": len(skipped),
            },
        )
        return CohortProvisionResponse(
            cohort_id=int(cohort_id),
            mode=req.mode,
            created_count=len(created),
            skipped_count=len(skipped),
            created_projects=created,
            skipped_names=skipped,
        )


def _set_cohort_freeze_state(
    cohort_id: int, lock_state: bool, current_user: Dict[str, Any]
) -> CohortFreezeResponse:
    now_iso = datetime.now(timezone.utc).isoformat()
    actor_uid = int(current_user["user_id"])
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        projects = (
            session.execute(
                select(db_models.Project).where(
                    db_models.Project.cohort_id == int(cohort_id),
                    db_models.Project.is_template == 0,
                )
            )
            .scalars()
            .all()
        )
        for p in projects:
            p.is_locked = 1 if lock_state else 0
            p.locked_at = now_iso if lock_state else None
            p.locked_by = actor_uid if lock_state else None
            session.add(p)
        session.flush()
        record_audit_event(
            session,
            user_id=actor_uid,
            action="COHORT_LCK" if lock_state else "COHORT_ULK",
            table_name="cohorts",
            record_id=str(cohort_id),
            changes={"cohort_code": cohort.code, "affected_projects": len(projects)},
        )
        return CohortFreezeResponse(
            cohort_id=int(cohort_id),
            is_locked=lock_state,
            affected_projects=len(projects),
        )


@router.post(
    "/admin/cohorts/{cohort_id}/freeze",
    response_model=CohortFreezeResponse,
    summary="Freeze (read-only lock) all student projects in a cohort for submission deadline",
    operation_id="freeze_cohort_projects_v1",
)
def freeze_cohort_projects_v1(
    cohort_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortFreezeResponse:
    """Lock all non-template projects in ``cohort_id`` simultaneously."""
    return _set_cohort_freeze_state(cohort_id, True, current_user)


@router.post(
    "/admin/cohorts/{cohort_id}/unfreeze",
    response_model=CohortFreezeResponse,
    summary="Unfreeze (unlock) all student projects in a cohort",
    operation_id="unfreeze_cohort_projects_v1",
)
def unfreeze_cohort_projects_v1(
    cohort_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortFreezeResponse:
    """Unlock all non-template projects in ``cohort_id``."""
    return _set_cohort_freeze_state(cohort_id, False, current_user)


@router.post(
    "/admin/cohorts/{cohort_id}/archive",
    response_model=CohortArchiveResponse,
    summary="End-of-semester archive: archive cohort, optionally freeze projects & disable students",
    operation_id="archive_cohort_v1",
)
def archive_cohort_v1(
    cohort_id: int,
    req: CohortArchiveRequest,
    admin: Dict[str, Any] = Depends(require_admin),
) -> CohortArchiveResponse:
    """Archive a completed course cohort cleanly."""
    now_iso = datetime.now(timezone.utc).isoformat()
    admin_uid = int(admin["user_id"])
    frozen_count = 0
    disabled_count = 0
    with db_utils.get_db() as session:
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        cohort.is_archived = 1
        session.add(cohort)

        if req.freeze_projects:
            projects = (
                session.execute(
                    select(db_models.Project).where(
                        db_models.Project.cohort_id == int(cohort_id),
                        db_models.Project.is_template == 0,
                    )
                )
                .scalars()
                .all()
            )
            for p in projects:
                p.is_locked = 1
                p.locked_at = now_iso
                p.locked_by = admin_uid
                session.add(p)
                frozen_count += 1

        if req.disable_students:
            student_rows = (
                session.execute(
                    select(db_models.User)
                    .join(
                        db_models.CohortMember,
                        db_models.CohortMember.user_id == db_models.User.user_id,
                    )
                    .where(
                        db_models.CohortMember.cohort_id == int(cohort_id),
                        db_models.CohortMember.role == "student",
                    )
                )
                .scalars()
                .all()
            )
            for u in student_rows:
                if (u.role or "user") == "admin":
                    continue
                u.is_active = 0
                u.status = "DISABLED"
                bump_user_token_version(u)
                session.add(u)
                disabled_count += 1

        session.flush()
        record_audit_event(
            session,
            user_id=admin_uid,
            action="COHORT_ARC",
            table_name="cohorts",
            record_id=str(cohort_id),
            changes={
                "cohort_code": cohort.code,
                "frozen_projects": frozen_count,
                "disabled_students": disabled_count,
            },
        )
        return CohortArchiveResponse(
            cohort_id=int(cohort_id),
            is_archived=True,
            frozen_projects=frozen_count,
            disabled_students=disabled_count,
        )


@router.get(
    "/admin/cohorts/{cohort_id}/progress",
    response_model=CohortProgressResponse,
    summary="Get lightweight student project grading/progress summary for a cohort",
    operation_id="get_cohort_progress_v1",
)
def get_cohort_progress_v1(
    cohort_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortProgressResponse:
    """Summarize each student project's wells, completed CalcRun modules, and lock status."""
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")

        projects = (
            session.execute(
                select(db_models.Project)
                .where(
                    db_models.Project.cohort_id == int(cohort_id),
                    db_models.Project.is_template == 0,
                )
                .order_by(db_models.Project.name)
            )
            .scalars()
            .all()
        )
        cohort_members_map = {
            int(cm.user_id): (cm.role, cm.group_label)
            for cm in session.execute(
                select(db_models.CohortMember).where(
                    db_models.CohortMember.cohort_id == int(cohort_id)
                )
            )
            .scalars()
            .all()
        }

        items: List[CohortProgressItem] = []
        for proj in projects:
            pid = int(proj.project_id)
            well_count = (
                session.scalar(
                    select(func.count(db_models.Well.well_id)).where(
                        db_models.Well.project_id == pid
                    )
                )
                or 0
            )
            runs = session.execute(
                select(db_models.CalcRun.module, db_models.CalcRun.ts_utc)
                .where(db_models.CalcRun.project_id == pid)
                .order_by(desc(db_models.CalcRun.ts_utc))
            ).all()
            modules = sorted({str(m) for m, _ in runs if m})
            last_calc = str(runs[0][1]) if runs else None

            pm_rows = session.execute(
                select(db_models.User.user_id, db_models.User.username)
                .join(
                    db_models.ProjectMember,
                    db_models.ProjectMember.user_id == db_models.User.user_id,
                )
                .where(db_models.ProjectMember.project_id == pid)
            ).all()
            student_names: List[str] = []
            group_label: Optional[str] = None
            for uid, uname in pm_rows:
                cm_info = cohort_members_map.get(int(uid))
                if cm_info and cm_info[0] == "student":
                    student_names.append(uname)
                    if cm_info[1] and not group_label:
                        group_label = cm_info[1]

            items.append(
                CohortProgressItem(
                    project_id=pid,
                    project_name=proj.name,
                    student_usernames=sorted(student_names),
                    group_label=group_label,
                    well_count=int(well_count),
                    calc_runs_count=len(runs),
                    completed_modules=modules,
                    last_calc_at=last_calc,
                    is_locked=bool(getattr(proj, "is_locked", 0)),
                    template_source_id=getattr(proj, "template_source_id", None),
                    updated_at=str(proj.updated_at or ""),
                )
            )

        return CohortProgressResponse(
            cohort=_serialize_cohort_summary(session, cohort),
            items=items,
        )


@router.post(
    "/admin/cohorts/{cohort_id}/batch-export",
    summary="Enqueue an async grading bundle (.zip) export across all projects in a cohort",
    operation_id="batch_export_cohort_v1",
)
def batch_export_cohort_v1(
    cohort_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Submit a background ``cohort_batch_export`` job and return a pollable job handle."""
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cohort = session.get(db_models.Cohort, int(cohort_id))
        if cohort is None:
            raise HTTPException(status_code=404, detail="Cohort not found")
        first_proj = session.scalar(
            select(db_models.Project.project_id)
            .where(db_models.Project.cohort_id == int(cohort_id))
            .limit(1)
        )
        anchor_pid = int(first_proj) if first_proj is not None else 0
        job = get_job_manager().submit_task(
            project_id=anchor_pid,
            job_type="cohort_batch_export",
            task_name="cohort_batch_export",
            task_payload={"cohort_id": int(cohort_id)},
            initial_stage=f"Queued grading bundle export for {cohort.code}...",
            submitted_by_user_id=int(current_user["user_id"]),
            submitted_by_username=str(current_user.get("username") or ""),
        )
        record_audit_event(
            session,
            user_id=int(current_user["user_id"]),
            action="COHORT_EXP",
            table_name="cohorts",
            record_id=str(cohort_id),
            changes={"cohort_code": cohort.code, "job_id": job.get("job_id")},
        )
        return job


@router.post(
    "/admin/cohorts/{cohort_id}/students/{user_id}/triage",
    response_model=CohortStudentTriageResponse,
    summary="Scoped TA/Instructor student triage (reset MFA, unlock lockout, or reinvite)",
    operation_id="cohort_student_triage_v1",
)
def cohort_student_triage_v1(
    cohort_id: int,
    user_id: int,
    req: CohortStudentTriageRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CohortStudentTriageResponse:
    """Allow an Instructor/TA (or Global Admin) to triage a student strictly inside their cohort."""
    with db_utils.get_db() as session:
        _require_admin_or_cohort_staff(session, current_user, cohort_id)
        cm = session.get(db_models.CohortMember, (int(cohort_id), int(user_id)))
        if cm is None or cm.role != "student":
            raise HTTPException(
                status_code=404,
                detail="Target student is not enrolled in this cohort.",
            )
        user = session.get(db_models.User, int(user_id))
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        if (user.role or "user") == "admin":
            raise TenantAccessDeniedError(
                "Cohort staff cannot triage a global administrator account.",
                context={"cohort_id": int(cohort_id)},
            )

        invitation_payload: Optional[Dict[str, Any]] = None
        if req.action == "reset_mfa":
            user.mfa_secret = None
            user.mfa_enabled = 0
            if user.status == "CONFIRMED":
                user.status = "MFA_SETUP_REQUIRED"
            bump_user_token_version(user)
            msg = f"MFA reset for student '{user.username}'."
        elif req.action == "unlock":
            user.failed_login_attempts = 0
            user.locked_until = None
            msg = f"Sign-in lockout cleared for student '{user.username}'."
        else:
            invite_ttl = int(
                get_workspace_setting(
                    session, "invite_ttl_hours", DEFAULT_INVITE_TTL_HOURS
                )
                or DEFAULT_INVITE_TTL_HOURS
            )
            temp_pwd = generate_temp_password()
            inv_tok = secrets.token_urlsafe(24)
            user.hashed_password = hash_password(temp_pwd)
            user.invite_token = inv_tok
            user.invite_expires_at = compute_invite_expiry_iso(invite_ttl)
            user.status = "FORCE_CHANGE_PASSWORD"
            user.is_active = 1
            user.failed_login_attempts = 0
            user.locked_until = None
            bump_user_token_version(user)
            invite_url = _build_invite_url(
                request, req.base_url, user.username, inv_tok
            )
            invitation_payload = {
                "username": user.username,
                "email": user.email,
                "temp_password": temp_pwd,
                "invite_token": inv_tok,
                "invite_url": invite_url,
            }
            msg = (
                f"Regenerated temporary password and invite link for '{user.username}'."
            )

        session.add(user)
        session.flush()
        record_audit_event(
            session,
            user_id=int(current_user["user_id"]),
            action="TA_TRIAGE",
            table_name="users",
            record_id=str(user.user_id),
            changes={
                "cohort_id": int(cohort_id),
                "target_username": user.username,
                "triage_action": req.action,
            },
        )
        return CohortStudentTriageResponse(
            cohort_id=int(cohort_id),
            user_id=int(user.user_id),
            username=user.username,
            action=req.action,
            message=msg,
            invitation=invitation_payload,
        )


@router.post(
    "/admin/projects/{project_id}/reset-from-template",
    response_model=ResetFromTemplateResponse,
    summary="Reset a student project cleanly back to its Master Template",
    operation_id="reset_project_from_template_v1",
)
def reset_project_from_template_v1(
    req: ResetFromTemplateRequest,
    auth: AuthorizedProjectContext = Depends(
        require_project_role("admin", allow_locked=True)
    ),
) -> ResetFromTemplateResponse:
    """Wipe wells/curves/ancillary data on ``project_id`` and re-clone from its template."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403, detail="Template reset is disabled in public demo mode."
        )
    actor_uid = (
        int(auth.user["user_id"]) if auth.user and auth.user.get("user_id") else None
    )
    with db_utils.get_db() as session:
        try:
            res = reset_project_from_template(
                session,
                project_id=auth.project_id,
                template_project_id=req.template_project_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        db_service.invalidate_well_cache(project_id=auth.project_id)
        record_audit_event(
            session,
            user_id=actor_uid,
            action="PROJ_RESET",
            table_name="projects",
            record_id=str(auth.project_id),
            changes=res,
        )
        return ResetFromTemplateResponse(**res)


# ---------------------------------------------------------------------------
# Filterable, Paginated & Exportable Security Audit Log
# ---------------------------------------------------------------------------


def _query_filtered_audit_logs(
    session: Any,
    *,
    actor: Optional[str] = None,
    project_id: Optional[int] = None,
    action: Optional[str] = None,
    outcome: Optional[str] = None,
    request_id: Optional[str] = None,
    from_ts: Optional[str] = None,
    to_ts: Optional[str] = None,
) -> List[AuditLogEntryItem]:
    rows = session.execute(
        select(db_models.AuditLog, db_models.User.username)
        .outerjoin(
            db_models.User,
            db_models.AuditLog.user_id == db_models.User.user_id,
        )
        .order_by(desc(db_models.AuditLog.log_id))
        .limit(2000)
    ).all()

    actor_q = (actor or "").strip().lower()
    action_q = (action or "").strip().upper()
    outcome_q = (outcome or "").strip().lower()
    req_q = (request_id or "").strip().lower()
    from_dt = parse_iso_utc(from_ts)
    to_dt = parse_iso_utc(to_ts)

    matched: List[AuditLogEntryItem] = []
    for log_row, uname in rows:
        resolved_user = uname or "system"
        changes = log_row.changes if isinstance(log_row.changes, dict) else {}
        ts_str = str(log_row.timestamp or "")

        if actor_q and actor_q not in resolved_user.lower():
            continue
        if action_q and action_q != str(log_row.action or "").upper():
            continue
        if outcome_q and str(changes.get("outcome") or "").lower() != outcome_q:
            continue
        if req_q and req_q not in str(changes.get("request_id") or "").lower():
            continue
        if project_id is not None:
            pid_match = (
                changes.get("project_id") == project_id
                or str(log_row.record_id or "").startswith(f"project:{project_id}")
                or (
                    log_row.table_name == "projects"
                    and str(log_row.record_id or "") == str(project_id)
                )
            )
            if not pid_match:
                continue
        if from_dt or to_dt:
            row_dt = parse_iso_utc(ts_str)
            if row_dt is None:
                continue
            if from_dt and row_dt < from_dt:
                continue
            if to_dt and row_dt > to_dt:
                continue

        matched.append(
            AuditLogEntryItem(
                log_id=int(log_row.log_id),
                user_id=log_row.user_id,
                username=resolved_user,
                action=str(log_row.action or ""),
                table_name=str(log_row.table_name or ""),
                record_id=log_row.record_id,
                timestamp=ts_str,
                changes=changes,
            )
        )
    return matched


@router.get(
    "/admin/audit-logs",
    response_model=AdminAuditLogsResponse,
    summary="Query paginated & filterable security/mutation audit logs (Global Admin)",
    operation_id="query_admin_audit_logs_v1",
)
def query_admin_audit_logs_v1(
    actor: Optional[str] = Query(None),
    project_id: Optional[int] = Query(None),
    action: Optional[str] = Query(None),
    outcome: Optional[str] = Query(None),
    request_id: Optional[str] = Query(None),
    from_ts: Optional[str] = Query(None),
    to_ts: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    _admin: Dict[str, Any] = Depends(require_admin),
) -> AdminAuditLogsResponse:
    """Return filtered, paginated audit log entries."""
    with db_utils.get_db() as session:
        matched = _query_filtered_audit_logs(
            session,
            actor=actor,
            project_id=project_id,
            action=action,
            outcome=outcome,
            request_id=request_id,
            from_ts=from_ts,
            to_ts=to_ts,
        )
    total = len(matched)
    page = matched[offset : offset + limit]
    return AdminAuditLogsResponse(total=total, limit=limit, offset=offset, logs=page)


@router.get(
    "/admin/audit-logs/export",
    summary="Export filtered security audit logs as CSV or JSON (Global Admin)",
    operation_id="export_admin_audit_logs_v1",
)
def export_admin_audit_logs_v1(
    fmt: Literal["csv", "json"] = Query("csv"),
    actor: Optional[str] = Query(None),
    project_id: Optional[int] = Query(None),
    action: Optional[str] = Query(None),
    outcome: Optional[str] = Query(None),
    request_id: Optional[str] = Query(None),
    from_ts: Optional[str] = Query(None),
    to_ts: Optional[str] = Query(None),
    _admin: Dict[str, Any] = Depends(require_admin),
) -> Response:
    """Download filtered audit logs in CSV or JSON format."""
    with db_utils.get_db() as session:
        matched = _query_filtered_audit_logs(
            session,
            actor=actor,
            project_id=project_id,
            action=action,
            outcome=outcome,
            request_id=request_id,
            from_ts=from_ts,
            to_ts=to_ts,
        )

    if fmt == "json":
        payload = json.dumps([item.model_dump() for item in matched], indent=2)
        return Response(
            content=payload,
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="quick_pp_audit_logs.json"'
            },
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "log_id",
            "timestamp",
            "username",
            "user_id",
            "action",
            "table_name",
            "record_id",
            "changes_json",
        ]
    )
    for item in matched:
        writer.writerow(
            [
                item.log_id,
                item.timestamp,
                item.username,
                item.user_id if item.user_id is not None else "",
                item.action,
                item.table_name,
                item.record_id or "",
                json.dumps(item.changes, sort_keys=True),
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="quick_pp_audit_logs.csv"'
        },
    )


# ---------------------------------------------------------------------------
# Live Lab Capacity & Health Summary
# ---------------------------------------------------------------------------


@router.get(
    "/admin/health-summary",
    response_model=AdminLabHealthResponse,
    summary="Live university lab capacity, DB pool, Redis worker, and disk usage summary (Global Admin)",
    operation_id="get_admin_lab_health_v1",
)
def get_admin_lab_health_v1(
    _admin: Dict[str, Any] = Depends(require_admin),
) -> AdminLabHealthResponse:
    """Return real-time operational health metrics for the Admin Console header."""
    from quick_pp.app.backend.utils.auth import is_account_locked

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=15)

    with db_utils.get_db() as session:
        users = session.execute(select(db_models.User)).scalars().all()
        total_users = len(users)
        locked_out_users = sum(1 for u in users if is_account_locked(u, now=now))

        recent_audit_uids = set()
        recent_rows = session.execute(
            select(db_models.AuditLog.user_id, db_models.AuditLog.timestamp)
            .where(db_models.AuditLog.user_id.is_not(None))
            .order_by(desc(db_models.AuditLog.log_id))
            .limit(400)
        ).all()
        for uid, ts_raw in recent_rows:
            dt = parse_iso_utc(str(ts_raw or ""))
            if dt and dt >= cutoff:
                recent_audit_uids.add(int(uid))
        for u in users:
            dt = parse_iso_utc(u.last_login_at)
            if dt and dt >= cutoff:
                recent_audit_uids.add(int(u.user_id))

        projects = session.execute(select(db_models.Project)).scalars().all()
        total_projects = len(projects)
        locked_projects = sum(1 for p in projects if bool(getattr(p, "is_locked", 0)))
        template_projects = sum(
            1 for p in projects if bool(getattr(p, "is_template", 0))
        )
        active_cohorts = (
            session.scalar(
                select(func.count(db_models.Cohort.cohort_id)).where(
                    db_models.Cohort.is_archived == 0
                )
            )
            or 0
        )

    db_dialect = "sqlite"
    pool_size: Optional[int] = None
    pool_checked_out: Optional[int] = None
    pool_overflow: Optional[int] = None
    eng = DBConnector._engine
    if eng is not None:
        db_dialect = str(eng.dialect.name)
        pool = getattr(eng, "pool", None)
        if pool is not None and hasattr(pool, "size"):
            try:
                pool_size = int(pool.size())
                pool_checked_out = int(pool.checkedout())
                pool_overflow = int(pool.overflow())
            except Exception as exc:
                logger.debug("Pool metrics unavailable: %s", exc)

    jm = get_job_manager()
    overview = jm.get_system_overview()
    parquet_bytes = _dir_bytes_safe(get_parquet_curve_store().root_dir)
    uploads_bytes = _dir_bytes_safe(Path("uploads"))

    return AdminLabHealthResponse(
        active_users_15m=len(recent_audit_uids),
        total_users=total_users,
        locked_out_users=locked_out_users,
        total_projects=total_projects,
        locked_projects=locked_projects,
        template_projects=template_projects,
        active_cohorts=int(active_cohorts),
        db_dialect=db_dialect,
        db_pool_size=pool_size,
        db_pool_checked_out=pool_checked_out,
        db_pool_overflow=pool_overflow,
        jobs_queue_depth=int(overview.get("queue_depth", 0)),
        jobs_running=int((overview.get("counts") or {}).get("running", 0)),
        active_workers=list(overview.get("active_workers") or []),
        jobs_dir_bytes=int(overview.get("jobs_dir_bytes", 0)),
        parquet_cache_bytes=parquet_bytes,
        uploads_dir_bytes=uploads_bytes,
        generated_at=now.isoformat(),
    )
