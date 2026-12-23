"""Domain v1 Router: Admin Project Governance, Delegated Member Access & Workspace Settings.

Provides modular, RBAC-protected endpoints for:
- Global Admin / Cohort Staff / Project Admin project inventory with metadata & Parquet footprint
- Project governance toggles (read-only lock/freeze, template flag, owner transfer, cohort link)
- Delegated project member management (Project Admins can manage members on their own project)
- Admin user session revocation, invite revocation, and campus-NAT-safe account unlock
- Workspace-wide governance settings (project creation policy, MFA policy, AI/Exam policy, quotas, banner)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import (
    DEFAULT_WORKSPACE_SETTINGS,
    bump_user_token_version,
    get_all_workspace_settings,
    get_current_user,
    get_workspace_setting,
    is_demo_mode,
    record_audit_event,
    require_admin,
    set_workspace_setting,
    user_is_cohort_staff,
)
from quick_pp.core.errors import TenantAccessDeniedError
from quick_pp.database import models as db_models
from quick_pp.database.parquet_store import get_parquet_curve_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Admin Projects & Governance v1"])


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class ProjectMemberItem(BaseModel):
    """Single user membership entry for a project."""

    user_id: int
    username: str
    email: str
    full_name: str = ""
    global_role: str = "user"
    project_role: Literal["viewer", "editor", "admin"]
    is_owner: bool = False
    is_active: bool = True


class AdminProjectSummaryItem(BaseModel):
    """Rich project governance inventory row."""

    project_id: int
    name: str
    description: str = ""
    poro_sat_basis: str = "total"
    owner_user_id: Optional[int] = None
    owner_username: Optional[str] = None
    well_count: int = 0
    member_count: int = 0
    is_template: bool = False
    is_locked: bool = False
    locked_at: Optional[str] = None
    locked_by: Optional[int] = None
    template_source_id: Optional[int] = None
    cohort_id: Optional[int] = None
    cohort_code: Optional[str] = None
    parquet_bytes: int = 0
    created_at: str = ""
    updated_at: str = ""
    members: List[ProjectMemberItem] = Field(default_factory=list)


class AdminProjectsListResponse(BaseModel):
    """Inventory of projects accessible for governance."""

    projects: List[AdminProjectSummaryItem] = Field(default_factory=list)


class ProjectGovernanceUpdateRequest(BaseModel):
    """Request payload for updating project governance metadata."""

    is_locked: Optional[bool] = None
    is_template: Optional[bool] = None
    owner_user_id: Optional[int] = None
    clear_owner: bool = False
    cohort_id: Optional[int] = None
    clear_cohort: bool = False


class ProjectGovernanceResponse(BaseModel):
    """Updated project governance state."""

    project_id: int
    name: str
    is_locked: bool
    locked_at: Optional[str] = None
    locked_by: Optional[int] = None
    is_template: bool
    owner_user_id: Optional[int] = None
    cohort_id: Optional[int] = None


class BulkMemberUpdateEntry(BaseModel):
    """One membership mutation; ``role=""`` removes the user from the project."""

    user_id: int
    role: Literal["", "viewer", "editor", "admin"]


class BulkProjectMembersRequest(BaseModel):
    """Bulk add/update/remove members on a single project."""

    assignments: List[BulkMemberUpdateEntry] = Field(default_factory=list)


class AvailableUserSummary(BaseModel):
    """Safe user summary for project member pickers."""

    user_id: int
    username: str
    email: str
    full_name: str = ""
    global_role: str = "user"
    is_active: bool = True


class ProjectMembersResponse(BaseModel):
    """Members list and assignable user directory for a project."""

    project_id: int
    project_name: str
    is_locked: bool = False
    owner_user_id: Optional[int] = None
    members: List[ProjectMemberItem] = Field(default_factory=list)
    available_users: List[AvailableUserSummary] = Field(default_factory=list)


class BulkProjectMembersResponse(BaseModel):
    """Result summary of bulk member assignment."""

    project_id: int
    updated_count: int
    removed_count: int
    members: List[ProjectMemberItem] = Field(default_factory=list)


class AdminUserActionResponse(BaseModel):
    """Result payload for admin user security actions."""

    user_id: int
    username: str
    message: str


class AnnouncementBannerConfig(BaseModel):
    """Optional workspace-wide announcement banner displayed in the workbench."""

    message: str = Field(..., min_length=1, max_length=500)
    level: Literal["info", "warning", "critical"] = "info"


class WorkspaceSettingsPayload(BaseModel):
    """Workspace-wide governance & university lab policy settings."""

    project_creation_policy: Literal[
        "all_users", "admins_and_instructors", "admins_only"
    ] = "all_users"
    default_mfa_policy: Literal["required", "optional"] = "required"
    ai_assistant_policy: Literal["enabled", "native_only", "disabled"] = "enabled"
    openrouter_daily_user_limit: int = Field(50, ge=0, le=10000)
    openrouter_allowed_models: List[str] = Field(default_factory=list)
    max_active_jobs_per_user: int = Field(2, ge=0, le=50)
    max_projects_per_user: int = Field(0, ge=0, le=500)
    invite_ttl_hours: int = Field(72, ge=1, le=720)
    announcement_banner: Optional[AnnouncementBannerConfig] = None


class WorkspaceSettingsPatchRequest(BaseModel):
    """Partial update payload for workspace governance settings."""

    project_creation_policy: Optional[
        Literal["all_users", "admins_and_instructors", "admins_only"]
    ] = None
    default_mfa_policy: Optional[Literal["required", "optional"]] = None
    ai_assistant_policy: Optional[Literal["enabled", "native_only", "disabled"]] = None
    openrouter_daily_user_limit: Optional[int] = Field(None, ge=0, le=10000)
    openrouter_allowed_models: Optional[List[str]] = None
    max_active_jobs_per_user: Optional[int] = Field(None, ge=0, le=50)
    max_projects_per_user: Optional[int] = Field(None, ge=0, le=500)
    invite_ttl_hours: Optional[int] = Field(None, ge=1, le=720)
    announcement_banner: Optional[AnnouncementBannerConfig] = None
    clear_announcement_banner: bool = False


class WorkspaceBannerResponse(BaseModel):
    """Lightweight workspace banner and AI policy payload for active browsers."""

    announcement_banner: Optional[AnnouncementBannerConfig] = None
    ai_assistant_policy: Literal["enabled", "native_only", "disabled"] = "enabled"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _project_parquet_bytes(project_id: int) -> int:
    try:
        store = get_parquet_curve_store()
        pdir = store.root_dir / f"project_{int(project_id)}"
        if not pdir.is_dir():
            return 0
        return sum(p.stat().st_size for p in pdir.rglob("*") if p.is_file())
    except OSError:
        return 0


def _load_project_members(
    session: Any, proj: db_models.Project
) -> List[ProjectMemberItem]:
    rows = session.execute(
        select(db_models.ProjectMember, db_models.User)
        .join(
            db_models.User,
            db_models.ProjectMember.user_id == db_models.User.user_id,
        )
        .where(db_models.ProjectMember.project_id == proj.project_id)
        .order_by(db_models.User.username)
    ).all()
    items: List[ProjectMemberItem] = []
    seen_uids = set()
    for pm, u in rows:
        seen_uids.add(int(u.user_id))
        items.append(
            ProjectMemberItem(
                user_id=int(u.user_id),
                username=u.username,
                email=u.email,
                full_name=u.full_name or "",
                global_role=u.role or "user",
                project_role=pm.role
                if pm.role in ("viewer", "editor", "admin")
                else "viewer",
                is_owner=(proj.created_by == u.user_id),
                is_active=bool(u.is_active),
            )
        )
    if proj.created_by is not None and int(proj.created_by) not in seen_uids:
        owner = session.get(db_models.User, int(proj.created_by))
        if owner is not None:
            items.append(
                ProjectMemberItem(
                    user_id=int(owner.user_id),
                    username=owner.username,
                    email=owner.email,
                    full_name=owner.full_name or "",
                    global_role=owner.role or "user",
                    project_role="admin",
                    is_owner=True,
                    is_active=bool(owner.is_active),
                )
            )
    return items


def _serialize_workspace_settings(raw: Dict[str, Any]) -> WorkspaceSettingsPayload:
    merged = {**DEFAULT_WORKSPACE_SETTINGS, **raw}
    raw_banner = merged.get("announcement_banner")
    banner = (
        AnnouncementBannerConfig(**raw_banner)
        if isinstance(raw_banner, dict) and raw_banner.get("message")
        else None
    )
    return WorkspaceSettingsPayload(
        project_creation_policy=merged["project_creation_policy"],
        default_mfa_policy=merged["default_mfa_policy"],
        ai_assistant_policy=merged["ai_assistant_policy"],
        openrouter_daily_user_limit=int(merged["openrouter_daily_user_limit"] or 0),
        openrouter_allowed_models=list(merged.get("openrouter_allowed_models") or []),
        max_active_jobs_per_user=int(merged["max_active_jobs_per_user"] or 0),
        max_projects_per_user=int(merged["max_projects_per_user"] or 0),
        invite_ttl_hours=int(merged["invite_ttl_hours"] or 72),
        announcement_banner=banner,
    )


# ---------------------------------------------------------------------------
# Admin Project Inventory & Governance Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/admin/projects",
    response_model=AdminProjectsListResponse,
    summary="List projects with governance metadata, well counts, members, and Parquet footprint",
    operation_id="list_admin_projects_v1",
)
def list_admin_projects_v1(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> AdminProjectsListResponse:
    """Return full project inventory for Global Admins, or administered projects for Instructors/TAs/Project Admins."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Admin project governance is disabled in public demo mode.",
        )
    is_global_admin = current_user.get("role") == "admin"
    uid = int(current_user["user_id"])

    with db_utils.get_db() as session:
        all_projects = (
            session.execute(
                select(db_models.Project).order_by(db_models.Project.project_id)
            )
            .scalars()
            .all()
        )
        if not is_global_admin:
            admin_pids = set(
                session.execute(
                    select(db_models.ProjectMember.project_id).where(
                        db_models.ProjectMember.user_id == uid,
                        db_models.ProjectMember.role == "admin",
                    )
                )
                .scalars()
                .all()
            )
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
            projects = [
                p
                for p in all_projects
                if p.project_id in admin_pids
                or p.created_by == uid
                or (p.cohort_id is not None and p.cohort_id in staff_cids)
            ]
        else:
            projects = list(all_projects)

        well_counts = dict(
            session.execute(
                select(
                    db_models.Well.project_id, func.count(db_models.Well.well_id)
                ).group_by(db_models.Well.project_id)
            ).all()
        )
        user_map = {
            int(u.user_id): u
            for u in session.execute(select(db_models.User)).scalars().all()
        }
        cohort_map = {
            int(c.cohort_id): c.code
            for c in session.execute(select(db_models.Cohort)).scalars().all()
        }

        member_rows = session.execute(select(db_models.ProjectMember)).scalars().all()
        members_by_pid: Dict[int, List[ProjectMemberItem]] = {}
        for pm in member_rows:
            u = user_map.get(int(pm.user_id))
            if u is None:
                continue
            members_by_pid.setdefault(int(pm.project_id), []).append(
                ProjectMemberItem(
                    user_id=int(u.user_id),
                    username=u.username,
                    email=u.email,
                    full_name=u.full_name or "",
                    global_role=u.role or "user",
                    project_role=pm.role
                    if pm.role in ("viewer", "editor", "admin")
                    else "viewer",
                    is_owner=False,
                    is_active=bool(u.is_active),
                )
            )

        out: List[AdminProjectSummaryItem] = []
        for p in projects:
            pid = int(p.project_id)
            p_members = []
            seen = set()
            for m in members_by_pid.get(pid, []):
                seen.add(m.user_id)
                p_members.append(
                    m.model_copy(update={"is_owner": (p.created_by == m.user_id)})
                )
            if p.created_by is not None and int(p.created_by) not in seen:
                owner_u = user_map.get(int(p.created_by))
                if owner_u is not None:
                    p_members.append(
                        ProjectMemberItem(
                            user_id=int(owner_u.user_id),
                            username=owner_u.username,
                            email=owner_u.email,
                            full_name=owner_u.full_name or "",
                            global_role=owner_u.role or "user",
                            project_role="admin",
                            is_owner=True,
                            is_active=bool(owner_u.is_active),
                        )
                    )
            p_members.sort(key=lambda x: x.username.lower())
            owner_obj = (
                user_map.get(int(p.created_by)) if p.created_by is not None else None
            )
            out.append(
                AdminProjectSummaryItem(
                    project_id=pid,
                    name=p.name,
                    description=p.description or "",
                    poro_sat_basis=db_service.get_project_poro_sat_basis(
                        pid, session=session
                    ),
                    owner_user_id=int(p.created_by)
                    if p.created_by is not None
                    else None,
                    owner_username=owner_obj.username if owner_obj else None,
                    well_count=int(well_counts.get(pid, 0)),
                    member_count=len(p_members),
                    is_template=bool(getattr(p, "is_template", 0)),
                    is_locked=bool(getattr(p, "is_locked", 0)),
                    locked_at=getattr(p, "locked_at", None),
                    locked_by=getattr(p, "locked_by", None),
                    template_source_id=getattr(p, "template_source_id", None),
                    cohort_id=getattr(p, "cohort_id", None),
                    cohort_code=cohort_map.get(int(p.cohort_id))
                    if getattr(p, "cohort_id", None) is not None
                    else None,
                    parquet_bytes=_project_parquet_bytes(pid),
                    created_at=str(p.created_at or ""),
                    updated_at=str(p.updated_at or ""),
                    members=p_members,
                )
            )
    return AdminProjectsListResponse(projects=out)


@router.patch(
    "/admin/projects/{project_id}/governance",
    response_model=ProjectGovernanceResponse,
    summary="Update project lock/freeze, template flag, owner, or cohort assignment",
    operation_id="update_project_governance_v1",
)
def update_project_governance_v1(
    req: ProjectGovernanceUpdateRequest,
    auth: AuthorizedProjectContext = Depends(
        require_project_role("admin", allow_locked=True)
    ),
) -> ProjectGovernanceResponse:
    """Update governance state on a project (Global Admin, Cohort Staff, or Project Admin)."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Project governance editing is disabled in public demo mode.",
        )
    actor = auth.user
    is_global_admin = bool(actor and actor.get("role") == "admin")
    actor_uid = int(actor["user_id"]) if actor and actor.get("user_id") else None

    with db_utils.get_db() as session:
        proj = session.get(db_models.Project, auth.project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")

        changes: Dict[str, Any] = {"project_name": proj.name}

        if req.is_locked is not None:
            proj.is_locked = 1 if req.is_locked else 0
            if req.is_locked:
                proj.locked_at = datetime.now(timezone.utc).isoformat()
                proj.locked_by = actor_uid
            else:
                proj.locked_at = None
                proj.locked_by = None
            changes["is_locked"] = req.is_locked

        if req.is_template is not None:
            can_toggle_template = is_global_admin or (
                actor_uid is not None
                and proj.cohort_id is not None
                and user_is_cohort_staff(session, actor_uid, int(proj.cohort_id))
            )
            if not can_toggle_template:
                raise TenantAccessDeniedError(
                    "Only global administrators or cohort instructors/TAs can mark a project as a template.",
                    context={"project_id": auth.project_id},
                )
            proj.is_template = 1 if req.is_template else 0
            changes["is_template"] = req.is_template

        if req.clear_owner:
            if not is_global_admin:
                raise TenantAccessDeniedError(
                    "Only global administrators can clear a project owner.",
                    context={"project_id": auth.project_id},
                )
            proj.created_by = None
            changes["owner_user_id"] = None
        elif req.owner_user_id is not None:
            new_owner = session.get(db_models.User, int(req.owner_user_id))
            if new_owner is None:
                raise HTTPException(
                    status_code=404, detail="Target owner user not found"
                )
            proj.created_by = int(new_owner.user_id)
            pm = session.get(
                db_models.ProjectMember, (auth.project_id, int(new_owner.user_id))
            )
            if pm is None:
                session.add(
                    db_models.ProjectMember(
                        project_id=auth.project_id,
                        user_id=int(new_owner.user_id),
                        role="admin",
                    )
                )
            else:
                pm.role = "admin"
            changes["owner_user_id"] = int(new_owner.user_id)
            changes["owner_username"] = new_owner.username

        if req.clear_cohort:
            if not is_global_admin:
                raise TenantAccessDeniedError(
                    "Only global administrators can detach a project from a cohort.",
                    context={"project_id": auth.project_id},
                )
            proj.cohort_id = None
            changes["cohort_id"] = None
        elif req.cohort_id is not None:
            cohort = session.get(db_models.Cohort, int(req.cohort_id))
            if cohort is None:
                raise HTTPException(status_code=404, detail="Cohort not found")
            can_assign_cohort = is_global_admin or (
                actor_uid is not None
                and user_is_cohort_staff(session, actor_uid, int(req.cohort_id))
            )
            if not can_assign_cohort:
                raise TenantAccessDeniedError(
                    "You do not have instructor/TA permissions on the target cohort.",
                    context={"cohort_id": req.cohort_id},
                )
            proj.cohort_id = int(cohort.cohort_id)
            changes["cohort_id"] = int(cohort.cohort_id)
            changes["cohort_code"] = cohort.code

        session.add(proj)
        session.flush()
        record_audit_event(
            session,
            user_id=actor_uid,
            action="PROJ_GOV",
            table_name="projects",
            record_id=str(proj.project_id),
            changes=changes,
        )
        return ProjectGovernanceResponse(
            project_id=int(proj.project_id),
            name=proj.name,
            is_locked=bool(proj.is_locked),
            locked_at=proj.locked_at,
            locked_by=proj.locked_by,
            is_template=bool(proj.is_template),
            owner_user_id=proj.created_by,
            cohort_id=proj.cohort_id,
        )


# ---------------------------------------------------------------------------
# Delegated Project Member Management (Global Admin OR Project Admin)
# ---------------------------------------------------------------------------


@router.get(
    "/projects/{project_id}/members",
    response_model=ProjectMembersResponse,
    summary="List project members and assignable users (Project Admin or Global Admin)",
    operation_id="list_project_members_v1",
)
def list_project_members_v1(
    auth: AuthorizedProjectContext = Depends(
        require_project_role("admin", allow_locked=True)
    ),
) -> ProjectMembersResponse:
    """Return all members on ``project_id`` plus assignable active users for the member picker."""
    with db_utils.get_db() as session:
        proj = session.get(db_models.Project, auth.project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        members = _load_project_members(session, proj)
        users = (
            session.execute(
                select(db_models.User)
                .where(db_models.User.is_active == 1)
                .order_by(db_models.User.username)
            )
            .scalars()
            .all()
        )
        available = [
            AvailableUserSummary(
                user_id=int(u.user_id),
                username=u.username,
                email=u.email,
                full_name=u.full_name or "",
                global_role=u.role or "user",
                is_active=bool(u.is_active),
            )
            for u in users
        ]
        return ProjectMembersResponse(
            project_id=int(proj.project_id),
            project_name=proj.name,
            is_locked=bool(getattr(proj, "is_locked", 0)),
            owner_user_id=proj.created_by,
            members=members,
            available_users=available,
        )


@router.post(
    "/projects/{project_id}/members/bulk",
    response_model=BulkProjectMembersResponse,
    summary="Bulk add, update, or remove project members (Project Admin or Global Admin)",
    operation_id="bulk_upsert_project_members_v1",
)
def bulk_upsert_project_members_v1(
    req: BulkProjectMembersRequest,
    auth: AuthorizedProjectContext = Depends(
        require_project_role("admin", allow_locked=True)
    ),
) -> BulkProjectMembersResponse:
    """Apply multiple member role changes on ``project_id`` in a single transaction."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Project member management is disabled in public demo mode.",
        )
    actor = auth.user
    is_global_admin = bool(actor and actor.get("role") == "admin")
    actor_uid = int(actor["user_id"]) if actor and actor.get("user_id") else None

    updated_count = 0
    removed_count = 0
    audit_items: List[Dict[str, Any]] = []

    with db_utils.get_db() as session:
        proj = session.get(db_models.Project, auth.project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")

        for entry in req.assignments:
            target = session.get(db_models.User, int(entry.user_id))
            if target is None:
                continue
            if not is_global_admin and (target.role or "user") == "admin":
                # Non-global Project Admins cannot alter Global Admin access
                continue

            pm = session.get(
                db_models.ProjectMember, (auth.project_id, int(target.user_id))
            )
            if entry.role == "":
                if not is_global_admin and actor_uid == int(target.user_id):
                    raise HTTPException(
                        status_code=400,
                        detail="You cannot revoke your own Project Admin membership.",
                    )
                if pm is not None:
                    session.delete(pm)
                    removed_count += 1
                if proj.created_by == target.user_id:
                    proj.created_by = None
                    session.add(proj)
                audit_items.append({"username": target.username, "role": "revoked"})
            else:
                if pm is not None:
                    pm.role = entry.role
                else:
                    session.add(
                        db_models.ProjectMember(
                            project_id=auth.project_id,
                            user_id=int(target.user_id),
                            role=entry.role,
                        )
                    )
                updated_count += 1
                audit_items.append({"username": target.username, "role": entry.role})

        session.flush()
        record_audit_event(
            session,
            user_id=actor_uid,
            action="PROJ_BULK",
            table_name="project_members",
            record_id=str(proj.project_id),
            changes={
                "project": proj.name,
                "updated": updated_count,
                "removed": removed_count,
                "entries": audit_items[:50],
            },
        )
        members = _load_project_members(session, proj)
        return BulkProjectMembersResponse(
            project_id=int(proj.project_id),
            updated_count=updated_count,
            removed_count=removed_count,
            members=members,
        )


@router.delete(
    "/projects/{project_id}/members/{user_id}",
    response_model=BulkProjectMembersResponse,
    summary="Remove a user from a project (Project Admin or Global Admin)",
    operation_id="remove_project_member_v1",
)
def remove_project_member_v1(
    user_id: int,
    auth: AuthorizedProjectContext = Depends(
        require_project_role("admin", allow_locked=True)
    ),
) -> BulkProjectMembersResponse:
    """Revoke a user's access to ``project_id`` (clearing hidden creator ownership if needed)."""
    return bulk_upsert_project_members_v1(
        BulkProjectMembersRequest(
            assignments=[BulkMemberUpdateEntry(user_id=user_id, role="")]
        ),
        auth=auth,
    )


# ---------------------------------------------------------------------------
# Admin User Security Controls (Revoke Sessions, Revoke Invite, Unlock)
# ---------------------------------------------------------------------------


@router.post(
    "/admin/users/{user_id}/revoke-sessions",
    response_model=AdminUserActionResponse,
    summary="Force sign-out a user by incrementing their JWT token_version (Global Admin)",
    operation_id="admin_revoke_user_sessions_v1",
)
def admin_revoke_user_sessions_v1(
    user_id: int,
    admin: Dict[str, Any] = Depends(require_admin),
) -> AdminUserActionResponse:
    """Immediately invalidate all existing access JWTs for ``user_id``."""
    with db_utils.get_db() as session:
        user = session.get(db_models.User, int(user_id))
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        new_ver = bump_user_token_version(user)
        session.add(user)
        session.flush()
        record_audit_event(
            session,
            user_id=int(admin["user_id"]),
            action="REVOKE_SES",
            table_name="users",
            record_id=str(user.user_id),
            changes={"username": user.username, "token_version": new_ver},
        )
        return AdminUserActionResponse(
            user_id=int(user.user_id),
            username=user.username,
            message=f"All active sessions for '{user.username}' have been revoked.",
        )


@router.post(
    "/admin/users/{user_id}/revoke-invite",
    response_model=AdminUserActionResponse,
    summary="Invalidate an unused invitation link for a user (Global Admin)",
    operation_id="admin_revoke_user_invite_v1",
)
def admin_revoke_user_invite_v1(
    user_id: int,
    admin: Dict[str, Any] = Depends(require_admin),
) -> AdminUserActionResponse:
    """Clear ``invite_token`` and ``invite_expires_at`` so the pending invite link stops working."""
    with db_utils.get_db() as session:
        user = session.get(db_models.User, int(user_id))
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        user.invite_token = None
        user.invite_expires_at = None
        session.add(user)
        session.flush()
        record_audit_event(
            session,
            user_id=int(admin["user_id"]),
            action="REVOKE_INV",
            table_name="users",
            record_id=str(user.user_id),
            changes={"username": user.username},
        )
        return AdminUserActionResponse(
            user_id=int(user.user_id),
            username=user.username,
            message=f"Pending invitation link for '{user.username}' revoked.",
        )


@router.post(
    "/admin/users/{user_id}/unlock",
    response_model=AdminUserActionResponse,
    summary="Clear failed-login lockout for a user (Global Admin)",
    operation_id="admin_unlock_user_v1",
)
def admin_unlock_user_v1(
    user_id: int,
    admin: Dict[str, Any] = Depends(require_admin),
) -> AdminUserActionResponse:
    """Reset ``failed_login_attempts`` and ``locked_until`` so a locked student can sign in immediately."""
    with db_utils.get_db() as session:
        user = session.get(db_models.User, int(user_id))
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        user.failed_login_attempts = 0
        user.locked_until = None
        session.add(user)
        session.flush()
        record_audit_event(
            session,
            user_id=int(admin["user_id"]),
            action="UNLOCK_USR",
            table_name="users",
            record_id=str(user.user_id),
            changes={"username": user.username},
        )
        return AdminUserActionResponse(
            user_id=int(user.user_id),
            username=user.username,
            message=f"Sign-in lockout cleared for '{user.username}'.",
        )


# ---------------------------------------------------------------------------
# Workspace Governance Settings & Public Banner
# ---------------------------------------------------------------------------


@router.get(
    "/admin/settings",
    response_model=WorkspaceSettingsPayload,
    summary="Read workspace governance & university lab settings (Global Admin)",
    operation_id="get_admin_settings_v1",
)
def get_admin_settings_v1(
    _admin: Dict[str, Any] = Depends(require_admin),
) -> WorkspaceSettingsPayload:
    """Return merged workspace-wide policies (project creation, MFA, AI/Exam mode, quotas, banner)."""
    with db_utils.get_db() as session:
        return _serialize_workspace_settings(get_all_workspace_settings(session))


@router.patch(
    "/admin/settings",
    response_model=WorkspaceSettingsPayload,
    summary="Update workspace governance & university lab settings (Global Admin)",
    operation_id="update_admin_settings_v1",
)
def update_admin_settings_v1(
    req: WorkspaceSettingsPatchRequest,
    admin: Dict[str, Any] = Depends(require_admin),
) -> WorkspaceSettingsPayload:
    """Persist partial updates to workspace governance settings."""
    admin_uid = int(admin["user_id"])
    updated_keys: Dict[str, Any] = {}
    with db_utils.get_db() as session:
        scalar_fields = (
            "project_creation_policy",
            "default_mfa_policy",
            "ai_assistant_policy",
            "openrouter_daily_user_limit",
            "openrouter_allowed_models",
            "max_active_jobs_per_user",
            "max_projects_per_user",
            "invite_ttl_hours",
        )
        for field in scalar_fields:
            val = getattr(req, field)
            if val is not None:
                set_workspace_setting(session, field, val, updated_by=admin_uid)
                updated_keys[field] = val

        if req.clear_announcement_banner:
            set_workspace_setting(
                session, "announcement_banner", None, updated_by=admin_uid
            )
            updated_keys["announcement_banner"] = None
        elif req.announcement_banner is not None:
            banner_dict = req.announcement_banner.model_dump()
            set_workspace_setting(
                session, "announcement_banner", banner_dict, updated_by=admin_uid
            )
            updated_keys["announcement_banner"] = banner_dict

        if updated_keys:
            record_audit_event(
                session,
                user_id=admin_uid,
                action="SETTINGS",
                table_name="workspace_settings",
                record_id="global",
                changes=updated_keys,
            )
        return _serialize_workspace_settings(get_all_workspace_settings(session))


@router.get(
    "/workspace/banner",
    response_model=WorkspaceBannerResponse,
    summary="Get active workspace announcement banner and AI assistant policy",
    operation_id="get_workspace_banner_v1",
)
def get_workspace_banner_v1() -> WorkspaceBannerResponse:
    """Return active global announcement banner and default AI assistant policy for workbench UI."""
    with db_utils.get_db() as session:
        raw_banner = get_workspace_setting(session, "announcement_banner", None)
        ai_policy = str(
            get_workspace_setting(session, "ai_assistant_policy", "enabled")
            or "enabled"
        )
    banner = (
        AnnouncementBannerConfig(**raw_banner)
        if isinstance(raw_banner, dict) and raw_banner.get("message")
        else None
    )
    if ai_policy not in ("enabled", "native_only", "disabled"):
        ai_policy = "enabled"
    return WorkspaceBannerResponse(
        announcement_banner=banner,
        ai_assistant_policy=ai_policy,  # type: ignore[arg-type]
    )
