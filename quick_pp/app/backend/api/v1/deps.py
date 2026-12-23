"""Router-Level Tenant RBAC & Well-Ownership FastAPI Dependencies.

Eliminates manual per-endpoint authorization checks by enforcing project-level
RBAC (``viewer`` / ``editor`` / ``admin``) and cross-project well ownership
(IDOR protection) directly via FastAPI ``Depends(...)`` on domain routers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional

from fastapi import HTTPException, Path, Request

from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import (
    check_project_permission,
    decode_jwt_token,
    extract_token_from_request,
    get_demo_visitor_user,
    is_demo_mode,
    is_timestamp_expired,
    serialize_user,
    token_version_matches,
)
from quick_pp.core.errors import TenantAccessDeniedError
from quick_pp.database import models as db_models

RoleLevel = Literal["viewer", "editor", "admin"]


@dataclass(frozen=True)
class AuthorizedProjectContext:
    """Authorized project-scoped request context returned by :func:`require_project_role`."""

    project_id: int
    user: Optional[Dict[str, Any]]
    effective_role: str


@dataclass(frozen=True)
class AuthorizedWellContext(AuthorizedProjectContext):
    """Authorized well-scoped request context verifying project ownership and RBAC role."""

    well_id: int
    well_name: str


def _resolve_user_in_session(
    request: Request, session: Any
) -> Optional[Dict[str, Any]]:
    """Resolve the current authenticated user inside an existing DB session (zero extra checkouts)."""
    if is_demo_mode():
        return get_demo_visitor_user()
    token = extract_token_from_request(request)
    if not token:
        return None
    try:
        payload = decode_jwt_token(token, expected_type="access")
        user_id = int(payload["sub"])
    except Exception:
        return None
    user = session.get(db_models.User, user_id)
    if not user or not user.is_active or user.status == "DISABLED":
        return None
    if not token_version_matches(payload, user):
        return None
    if is_timestamp_expired(getattr(user, "expires_at", None)):
        return None
    return serialize_user(user, session=None)


def require_project_role(
    min_role: RoleLevel = "viewer",
    *,
    allow_locked: bool = False,
) -> Callable[..., AuthorizedProjectContext]:
    """Build a FastAPI dependency enforcing ``min_role`` on ``project_id`` in one DB session."""

    def _dependency(
        request: Request,
        project_id: int = Path(..., ge=1, description="Target project ID"),
    ) -> AuthorizedProjectContext:
        with db_utils.get_db() as session:
            user = _resolve_user_in_session(request, session)
            try:
                role = check_project_permission(
                    session,
                    user,
                    project_id,
                    min_role=min_role,
                    allow_locked=allow_locked,
                )
            except HTTPException as exc:
                if exc.status_code == 403:
                    raise TenantAccessDeniedError(
                        str(exc.detail),
                        context={"project_id": project_id, "required_role": min_role},
                    ) from exc
                raise
        return AuthorizedProjectContext(
            project_id=project_id,
            user=user,
            effective_role=role,
        )

    return _dependency


def _build_well_access_dep(min_role: RoleLevel) -> Callable[..., AuthorizedWellContext]:
    def _well_dependency(
        request: Request,
        project_id: int = Path(..., ge=1, description="Target project ID"),
        well_name: str = Path(..., min_length=1, description="Target well name"),
    ) -> AuthorizedWellContext:
        # Consolidate user auth, project RBAC, and well ownership lookup into ONE DB session.
        with db_utils.get_db() as session:
            user = _resolve_user_in_session(request, session)
            try:
                role = check_project_permission(
                    session, user, project_id, min_role=min_role
                )
            except HTTPException as exc:
                if exc.status_code == 403:
                    raise TenantAccessDeniedError(
                        str(exc.detail),
                        context={"project_id": project_id, "required_role": min_role},
                    ) from exc
                raise
            well = (
                session.query(db_models.Well)
                .filter(
                    db_models.Well.project_id == project_id,
                    db_models.Well.name == well_name,
                )
                .first()
            )
            if well is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Well '{well_name}' not found in project {project_id}.",
                )
            return AuthorizedWellContext(
                project_id=project_id,
                user=user,
                effective_role=role,
                well_id=int(well.well_id),
                well_name=str(well.name),
            )

    return _well_dependency


require_well_read_access = _build_well_access_dep("viewer")
require_well_write_access = _build_well_access_dep("editor")

__all__ = [
    "AuthorizedProjectContext",
    "AuthorizedWellContext",
    "RoleLevel",
    "require_project_role",
    "require_well_read_access",
    "require_well_write_access",
]
