"""Router-Level Tenant RBAC & Well-Ownership FastAPI Dependencies.

Eliminates manual per-endpoint authorization checks by enforcing project-level
RBAC (``viewer`` / ``editor`` / ``admin``) and cross-project well ownership
(IDOR protection) directly via FastAPI ``Depends(...)`` on domain routers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional

from fastapi import Depends, HTTPException, Path

from quick_pp.app.backend.utils.auth import (
    check_project_permission,
    get_current_user_optional,
)
from quick_pp.app.backend.utils.db import get_db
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


def require_project_role(
    min_role: RoleLevel = "viewer",
) -> Callable[..., AuthorizedProjectContext]:
    """Build a FastAPI dependency enforcing ``min_role`` on ``project_id``."""

    def _dependency(
        project_id: int = Path(..., ge=1, description="Target project ID"),
        user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
    ) -> AuthorizedProjectContext:
        with get_db() as session:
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
        return AuthorizedProjectContext(
            project_id=project_id,
            user=user,
            effective_role=role,
        )

    return _dependency


def _build_well_access_dep(min_role: RoleLevel) -> Callable[..., AuthorizedWellContext]:
    project_dep = require_project_role(min_role)

    def _well_dependency(
        well_name: str = Path(..., min_length=1, description="Target well name"),
        proj_ctx: AuthorizedProjectContext = Depends(project_dep),
    ) -> AuthorizedWellContext:
        with get_db() as session:
            well = (
                session.query(db_models.Well)
                .filter(
                    db_models.Well.project_id == proj_ctx.project_id,
                    db_models.Well.name == well_name,
                )
                .first()
            )
            if well is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Well '{well_name}' not found in project {proj_ctx.project_id}.",
                )
            return AuthorizedWellContext(
                project_id=proj_ctx.project_id,
                user=proj_ctx.user,
                effective_role=proj_ctx.effective_role,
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
