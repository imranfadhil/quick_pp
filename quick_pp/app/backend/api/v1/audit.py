"""HTTP Mutation Audit Trail & Request-Correlation Middleware.

Automatically records all non-GET API mutations (``POST``, ``PUT``, ``PATCH``,
``DELETE``) under ``/api/v1/`` and ``/quick_pp/`` into the ``audit_log`` table
with request-correlation IDs (``X-Request-Id``), authenticated actor identity,
resource scope (``project_id``, ``well_name``), HTTP status, and outcome.

Auth endpoints (``/quick_pp/auth/``) already record granular UAM events via
``services/auth.py`` and are excluded here to prevent duplicate logging or
touching authentication flows.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote

from fastapi import Request, Response

from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import (
    decode_jwt_token,
    extract_token_from_request,
    is_demo_mode,
    record_audit_event,
)
from quick_pp.database import models as db_models

log = logging.getLogger(__name__)

MUTATION_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
AUDITED_PREFIXES = ("/api/v1/", "/quick_pp/")
EXCLUDED_PREFIXES = ("/quick_pp/auth/", "/quick_pp/demo/", "/quick_pp/uam/")

_PROJECT_ID_RE = re.compile(r"/projects/(\d+)(?=/|$)")
_WELL_NAME_RE = re.compile(r"/wells/([^/]+)(?=/|$)")
_REQUEST_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]{4,64}$")


def resolve_request_id(request: Request) -> str:
    """Reuse a validated incoming ``X-Request-Id`` header or generate a new correlation ID."""
    incoming = (request.headers.get("X-Request-Id") or "").strip()
    if incoming and _REQUEST_ID_SAFE_RE.match(incoming):
        return incoming
    return uuid.uuid4().hex[:16]


def should_audit_request(method: str, path: str) -> bool:
    """Return True if this HTTP request represents an auditable API mutation."""
    if method.upper() not in MUTATION_METHODS:
        return False
    if not path.startswith(AUDITED_PREFIXES):
        return False
    if path.startswith(EXCLUDED_PREFIXES):
        return False
    return True


def extract_resource_scope(path: str) -> Tuple[str, Optional[int], Optional[str], str]:
    """Parse ``(table_name, project_id, well_name, record_id)`` from an API path."""
    table_name = "api_v1" if path.startswith("/api/v1/") else "api_quick_pp"
    proj_match = _PROJECT_ID_RE.search(path)
    project_id = int(proj_match.group(1)) if proj_match else None

    well_search_region = path[proj_match.end() :] if proj_match else path
    well_matches = _WELL_NAME_RE.findall(well_search_region)
    well_name = unquote(well_matches[-1]) if well_matches else None

    parts = []
    if project_id is not None:
        parts.append(f"project:{project_id}")
    if well_name:
        parts.append(f"well:{well_name}")
    record_id = "/".join(parts) if parts else path[:256]
    return table_name, project_id, well_name, record_id


def _extract_actor_user_id(request: Request) -> Optional[int]:
    token = extract_token_from_request(request)
    if not token:
        return None
    try:
        payload = decode_jwt_token(token, expected_type="access")
        return int(payload["sub"])
    except Exception:
        return None


def _classify_outcome(status_code: int) -> str:
    if 200 <= status_code < 400:
        return "success"
    if 400 <= status_code < 500:
        return "client_error"
    return "server_error"


def record_http_mutation_audit(
    request: Request,
    status_code: int,
    request_id: str,
) -> None:
    """Persist a non-blocking ``AuditLog`` entry for a completed HTTP mutation."""
    if is_demo_mode():
        return
    method = request.method.upper()
    path = request.url.path
    if not should_audit_request(method, path):
        return

    table_name, project_id, well_name, record_id = extract_resource_scope(path)
    claimed_uid = _extract_actor_user_id(request)
    changes: Dict[str, Any] = {
        "request_id": request_id,
        "method": method,
        "path": path,
        "status_code": status_code,
        "outcome": _classify_outcome(status_code),
    }
    if project_id is not None:
        changes["project_id"] = project_id
    if well_name:
        changes["well_name"] = well_name

    try:
        with db_utils.get_db() as session:
            verified_uid: Optional[int] = None
            if claimed_uid is not None:
                if session.get(db_models.User, claimed_uid) is not None:
                    verified_uid = claimed_uid
                else:
                    changes["claimed_user_id"] = claimed_uid
            record_audit_event(
                session=session,
                user_id=verified_uid,
                action=method,
                table_name=table_name,
                record_id=record_id,
                changes=changes,
            )
    except Exception as exc:
        log.debug(
            "Mutation audit logging skipped for %s %s (%s): %s",
            method,
            path,
            request_id,
            exc,
        )


async def mutation_audit_middleware(request: Request, call_next) -> Response:
    """FastAPI HTTP middleware stamping ``X-Request-Id`` and auditing API mutations."""
    request_id = resolve_request_id(request)
    request.state.request_id = request_id
    status_code = 500
    try:
        response: Response = await call_next(request)
        status_code = response.status_code
        response.headers.setdefault("X-Request-Id", request_id)
        return response
    finally:
        if should_audit_request(request.method, request.url.path):
            await asyncio.to_thread(
                record_http_mutation_audit, request, status_code, request_id
            )
