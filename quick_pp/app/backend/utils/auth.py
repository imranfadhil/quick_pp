"""Self-hosted AWS Cognito-style Authentication, TOTP MFA, and RBAC utilities.

Provides:
- PBKDF2-HMAC-SHA256 password hashing & Cognito-grade password policy validation
- RFC 6238 Time-Based One-Time Password (TOTP) generation & verification
- HS256 JWT token creation & verification for session and multi-step auth challenges
- FastAPI dependencies for user authentication, admin authorization, and project RBAC
- Automatic initial admin bootstrapping & optional SMTP invitation delivery
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import smtplib
import struct
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import models as db_models

log = logging.getLogger(__name__)

# Cookie name used for browser sessions alongside Bearer header support
AUTH_COOKIE_NAME = "qpp_access_token"

# Role hierarchy for project-level access control
PROJECT_ROLE_RANK = {
    "viewer": 1,
    "editor": 2,
    "admin": 3,
}

# Campus-NAT-safe per-account progressive lockout constants
MAX_FAILED_LOGIN_ATTEMPTS = 5
LOGIN_LOCKOUT_SECONDS = 600  # 10 minutes
DEFAULT_INVITE_TTL_HOURS = 72

# Default workspace-wide governance & university lab settings
DEFAULT_WORKSPACE_SETTINGS: Dict[str, Any] = {
    "project_creation_policy": "all_users",  # all_users | admins_and_instructors | admins_only
    "default_mfa_policy": "required",  # required | optional (applies to non-admin students)
    "ai_assistant_policy": "enabled",  # enabled | native_only | disabled
    "openrouter_daily_user_limit": 50,  # 0 = unlimited
    "openrouter_allowed_models": [],  # empty list = all catalog models allowed
    "max_active_jobs_per_user": 2,  # 0 = unlimited (for non-admins)
    "max_projects_per_user": 0,  # 0 = unlimited (for non-admins)
    "invite_ttl_hours": DEFAULT_INVITE_TTL_HOURS,
    "announcement_banner": None,  # {"message": "...", "level": "info"|"warning"|"critical"} or None
}


def parse_iso_utc(raw: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_timestamp_expired(raw: Optional[str], *, now: Optional[datetime] = None) -> bool:
    """Return True when an ISO-8601 expiry timestamp exists and is in the past."""
    dt = parse_iso_utc(raw)
    if dt is None:
        return False
    ref = now or datetime.now(timezone.utc)
    return dt <= ref


def is_account_locked(user: db_models.User, *, now: Optional[datetime] = None) -> bool:
    """Return True if the user currently has an active failed-login lockout."""
    dt = parse_iso_utc(getattr(user, "locked_until", None))
    if dt is None:
        return False
    ref = now or datetime.now(timezone.utc)
    return dt > ref


def bump_user_token_version(user: db_models.User) -> int:
    """Increment ``user.token_version`` to immediately invalidate all prior access JWTs."""
    next_ver = int(getattr(user, "token_version", None) or 1) + 1
    user.token_version = next_ver
    return next_ver


def token_version_matches(payload: Dict[str, Any], user: db_models.User) -> bool:
    """Check whether a decoded JWT's ``tv`` claim matches ``user.token_version``.

    Legacy/test tokens without a ``tv`` claim remain valid only while
    ``user.token_version == 1``; any revocation bump immediately rejects them.
    """
    current_ver = int(getattr(user, "token_version", None) or 1)
    claimed = payload.get("tv")
    if claimed is None:
        return current_ver == 1
    try:
        return int(claimed) == current_ver
    except (TypeError, ValueError):
        return False


def compute_invite_expiry_iso(ttl_hours: int = DEFAULT_INVITE_TTL_HOURS) -> str:
    """Compute an ISO-8601 UTC invite expiration timestamp ``ttl_hours`` from now."""
    hours = max(1, min(720, int(ttl_hours or DEFAULT_INVITE_TTL_HOURS)))
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def get_all_workspace_settings(session: Session) -> Dict[str, Any]:
    """Return merged workspace governance settings (defaults overridden by DB rows)."""
    merged = dict(DEFAULT_WORKSPACE_SETTINGS)
    try:
        rows = session.execute(select(db_models.WorkspaceSetting)).scalars().all()
        for row in rows:
            if row.key in merged and isinstance(row.value, dict) and "v" in row.value:
                merged[row.key] = row.value["v"]
    except Exception as exc:
        log.debug("Workspace settings read fell back to defaults: %s", exc)
    return merged


def get_workspace_setting(session: Session, key: str, default: Any = None) -> Any:
    """Fetch a single workspace governance setting by key with fallback default."""
    fallback = DEFAULT_WORKSPACE_SETTINGS.get(key, default)
    try:
        row = session.get(db_models.WorkspaceSetting, key)
        if row is not None and isinstance(row.value, dict) and "v" in row.value:
            return row.value["v"]
    except Exception as exc:
        log.debug("Workspace setting '%s' fell back to default: %s", key, exc)
    return fallback


def set_workspace_setting(
    session: Session,
    key: str,
    value: Any,
    *,
    updated_by: Optional[int] = None,
) -> None:
    """Upsert a single workspace governance setting."""
    now_iso = datetime.now(timezone.utc).isoformat()
    row = session.get(db_models.WorkspaceSetting, key)
    if row is None:
        row = db_models.WorkspaceSetting(
            key=key,
            value={"v": value},
            updated_by=updated_by,
            updated_at=now_iso,
        )
        session.add(row)
    else:
        row.value = {"v": value}
        row.updated_by = updated_by
        row.updated_at = now_iso
        session.add(row)
    session.flush()


def user_is_cohort_staff(session: Session, user_id: int, cohort_id: int) -> bool:
    """Return True if ``user_id`` is an ``instructor`` or ``ta`` in ``cohort_id``."""
    cm = session.get(db_models.CohortMember, (int(cohort_id), int(user_id)))
    return cm is not None and cm.role in ("instructor", "ta")


def user_has_any_instructor_role(session: Session, user_id: int) -> bool:
    """Return True if ``user_id`` holds an ``instructor`` or ``ta`` role in any active cohort."""
    row = session.scalar(
        select(db_models.CohortMember.cohort_id)
        .join(
            db_models.Cohort,
            db_models.CohortMember.cohort_id == db_models.Cohort.cohort_id,
        )
        .where(
            db_models.CohortMember.user_id == int(user_id),
            db_models.CohortMember.role.in_(("instructor", "ta")),
            db_models.Cohort.is_archived == 0,
        )
        .limit(1)
    )
    return row is not None


def is_mfa_required_for_user(session: Session, user: db_models.User) -> bool:
    """Resolve effective TOTP MFA requirement for ``user``.

    Precedence:
    1. Global ``admin`` accounts and cohort ``instructor``/``ta`` accounts always require MFA.
    2. Explicit per-user override (``user.mfa_required`` is 0 or 1).
    3. Active cohort policy: if any cohort sets ``required`` -> required; else if any sets ``optional`` -> optional.
    4. Workspace setting ``default_mfa_policy`` (defaults to ``'required'``).
    """
    if (user.role or "user") == "admin":
        return True
    try:
        cohort_rows = session.execute(
            select(db_models.CohortMember.role, db_models.Cohort.mfa_policy)
            .join(
                db_models.Cohort,
                db_models.CohortMember.cohort_id == db_models.Cohort.cohort_id,
            )
            .where(
                db_models.CohortMember.user_id == int(user.user_id),
                db_models.Cohort.is_archived == 0,
            )
        ).all()
    except Exception:
        cohort_rows = []

    if any(r in ("instructor", "ta") for r, _ in cohort_rows):
        return True

    explicit = getattr(user, "mfa_required", None)
    if explicit is not None:
        return bool(int(explicit))

    policies = {str(p or "inherit").lower() for _, p in cohort_rows}
    if "required" in policies:
        return True
    if "optional" in policies:
        return False

    default_policy = str(
        get_workspace_setting(session, "default_mfa_policy", "required") or "required"
    ).lower()
    return default_policy != "optional"


def resolve_ai_policy_for_project(
    session: Session,
    project_id: Optional[int],
    user: Optional[Dict[str, Any]] = None,
) -> str:
    """Resolve effective AI Assistant policy (``enabled`` | ``native_only`` | ``disabled``).

    Global admins always retain ``enabled`` so instructors/admins can test and verify tools.
    """
    if user and user.get("role") == "admin":
        return "enabled"
    if project_id is not None:
        try:
            proj = session.get(db_models.Project, int(project_id))
            if proj is not None and proj.cohort_id is not None:
                cohort = session.get(db_models.Cohort, int(proj.cohort_id))
                if cohort is not None and cohort.ai_policy in (
                    "enabled",
                    "native_only",
                    "disabled",
                ):
                    return str(cohort.ai_policy)
        except Exception as exc:
            log.debug("Project cohort AI policy lookup skipped: %s", exc)
    policy = str(
        get_workspace_setting(session, "ai_assistant_policy", "enabled") or "enabled"
    ).lower()
    if policy in ("enabled", "native_only", "disabled"):
        return policy
    return "enabled"


def user_can_create_project(
    session: Session, user: Optional[Dict[str, Any]]
) -> Tuple[bool, Optional[str]]:
    """Evaluate workspace project creation policy and per-user project quota."""
    if user is None:
        return True, None
    if user.get("role") == "admin":
        return True, None

    uid = int(user["user_id"])
    policy = str(
        get_workspace_setting(session, "project_creation_policy", "all_users")
        or "all_users"
    ).lower()
    if policy == "admins_only":
        return (
            False,
            "Project creation is restricted to global administrators by workspace policy.",
        )
    if policy == "admins_and_instructors" and not user_has_any_instructor_role(
        session, uid
    ):
        return (
            False,
            "Project creation is restricted to administrators and course instructors/TAs.",
        )

    max_projs = int(get_workspace_setting(session, "max_projects_per_user", 0) or 0)
    if max_projs > 0:
        owned_count = (
            session.scalar(
                select(func.count(db_models.Project.project_id)).where(
                    db_models.Project.created_by == uid
                )
            )
            or 0
        )
        if int(owned_count) >= max_projs:
            return (
                False,
                f"Project quota reached ({owned_count}/{max_projs} projects). Ask an administrator to increase your quota.",
            )
    return True, None


def _get_secret_key() -> bytes:
    """Return the signing secret key for JWT tokens."""
    secret = (
        os.environ.get("QPP_AUTH_SECRET_KEY")
        or os.environ.get("POSTGRES_PASSWORD")
        or "quick-pp-default-cognito-uam-secret-key-change-in-prod"
    )
    return hashlib.sha256(secret.encode("utf-8")).digest()


# ---------------------------------------------------------------------------
# Password Hashing (PBKDF2-HMAC-SHA256) & Cognito Policy Validation
# ---------------------------------------------------------------------------

_PBKDF2_ITERATIONS = 600_000


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a 16-byte cryptographic salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii").rstrip("=")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii").rstrip("=")
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_b64}${dk_b64}"


def _b64url_decode(val: str) -> bytes:
    pad = "=" * ((4 - len(val) % 4) % 4)
    return base64.urlsafe_b64decode(val + pad)


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    if not stored_hash or not password:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
            return False
        iterations = int(parts[1])
        salt = _b64url_decode(parts[2])
        expected_dk = _b64url_decode(parts[3])
        actual_dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, iterations
        )
        return hmac.compare_digest(actual_dk, expected_dk)
    except Exception:
        return False


def validate_password_policy(password: str) -> Tuple[bool, List[str]]:
    """Validate password against AWS Cognito standard security policy.

    Requirements:
    - Minimum 8 characters
    - At least 1 uppercase letter
    - At least 1 lowercase letter
    - At least 1 numeric digit
    - At least 1 symbol / special character
    """
    errors: List[str] = []
    if len(password) < 8:
        errors.append("Password must be at least 8 characters long.")
    if not re.search(r"[A-Z]", password):
        errors.append("Password must contain at least one uppercase letter (A-Z).")
    if not re.search(r"[a-z]", password):
        errors.append("Password must contain at least one lowercase letter (a-z).")
    if not re.search(r"\d", password):
        errors.append("Password must contain at least one number (0-9).")
    if not re.search(r"[^A-Za-z0-9]", password):
        errors.append(
            "Password must contain at least one special character (e.g. !@#$%^&*)."
        )
    return (len(errors) == 0, errors)


def generate_temp_password(length: int = 12) -> str:
    """Generate a cryptographically random temporary password satisfying the Cognito policy."""
    upper = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    lower = "abcdefghijkmnopqrstuvwxyz"
    digits = "23456789"
    symbols = "!@#$%&*?"
    all_chars = upper + lower + digits + symbols

    chars = [
        secrets.choice(upper),
        secrets.choice(upper),
        secrets.choice(lower),
        secrets.choice(lower),
        secrets.choice(digits),
        secrets.choice(digits),
        secrets.choice(symbols),
        secrets.choice(symbols),
    ]
    while len(chars) < max(8, length):
        chars.append(secrets.choice(all_chars))

    # Shuffle using cryptographic randomness
    for i in range(len(chars) - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


# ---------------------------------------------------------------------------
# RFC 6238 TOTP (Time-Based One-Time Password)
# ---------------------------------------------------------------------------


def generate_totp_secret() -> str:
    """Generate a 160-bit Base32-encoded TOTP secret (32 characters, no padding)."""
    raw = secrets.token_bytes(20)
    return base64.b32encode(raw).decode("ascii").rstrip("=")


def _normalize_base32_secret(secret: str) -> bytes:
    cleaned = re.sub(r"\s+", "", secret).upper().rstrip("=")
    pad = "=" * ((8 - len(cleaned) % 8) % 8)
    return base64.b32decode(cleaned + pad, casefold=True)


def get_totp_code(
    secret: str, timestamp: Optional[float] = None, interval: int = 30, digits: int = 6
) -> str:
    """Compute the RFC 6238 6-digit TOTP code for `secret` at `timestamp`."""
    ts = time.time() if timestamp is None else timestamp
    counter = int(ts // interval)
    key = _normalize_base32_secret(secret)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(code_int % (10**digits)).zfill(digits)


def verify_totp_code(
    secret: str,
    code: str,
    timestamp: Optional[float] = None,
    valid_window: int = 1,
    interval: int = 30,
) -> bool:
    """Verify a 6-digit TOTP code allowing `±valid_window` 30-second steps for clock drift."""
    if not secret or not code:
        return False
    cleaned_code = re.sub(r"\s+", "", str(code))
    if not re.fullmatch(r"\d{6}", cleaned_code):
        return False
    ts = time.time() if timestamp is None else timestamp
    try:
        for step in range(-valid_window, valid_window + 1):
            candidate = get_totp_code(
                secret, timestamp=ts + step * interval, interval=interval
            )
            if hmac.compare_digest(candidate, cleaned_code):
                return True
    except Exception:
        return False
    return False


def build_otpauth_uri(username: str, secret: str, issuer: str = "quick_pp") -> str:
    """Build standard `otpauth://totp/...` URI for Authenticator QR codes."""
    label = f"{quote(issuer)}:{quote(username)}"
    return f"otpauth://totp/{label}?secret={quote(secret)}&issuer={quote(issuer)}"


# ---------------------------------------------------------------------------
# JWT Creation & Verification (HS256)
# ---------------------------------------------------------------------------


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def create_jwt_token(
    subject: int | str,
    token_type: str = "access",
    expires_in_seconds: int = 43200,
    extra_claims: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a signed HS256 JWT token."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload: Dict[str, Any] = {
        "sub": str(subject),
        "type": token_type,
        "iat": now,
        "exp": now + int(expires_in_seconds),
        "jti": secrets.token_hex(8),
    }
    if extra_claims:
        payload.update(extra_claims)

    header_b64 = _b64url_encode(
        json.dumps(header, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(_get_secret_key(), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def decode_jwt_token(token: str, expected_type: Optional[str] = None) -> Dict[str, Any]:
    """Decode and verify a signed HS256 JWT token."""
    if not token:
        raise ValueError("Missing authentication token")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed authentication token")

    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_get_secret_key(), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(sig_b64)

    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")

    payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    now = int(time.time())
    if int(payload.get("exp", 0)) < now:
        raise ValueError("Authentication token has expired")

    if expected_type and payload.get("type") != expected_type:
        raise ValueError(f"Invalid token type (expected '{expected_type}')")

    return payload


# ---------------------------------------------------------------------------
# User Serialization & Audit Logging
# ---------------------------------------------------------------------------


def serialize_user(
    user: db_models.User,
    session: Optional[Session] = None,
    *,
    memberships: Optional[List[Dict[str, Any]]] = None,
    cohort_memberships: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Serialize a `User` ORM instance into a safe dictionary (never exposing password/MFA secret)."""
    resolved_memberships: List[Dict[str, Any]] = []
    if memberships is not None:
        resolved_memberships = list(memberships)
    elif session is not None:
        rows = session.execute(
            select(db_models.ProjectMember, db_models.Project.name)
            .join(
                db_models.Project,
                db_models.ProjectMember.project_id == db_models.Project.project_id,
            )
            .where(db_models.ProjectMember.user_id == user.user_id)
        ).all()
        resolved_memberships = [
            {
                "project_id": pm.project_id,
                "project_name": proj_name,
                "role": pm.role,
            }
            for pm, proj_name in rows
        ]

    resolved_cohorts: List[Dict[str, Any]] = []
    if cohort_memberships is not None:
        resolved_cohorts = list(cohort_memberships)
    elif session is not None:
        try:
            c_rows = session.execute(
                select(
                    db_models.CohortMember,
                    db_models.Cohort.code,
                    db_models.Cohort.name,
                )
                .join(
                    db_models.Cohort,
                    db_models.CohortMember.cohort_id == db_models.Cohort.cohort_id,
                )
                .where(db_models.CohortMember.user_id == user.user_id)
            ).all()
            resolved_cohorts = [
                {
                    "cohort_id": cm.cohort_id,
                    "cohort_code": c_code,
                    "cohort_name": c_name,
                    "role": cm.role,
                    "group_label": cm.group_label,
                }
                for cm, c_code, c_name in c_rows
            ]
        except Exception:
            resolved_cohorts = []

    created_str = (
        user.created_at.isoformat()
        if hasattr(user.created_at, "isoformat")
        else str(user.created_at or "")
    )
    explicit_mfa = getattr(user, "mfa_required", None)
    locked_until = getattr(user, "locked_until", None)
    return {
        "user_id": user.user_id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name or "",
        "role": user.role or "user",
        "status": user.status or "FORCE_CHANGE_PASSWORD",
        "is_active": bool(user.is_active),
        "mfa_enabled": bool(user.mfa_enabled),
        "mfa_required": None if explicit_mfa is None else bool(int(explicit_mfa)),
        "has_invite_token": bool(user.invite_token),
        "invite_expires_at": getattr(user, "invite_expires_at", None),
        "expires_at": getattr(user, "expires_at", None),
        "is_locked_out": is_account_locked(user),
        "locked_until": locked_until,
        "failed_login_attempts": int(getattr(user, "failed_login_attempts", 0) or 0),
        "invited_by": user.invited_by,
        "last_login_at": user.last_login_at,
        "created_at": created_str,
        "project_memberships": resolved_memberships,
        "cohort_memberships": resolved_cohorts,
        "demo_mode": is_demo_mode(),
    }


def record_audit_event(
    session: Session,
    user_id: Optional[int],
    action: str,
    table_name: str,
    record_id: Optional[str] = None,
    changes: Optional[Dict[str, Any]] = None,
) -> None:
    """Write a UAM or data action to the `audit_log` table."""
    if is_demo_mode():
        return
    try:
        entry = db_models.AuditLog(
            user_id=user_id,
            action=action[:10],
            table_name=table_name[:100],
            record_id=str(record_id) if record_id is not None else None,
            timestamp=datetime.now(timezone.utc).isoformat(),
            changes=changes or {},
        )
        session.add(entry)
        session.flush()
    except Exception as exc:
        log.debug("Failed to record audit log entry: %s", exc)


# ---------------------------------------------------------------------------
# FastAPI Request Extractors & RBAC Dependencies
# ---------------------------------------------------------------------------


def extract_token_from_request(request: Request) -> Optional[str]:
    """Extract JWT token from `Authorization: Bearer <token>` header or `qpp_access_token` cookie."""
    auth_header = request.headers.get("Authorization") or request.headers.get(
        "authorization"
    )
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    return None


def is_demo_mode() -> bool:
    """Return True when running in the public interactive demo (`QPP_DEMO_MODE=true`)."""
    return os.environ.get("QPP_DEMO_MODE", "false").lower() in ("1", "true", "yes")


def get_demo_visitor_user() -> Dict[str, Any]:
    """Return the auto-authenticated admin user profile for public demo mode."""
    try:
        with get_db() as session:
            user = session.scalar(
                select(db_models.User).where(db_models.User.role == "admin").limit(1)
            )
            if user:
                u_dict = serialize_user(user, session=session)
                u_dict["status"] = "CONFIRMED"
                u_dict["mfa_enabled"] = True
                u_dict["demo_mode"] = True
                return u_dict
    except Exception:
        pass
    return {
        "user_id": 1,
        "username": "demo_visitor",
        "email": "demo@quickpp.local",
        "full_name": "Interactive Demo Visitor",
        "role": "admin",
        "status": "CONFIRMED",
        "is_active": True,
        "mfa_enabled": True,
        "has_invite_token": False,
        "invited_by": None,
        "last_login_at": None,
        "created_at": "",
        "project_memberships": [],
        "demo_mode": True,
    }


def get_current_user_optional(
    request: Request, *, include_memberships: bool = True
) -> Optional[Dict[str, Any]]:
    """Return the authenticated user dict if a valid access token is present, else None."""
    if is_demo_mode():
        return get_demo_visitor_user()

    token = extract_token_from_request(request)
    if not token:
        return None
    try:
        payload = decode_jwt_token(token, expected_type="access")
        user_id = int(payload["sub"])
        with get_db() as session:
            user = session.get(db_models.User, user_id)
            if not user or not user.is_active or user.status == "DISABLED":
                return None
            if not token_version_matches(payload, user):
                return None
            if is_timestamp_expired(getattr(user, "expires_at", None)):
                return None
            return serialize_user(
                user, session=session if include_memberships else None
            )
    except Exception:
        return None


def get_current_user_lightweight_optional(
    request: Request,
) -> Optional[Dict[str, Any]]:
    """Authenticate the current user without running a ProjectMember JOIN on every API call."""
    return get_current_user_optional(request, include_memberships=False)


def get_current_user(request: Request) -> Dict[str, Any]:
    """Require a valid, active authenticated user."""
    user = get_current_user_optional(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_admin(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Require the current user to have global `admin` role (disabled in public demo mode)."""
    if is_demo_mode():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User Access Management (UAM) is disabled in public demo mode.",
        )
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges are required for this action.",
        )
    return user


def check_project_permission(
    session: Session,
    user: Optional[Dict[str, Any]],
    project_id: int,
    min_role: str = "viewer",
    *,
    allow_locked: bool = False,
) -> str:
    """Verify whether `user` has at least `min_role` ('viewer', 'editor', 'admin') on `project_id`.

    Note: If `user` is None (e.g., internal CLI/test call without session header), allows access
    unless `QPP_STRICT_API_AUTH=true` is set. When `user` is authenticated, enforces full RBAC
    and project read-only lock/freeze state for write roles.
    """
    if user is None:
        if os.environ.get("QPP_STRICT_API_AUTH", "").lower() in ("1", "true", "yes"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required to access this project.",
            )
        return "admin"

    proj = session.get(db_models.Project, project_id)
    if not proj:
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found")

    if user.get("role") == "admin":
        return "admin"

    uid = int(user["user_id"])
    effective_role: Optional[str] = None

    membership = session.get(db_models.ProjectMember, (project_id, uid))
    if membership is not None:
        effective_role = membership.role
    elif proj.created_by == uid:
        effective_role = "admin"
    elif proj.cohort_id is not None and user_is_cohort_staff(
        session, uid, int(proj.cohort_id)
    ):
        # Cohort instructors/TAs can administer projects belonging to their cohort
        effective_role = "admin"

    if effective_role is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this project. Ask an administrator for an invitation.",
        )

    user_rank = PROJECT_ROLE_RANK.get(effective_role, 0)
    required_rank = PROJECT_ROLE_RANK.get(min_role, 1)
    if user_rank < required_rank:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Insufficient project permissions: '{min_role}' role required (your role is '{effective_role}').",
        )

    # Enforce read-only submission freeze/lock on write operations for non-global-admins
    is_locked = bool(getattr(proj, "is_locked", 0))
    if is_locked and required_rank >= PROJECT_ROLE_RANK["editor"] and not allow_locked:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "This project is currently locked (read-only freeze). "
                "Contact your administrator or instructor to unlock it before making changes."
            ),
        )
    return effective_role


# ---------------------------------------------------------------------------
# Bootstrap Initial Admin & Optional Email Sending
# ---------------------------------------------------------------------------


_BOOTSTRAP_ADMIN_VERIFIED_KEY: Optional[tuple[int, str]] = None
_DEFAULT_GET_DB = get_db


def bootstrap_default_admin() -> Optional[Dict[str, str]]:
    """Ensure at least one global administrator exists in the `users` table on startup.

    If no user exists in the database, creates the bootstrap administrator using:
    - `QPP_ADMIN_USERNAME` (default: `admin`)
    - `QPP_ADMIN_EMAIL` (default: `admin@quickpp.local`)
    - `QPP_ADMIN_PASSWORD` (default: `QuickPP@Admin2026!`)
    """
    global _BOOTSTRAP_ADMIN_VERIFIED_KEY
    from quick_pp.database.db_connector import DBConnector

    # Skip redundant DB round-trips on every login once an admin is confirmed for the live engine
    # (never skip when `get_db` is monkeypatched in tests).
    current_key = (os.getpid(), DBConnector._engine_url or "")
    if (
        get_db is _DEFAULT_GET_DB
        and DBConnector._engine is not None
        and ":memory:" not in (DBConnector._engine_url or "")
        and _BOOTSTRAP_ADMIN_VERIFIED_KEY == current_key
    ):
        return None

    admin_username = os.environ.get("QPP_ADMIN_USERNAME", "admin").strip() or "admin"
    admin_email = (
        os.environ.get("QPP_ADMIN_EMAIL", "admin@quickpp.local").strip()
        or "admin@quickpp.local"
    )
    admin_password = (
        os.environ.get("QPP_ADMIN_PASSWORD", "QuickPP@Admin2026!").strip()
        or "QuickPP@Admin2026!"
    )

    try:
        with get_db() as session:
            existing_admin = session.scalar(
                select(db_models.User).where(db_models.User.role == "admin")
            )
            if existing_admin is not None:
                _BOOTSTRAP_ADMIN_VERIFIED_KEY = (
                    os.getpid(),
                    DBConnector._engine_url or "",
                )
                return None

            invite_token = secrets.token_urlsafe(24)
            new_admin = db_models.User(
                username=admin_username,
                email=admin_email,
                full_name="System Administrator",
                hashed_password=hash_password(admin_password),
                role="admin",
                status="FORCE_CHANGE_PASSWORD",
                is_active=1,
                mfa_enabled=0,
                invite_token=invite_token,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            session.add(new_admin)
            session.flush()
            record_audit_event(
                session,
                user_id=new_admin.user_id,
                action="BOOTSTRAP",
                table_name="users",
                record_id=str(new_admin.user_id),
                changes={
                    "username": admin_username,
                    "role": "admin",
                    "status": "FORCE_CHANGE_PASSWORD",
                },
            )
            log.warning(
                "=================================================================\n"
                "  quick_pp UAM Bootstrap Administrator Created!\n"
                "  Username          : %s\n"
                "  Temporary Password: %s\n"
                "  Status            : FORCE_CHANGE_PASSWORD + MFA_SETUP_REQUIRED\n"
                "=================================================================",
                admin_username,
                admin_password,
            )
            return {
                "username": admin_username,
                "email": admin_email,
                "temp_password": admin_password,
                "invite_token": invite_token,
            }
    except Exception as exc:
        log.warning("Could not bootstrap default admin user: %s", exc)
        return None


def send_invitation_email(
    to_email: str,
    username: str,
    temp_password: str,
    invite_url: str,
    invited_by_name: str = "Administrator",
) -> Tuple[bool, str]:
    """Send an invitation email via SMTP if `SMTP_HOST` is configured in environment variables."""
    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    if not smtp_host:
        return (
            False,
            "SMTP_HOST not configured; use the generated invite link and temporary password.",
        )

    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_pass = os.environ.get("SMTP_PASSWORD", "").strip()
    smtp_from = os.environ.get(
        "SMTP_FROM", smtp_user or "noreply@quickpp.local"
    ).strip()
    use_tls = os.environ.get("SMTP_TLS", "true").lower() in ("1", "true", "yes")

    msg = EmailMessage()
    msg["Subject"] = "You have been invited to quick_pp Subsurface Workbench"
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(
        f"Hello {username},\n\n"
        f"You have been invited by {invited_by_name} to access the quick_pp Subsurface Petrophysical Workbench.\n\n"
        f"Sign-In URL       : {invite_url}\n"
        f"Username          : {username}\n"
        f"Temporary Password: {temp_password}\n\n"
        f"On your first sign-in, you will be prompted to set a permanent password and configure Multi-Factor Authentication (MFA) using an authenticator app (Google Authenticator, Microsoft Authenticator, Authy, or 1Password).\n"
    )

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            if use_tls:
                server.starttls()
            if smtp_user and smtp_pass:
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True, f"Invitation email sent to {to_email}"
    except Exception as exc:
        log.warning("Failed to send SMTP invitation email to %s: %s", to_email, exc)
        return False, f"SMTP delivery failed ({exc}); share the invite link manually."
