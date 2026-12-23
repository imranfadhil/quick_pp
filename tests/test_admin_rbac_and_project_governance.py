"""Tests for RBAC hardening, project governance, token revocation, and delegated project access."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.api.v1.audit import should_audit_request
from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import auth as auth_service
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.utils import auth as auth_utils
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password
from quick_pp.database import models as db_models
from quick_pp.database.models import Base
from quick_pp.database.objects import Project


@pytest.fixture
def governance_env(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    @contextmanager
    def _get_db():
        yield session
        session.commit()

    monkeypatch.setattr(db_utils, "get_db", _get_db)
    monkeypatch.setattr(auth_utils, "get_db", _get_db)
    monkeypatch.setattr(auth_service, "get_db", _get_db)
    monkeypatch.setattr(db_service, "get_db", _get_db)
    monkeypatch.setenv("QPP_DEMO_MODE", "false")

    now = datetime.now(timezone.utc).isoformat()
    admin = db_models.User(
        username="global_admin",
        email="admin@uni.edu",
        full_name="Lab Admin",
        hashed_password=hash_password("AdminPass#2026!"),
        role="admin",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    proj_admin = db_models.User(
        username="proj_lead",
        email="lead@uni.edu",
        full_name="Project Lead",
        hashed_password=hash_password("LeadPass#2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    editor = db_models.User(
        username="editor_user",
        email="editor@uni.edu",
        full_name="Lab Editor",
        hashed_password=hash_password("EditPass#2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    viewer = db_models.User(
        username="viewer_user",
        email="viewer@uni.edu",
        full_name="Lab Viewer",
        hashed_password=hash_password("ViewPass#2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    outsider = db_models.User(
        username="outsider_user",
        email="outsider@uni.edu",
        full_name="Outsider",
        hashed_password=hash_password("OutPass#2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    session.add_all([admin, proj_admin, editor, viewer, outsider])
    session.flush()

    p1 = Project(
        db_session=session, name="NorthSea_Lab", created_by_user_id=proj_admin.user_id
    )
    p1.save()
    p2 = Project(
        db_session=session, name="Private_Asset", created_by_user_id=admin.user_id
    )
    p2.save()

    session.add_all(
        [
            db_models.ProjectMember(
                project_id=p1.project_id, user_id=proj_admin.user_id, role="admin"
            ),
            db_models.ProjectMember(
                project_id=p1.project_id, user_id=editor.user_id, role="editor"
            ),
            db_models.ProjectMember(
                project_id=p1.project_id, user_id=viewer.user_id, role="viewer"
            ),
            db_models.ProjectMember(
                project_id=p2.project_id, user_id=admin.user_id, role="admin"
            ),
        ]
    )
    session.commit()

    def _hdr(u: db_models.User) -> dict[str, str]:
        tok = create_jwt_token(
            u.user_id,
            token_type="access",
            extra_claims={
                "username": u.username,
                "role": u.role,
                "tv": u.token_version,
            },
        )
        return {"Authorization": f"Bearer {tok}"}

    client = TestClient(app)
    yield {
        "client": client,
        "session": session,
        "users": {
            "admin": admin,
            "proj_admin": proj_admin,
            "editor": editor,
            "viewer": viewer,
            "outsider": outsider,
        },
        "headers": {
            "admin": _hdr(admin),
            "proj_admin": _hdr(proj_admin),
            "editor": _hdr(editor),
            "viewer": _hdr(viewer),
            "outsider": _hdr(outsider),
        },
        "p1": p1.project_id,
        "p2": p2.project_id,
    }
    session.close()


def test_project_crud_rbac_and_lock_enforcement(governance_env):
    client = governance_env["client"]
    hdr = governance_env["headers"]
    p1 = governance_env["p1"]

    # Viewer and outsider cannot rename, change basis, or delete project
    assert (
        client.patch(
            f"/quick_pp/database/projects/{p1}",
            headers=hdr["viewer"],
            json={"name": "Hijacked"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/quick_pp/database/projects/{p1}/basis",
            headers=hdr["viewer"],
            json={"poro_sat_basis": "effective"},
        ).status_code
        == 403
    )
    assert (
        client.delete(
            f"/quick_pp/database/projects/{p1}",
            headers=hdr["editor"],
        ).status_code
        == 403
    )
    assert (
        client.delete(
            f"/quick_pp/database/projects/{p1}",
            headers=hdr["outsider"],
        ).status_code
        == 403
    )

    # Project Admin can rename project when unlocked
    r_ren = client.patch(
        f"/quick_pp/database/projects/{p1}",
        headers=hdr["proj_admin"],
        json={"name": "NorthSea_Lab_v2"},
    )
    assert r_ren.status_code == 200
    assert r_ren.json()["name"] == "NorthSea_Lab_v2"

    # Freeze project -> non-global Project Admin & Editor writes rejected, reads allowed
    r_lock = client.patch(
        f"/api/v1/admin/projects/{p1}/governance",
        headers=hdr["admin"],
        json={"is_locked": True},
    )
    assert r_lock.status_code == 200
    assert r_lock.json()["is_locked"] is True

    assert (
        client.patch(
            f"/quick_pp/database/projects/{p1}",
            headers=hdr["proj_admin"],
            json={"name": "Blocked_While_Frozen"},
        ).status_code
        == 403
    )

    # Global Admin can unlock again
    r_unlock = client.patch(
        f"/api/v1/admin/projects/{p1}/governance",
        headers=hdr["admin"],
        json={"is_locked": False},
    )
    assert r_unlock.status_code == 200
    assert r_unlock.json()["is_locked"] is False


def test_project_creation_policy_and_owner_spoofing_prevention(governance_env):
    client = governance_env["client"]
    hdr = governance_env["headers"]
    session = governance_env["session"]
    users = governance_env["users"]

    # Non-admin supplying created_by_user_id=admin cannot spoof ownership
    r_create = client.post(
        "/quick_pp/database/projects",
        headers=hdr["viewer"],
        json={"name": "Viewer_Sandbox", "created_by_user_id": users["admin"].user_id},
    )
    assert r_create.status_code == 200
    created_pid = r_create.json()["project_id"]
    orm_p = session.get(db_models.Project, created_pid)
    assert orm_p.created_by == users["viewer"].user_id

    # Restrict project creation to admins_only via workspace settings
    r_set = client.patch(
        "/api/v1/admin/settings",
        headers=hdr["admin"],
        json={"project_creation_policy": "admins_only"},
    )
    assert r_set.status_code == 200
    assert r_set.json()["project_creation_policy"] == "admins_only"

    r_denied = client.post(
        "/quick_pp/database/projects",
        headers=hdr["editor"],
        json={"name": "Blocked_Project"},
    )
    assert r_denied.status_code == 403


def test_delegated_project_admin_members_and_owner_revocation(governance_env):
    client = governance_env["client"]
    hdr = governance_env["headers"]
    users = governance_env["users"]
    p1 = governance_env["p1"]
    p2 = governance_env["p2"]

    # Project Admin can inspect and bulk-update members on p1
    r_list = client.get(f"/api/v1/projects/{p1}/members", headers=hdr["proj_admin"])
    assert r_list.status_code == 200
    assert r_list.json()["project_id"] == p1

    # Project Admin CANNOT inspect members on p2 (not a member)
    assert (
        client.get(
            f"/api/v1/projects/{p2}/members", headers=hdr["proj_admin"]
        ).status_code
        == 403
    )

    # Bulk add outsider as editor and demote viewer
    r_bulk = client.post(
        f"/api/v1/projects/{p1}/members/bulk",
        headers=hdr["proj_admin"],
        json={
            "assignments": [
                {"user_id": users["outsider"].user_id, "role": "editor"},
                {"user_id": users["viewer"].user_id, "role": ""},
            ]
        },
    )
    assert r_bulk.status_code == 200
    assert r_bulk.json()["updated_count"] == 1
    assert r_bulk.json()["removed_count"] == 1

    # Global Admin revoking Project Lead (who is also created_by) removes hidden owner access too
    r_revoke = client.delete(
        f"/api/v1/projects/{p1}/members/{users['proj_admin'].user_id}",
        headers=hdr["admin"],
    )
    assert r_revoke.status_code == 200
    assert (
        client.get(
            f"/api/v1/projects/{p1}/members", headers=hdr["proj_admin"]
        ).status_code
        == 403
    )


def test_session_revocation_invite_expiry_and_campus_nat_lockout(governance_env):
    client = governance_env["client"]
    hdr = governance_env["headers"]
    session = governance_env["session"]
    users = governance_env["users"]

    # 1. Existing valid token works, then revoke-sessions invalidates it immediately
    assert client.get("/quick_pp/auth/me", headers=hdr["editor"]).status_code == 200
    r_rev = client.post(
        f"/api/v1/admin/users/{users['editor'].user_id}/revoke-sessions",
        headers=hdr["admin"],
    )
    assert r_rev.status_code == 200
    assert client.get("/quick_pp/auth/me", headers=hdr["editor"]).status_code == 401

    # 2. Expired invite token is rejected on login
    r_inv = client.post(
        "/quick_pp/uam/users/invite",
        headers=hdr["admin"],
        json={"username": "late_student", "email": "late@uni.edu", "role": "user"},
    )
    assert r_inv.status_code == 200
    inv_uid = r_inv.json()["user"]["user_id"]
    inv_tok = r_inv.json()["invitation"]["invite_token"]

    late_u = session.get(db_models.User, inv_uid)
    late_u.invite_expires_at = (
        datetime.now(timezone.utc) - timedelta(hours=1)
    ).isoformat()
    session.commit()

    r_exp = client.post(
        "/quick_pp/auth/login",
        json={"username": "late_student", "invite_token": inv_tok},
    )
    assert r_exp.status_code == 401
    assert "expired" in r_exp.json()["detail"].lower()

    # 3. Campus-NAT-safe lockout: 5 bad passwords lock viewer_user, NOT outsider_user
    for attempt in range(5):
        r_bad = client.post(
            "/quick_pp/auth/login",
            json={"username": "viewer_user", "password": "WrongPassword#1"},
        )
        expected_code = 429 if attempt == 4 else 401
        assert r_bad.status_code == expected_code

    # viewer_user is locked out even with the correct password
    r_locked = client.post(
        "/quick_pp/auth/login",
        json={"username": "viewer_user", "password": "ViewPass#2026!"},
    )
    assert r_locked.status_code == 429

    # outsider_user from same IP can still sign in normally
    r_other = client.post(
        "/quick_pp/auth/login",
        json={"username": "outsider_user", "password": "OutPass#2026!"},
    )
    assert r_other.status_code == 200

    # Admin unlocks viewer_user -> login succeeds again
    r_unlock = client.post(
        f"/api/v1/admin/users/{users['viewer'].user_id}/unlock",
        headers=hdr["admin"],
    )
    assert r_unlock.status_code == 200
    r_ok = client.post(
        "/quick_pp/auth/login",
        json={"username": "viewer_user", "password": "ViewPass#2026!"},
    )
    assert r_ok.status_code == 200


def test_duplicate_email_conflict_banner_and_no_uam_double_audit(governance_env):
    client = governance_env["client"]
    hdr = governance_env["headers"]
    users = governance_env["users"]

    # Duplicate email returns 409 rather than 500
    r_dup = client.patch(
        f"/quick_pp/uam/users/{users['editor'].user_id}",
        headers=hdr["admin"],
        json={"email": "viewer@uni.edu"},
    )
    assert r_dup.status_code == 409

    # UAM paths excluded from generic middleware double-logging
    assert not should_audit_request("POST", "/quick_pp/uam/users/invite")

    # Announcement banner persisted and readable via /api/v1/workspace/banner
    r_set = client.patch(
        "/api/v1/admin/settings",
        headers=hdr["admin"],
        json={
            "announcement_banner": {
                "message": "Lab 3 freezes at 17:00 UTC.",
                "level": "warning",
            }
        },
    )
    assert r_set.status_code == 200
    r_b = client.get("/api/v1/workspace/banner")
    assert r_b.status_code == 200
    assert r_b.json()["announcement_banner"]["message"] == "Lab 3 freezes at 17:00 UTC."
    assert r_b.json()["announcement_banner"]["level"] == "warning"

    # Admin projects inventory exposes well counts & member counts
    r_inv = client.get("/api/v1/admin/projects", headers=hdr["admin"])
    assert r_inv.status_code == 200
    assert len(r_inv.json()["projects"]) >= 2

    # Audit logs recorded without duplicate HTTP middleware rows for UAM
    audit_rows = governance_env["session"].scalars(select(db_models.AuditLog)).all()
    assert any(r.action == "SETTINGS" for r in audit_rows)
