"""Tests for university lab cohorts, bulk CSV onboarding, template cloning, AI exam mode, and job caps."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import auth as auth_service
from quick_pp.app.backend.services import chat as chat_service
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services.job_manager import AsyncJobManager
from quick_pp.app.backend.utils import auth as auth_utils
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password
from quick_pp.database import models as db_models
from quick_pp.database.models import Base
from quick_pp.database.objects import Project


@pytest.fixture
def lab_env(monkeypatch, tmp_path):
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
    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "parquet"))

    # Use isolated disk-backed job manager for job cap tests
    jm = AsyncJobManager(root_dir=tmp_path / "jobs", redis_url="")
    monkeypatch.setattr(
        "quick_pp.app.backend.api.v1.routers.jobs.get_job_manager", lambda: jm
    )
    monkeypatch.setattr(
        "quick_pp.app.backend.api.v1.routers.admin_cohorts.get_job_manager", lambda: jm
    )
    chat_service._LLM_LOCAL_DAILY_COUNTS.clear()

    now = datetime.now(timezone.utc).isoformat()
    admin = db_models.User(
        username="prof_admin",
        email="prof@uni.edu",
        full_name="Prof. Petrophysics",
        hashed_password=hash_password("ProfPass#2026!"),
        role="admin",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    ta_user = db_models.User(
        username="lab_ta",
        email="ta@uni.edu",
        full_name="Teaching Assistant",
        hashed_password=hash_password("TaPass#2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    other_student = db_models.User(
        username="other_course_stu",
        email="other@uni.edu",
        full_name="Other Course Student",
        hashed_password=hash_password("OtherPass#2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        mfa_enabled=1,
        mfa_secret="JBSWY3DPEHPK3PXP",
        created_at=now,
    )
    session.add_all([admin, ta_user, other_student])
    session.flush()

    # Build a Master Template project with a well, curve, and formation top
    tpl = Project(
        db_session=session,
        name="Volve_Lab01_Master",
        description="Curated master lab dataset",
        created_by_user_id=admin.user_id,
    )
    tpl.save()
    orm_tpl = session.get(db_models.Project, tpl.project_id)
    orm_tpl.is_template = 1
    orm_tpl.config_data = {"poro_sat_basis": "effective"}
    session.add(
        db_models.ProjectMember(
            project_id=tpl.project_id, user_id=admin.user_id, role="admin"
        )
    )
    well = db_models.Well(
        project_id=tpl.project_id,
        name="15_9-F-11",
        uwi="15_9-F-11",
        depth_uom="m",
        created_at=now,
        updated_at=now,
    )
    session.add(well)
    session.flush()
    curve = db_models.Curve(well_id=well.well_id, mnemonic="GR", unit="API")
    session.add(curve)
    session.flush()
    session.add_all(
        [
            db_models.CurveData(
                curve_id=curve.curve_id, depth=3000.0, value_numeric=45.0
            ),
            db_models.CurveData(
                curve_id=curve.curve_id, depth=3000.5, value_numeric=50.0
            ),
            db_models.FormationTop(well_id=well.well_id, name="Hugin", depth=3000.0),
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
        "jm": jm,
        "admin": admin,
        "ta": ta_user,
        "other_student": other_student,
        "template_id": tpl.project_id,
        "hdr": _hdr,
    }
    jm.shutdown(wait=False)
    session.close()


def test_cohort_bulk_csv_mfa_optional_template_clone_and_ta_triage(lab_env):
    client = lab_env["client"]
    session = lab_env["session"]
    hdr = lab_env["hdr"]
    admin_hdr = hdr(lab_env["admin"])
    ta_hdr = hdr(lab_env["ta"])
    tpl_id = lab_env["template_id"]

    # 1. Create a cohort with optional student MFA & Exam Mode AI disabled
    r_c = client.post(
        "/api/v1/admin/cohorts",
        headers=admin_hdr,
        json={
            "code": "PETR401-2026S1",
            "name": "Petrophysics Lab Section A",
            "mfa_policy": "optional",
            "ai_policy": "disabled",
        },
    )
    assert r_c.status_code == 200
    cid = r_c.json()["cohort_id"]

    # Enroll TA as cohort staff
    r_ta = client.post(
        f"/api/v1/admin/cohorts/{cid}/members",
        headers=admin_hdr,
        json={"members": [{"user_id": lab_env["ta"].user_id, "role": "ta"}]},
    )
    assert r_ta.status_code == 200

    # 2. Bulk CSV dry-run & execution
    csv_roster = (
        "username,email,full_name,role,group_label\n"
        "stu01,stu01@uni.edu,Student One,student,Group-A\n"
        "stu02,stu02@uni.edu,Student Two,student,Group-A\n"
        "stu01,stu01@uni.edu,Dup Row,student,Group-A\n"
    )
    r_dry = client.post(
        f"/api/v1/admin/cohorts/{cid}/bulk-invite",
        headers=ta_hdr,
        json={"csv_text": csv_roster, "dry_run": True},
    )
    assert r_dry.status_code == 200
    assert r_dry.json()["created_count"] == 2
    assert r_dry.json()["error_count"] == 1
    assert r_dry.json()["credentials_csv"] == ""

    r_bulk = client.post(
        f"/api/v1/admin/cohorts/{cid}/bulk-invite",
        headers=ta_hdr,
        json={"csv_text": csv_roster, "dry_run": False},
    )
    assert r_bulk.status_code == 200
    assert r_bulk.json()["created_count"] == 2
    assert "stu01" in r_bulk.json()["credentials_csv"]
    stu01_row = next(r for r in r_bulk.json()["results"] if r["username"] == "stu01")

    # 3. Student in MFA-optional cohort can sign in & set permanent password without mandatory TOTP setup
    r_s1_login = client.post(
        "/quick_pp/auth/login",
        json={"username": "stu01", "password": stu01_row["temp_password"]},
    )
    assert r_s1_login.status_code == 200
    assert r_s1_login.json()["challenge_name"] == "NEW_PASSWORD_REQUIRED"

    r_s1_pwd = client.post(
        "/quick_pp/auth/challenge/new-password",
        json={
            "challenge_token": r_s1_login.json()["challenge_token"],
            "new_password": "StudentOne#2026!",
        },
    )
    assert r_s1_pwd.status_code == 200
    assert r_s1_pwd.json()["status"] == "AUTHENTICATED"
    stu01_hdr = {"Authorization": f"Bearer {r_s1_pwd.json()['access_token']}"}

    # 4. Clone Master Template -> 1 workspace per student (synchronous mode)
    r_prov = client.post(
        f"/api/v1/admin/cohorts/{cid}/provision-projects",
        headers=ta_hdr,
        json={
            "template_project_id": tpl_id,
            "mode": "per_student",
            "name_prefix": "Lab01",
            "async_mode": False,
        },
    )
    assert r_prov.status_code == 200
    assert r_prov.json()["created_count"] == 2
    stu01_proj = next(
        p for p in r_prov.json()["created_projects"] if "stu01" in p["name"]
    )
    stu01_pid = stu01_proj["project_id"]
    assert stu01_proj["well_count"] == 1

    # Verify isolation: mutating cloned well name does not mutate Master Template
    r_ren_well = client.patch(
        f"/quick_pp/database/projects/{stu01_pid}/wells/15_9-F-11",
        headers=stu01_hdr,
        json={"name": "STU01_RENAMED"},
    )
    assert r_ren_well.status_code == 200
    tpl_wells = session.scalars(
        select(db_models.Well).where(db_models.Well.project_id == tpl_id)
    ).all()
    assert [w.name for w in tpl_wells] == ["15_9-F-11"]

    # 5. TA resets student project back to Master Template -> restores original well name
    r_reset = client.post(
        f"/api/v1/admin/projects/{stu01_pid}/reset-from-template",
        headers=ta_hdr,
        json={},
    )
    assert r_reset.status_code == 200
    assert r_reset.json()["well_count"] == 1
    restored_wells = session.scalars(
        select(db_models.Well).where(db_models.Well.project_id == stu01_pid)
    ).all()
    assert [w.name for w in restored_wells] == ["15_9-F-11"]

    # 6. Cohort Exam Mode AI Policy blocks student chat (403) while Global Admin retains access
    r_ai_blocked = client.post(
        "/quick_pp/assistant/chat",
        headers=stu01_hdr,
        json={
            "message": "Inspect well",
            "project_id": stu01_pid,
            "provider": "native_mcp",
        },
    )
    assert r_ai_blocked.status_code == 403
    assert "exam/lab policy" in r_ai_blocked.json()["detail"].lower()

    # 7. Cohort Freeze locks all student projects simultaneously
    r_frz = client.post(f"/api/v1/admin/cohorts/{cid}/freeze", headers=ta_hdr)
    assert r_frz.status_code == 200
    assert r_frz.json()["affected_projects"] == 2
    assert (
        client.patch(
            f"/quick_pp/database/projects/{stu01_pid}/wells/15_9-F-11",
            headers=stu01_hdr,
            json={"name": "AFTER_DEADLINE"},
        ).status_code
        == 403
    )

    # 8. TA can triage student in own cohort, but gets 404/403 for student outside cohort
    stu01_orm = session.scalar(
        select(db_models.User).where(db_models.User.username == "stu01")
    )
    assert (
        client.post(
            f"/api/v1/admin/cohorts/{cid}/students/{stu01_orm.user_id}/triage",
            headers=ta_hdr,
            json={"action": "unlock"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v1/admin/cohorts/{cid}/students/{lab_env['other_student'].user_id}/triage",
            headers=ta_hdr,
            json={"action": "unlock"},
        ).status_code
        == 404
    )

    # 9. Cohort progress & semester archival
    r_prog = client.get(f"/api/v1/admin/cohorts/{cid}/progress", headers=ta_hdr)
    assert r_prog.status_code == 200
    assert len(r_prog.json()["items"]) == 2

    r_arc = client.post(
        f"/api/v1/admin/cohorts/{cid}/archive",
        headers=admin_hdr,
        json={"freeze_projects": True, "disable_students": True},
    )
    assert r_arc.status_code == 200
    assert r_arc.json()["disabled_students"] == 2


def test_job_cap_per_user_audit_filter_and_lab_health(lab_env):
    client = lab_env["client"]
    session = lab_env["session"]
    jm = lab_env["jm"]
    hdr = lab_env["hdr"]
    admin_hdr = hdr(lab_env["admin"])
    stu = lab_env["other_student"]
    stu_hdr = hdr(stu)
    tpl_id = lab_env["template_id"]

    # Give other_student viewer access on tpl_id and cap active jobs to 1
    session.add(
        db_models.ProjectMember(project_id=tpl_id, user_id=stu.user_id, role="viewer")
    )
    session.commit()

    client.patch(
        "/api/v1/admin/settings",
        headers=admin_hdr,
        json={"max_active_jobs_per_user": 1, "ai_assistant_policy": "native_only"},
    )

    # Create a live queued manifest attributed to stu
    jm._create_manifest(
        project_id=tpl_id,
        job_type="export_preflight",
        initial_stage="Queued...",
        submitted_by_user_id=stu.user_id,
        submitted_by_username=stu.username,
    )

    # Second concurrent submission by stu hits 429 cap
    r_cap = client.post(
        f"/api/v1/projects/{tpl_id}/jobs/export-preflight",
        headers=stu_hdr,
        json={},
    )
    assert r_cap.status_code == 429

    # Admin cancels all jobs for stu -> cap cleared
    r_cancel = client.post(
        f"/api/v1/admin/jobs/cancel-by-user/{stu.user_id}",
        headers=admin_hdr,
    )
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled_count"] == 1

    # Native-only AI policy blocks openrouter external LLM calls
    r_ext_ai = client.post(
        "/quick_pp/assistant/chat",
        headers=stu_hdr,
        json={"message": "Hello", "project_id": tpl_id, "provider": "openrouter"},
    )
    assert r_ext_ai.status_code == 403

    # Filtered audit log & CSV export + Lab Health summary
    r_aud = client.get(
        "/api/v1/admin/audit-logs?action=JOB_CANCEL&limit=20", headers=admin_hdr
    )
    assert r_aud.status_code == 200
    assert r_aud.json()["total"] >= 1

    r_exp = client.get("/api/v1/admin/audit-logs/export?fmt=csv", headers=admin_hdr)
    assert r_exp.status_code == 200
    assert "log_id,timestamp,username" in r_exp.text

    r_health = client.get("/api/v1/admin/health-summary", headers=admin_hdr)
    assert r_health.status_code == 200
    assert r_health.json()["total_users"] >= 3
    assert r_health.json()["template_projects"] >= 1
