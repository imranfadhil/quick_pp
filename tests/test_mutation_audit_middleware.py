"""Tests for HTTP mutation audit-trail and request-correlation middleware."""

from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.api.v1.audit import (
    extract_resource_scope,
    should_audit_request,
)
from quick_pp.app.backend.main import app
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password
from quick_pp.database.models import AuditLog, Base, User


def _make_in_memory_db(monkeypatch):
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

    monkeypatch.setattr(db_utils, "get_db", _get_db)
    monkeypatch.setenv("QPP_DEMO_MODE", "false")
    return session


def test_audit_scope_and_filter_rules():
    assert should_audit_request("POST", "/api/v1/scal/validate-deck-ascii")
    assert should_audit_request("DELETE", "/quick_pp/database/projects/1")
    assert not should_audit_request("GET", "/api/v1/meta/constants")
    assert not should_audit_request("POST", "/quick_pp/auth/login")
    assert not should_audit_request("POST", "/quick_pp/demo/heartbeat")

    table, pid, well, rec = extract_resource_scope(
        "/api/v1/wells/projects/42/wells/WELL%20A-1/parquet/snapshot"
    )
    assert table == "api_v1"
    assert pid == 42
    assert well == "WELL A-1"
    assert rec == "project:42/well:WELL A-1"


def test_v1_mutation_records_audit_log_with_request_id_and_actor(monkeypatch):
    session = _make_in_memory_db(monkeypatch)
    user = User(
        username="auditor_petro",
        email="auditor@example.com",
        hashed_password=hash_password("StrongPass!123"),
        role="editor",
        status="CONFIRMED",
        is_active=1,
    )
    session.add(user)
    session.commit()
    token = create_jwt_token(user.user_id, token_type="access")

    client = TestClient(app)
    resp = client.post(
        "/api/v1/scal/validate-deck-ascii",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Request-Id": "req-audit-check-001",
        },
        json={
            "deck_text": "SWOF\n0.20 0.00 1.00 5.0\n0.50 0.20 0.40 1.0\n0.80 0.80 0.00 0.0\n/\n",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-Id") == "req-audit-check-001"

    rows = list(session.scalars(select(AuditLog)))
    assert len(rows) == 1
    entry = rows[0]
    assert entry.user_id == user.user_id
    assert entry.action == "POST"
    assert entry.table_name == "api_v1"
    assert entry.changes["request_id"] == "req-audit-check-001"
    assert entry.changes["path"] == "/api/v1/scal/validate-deck-ascii"
    assert entry.changes["status_code"] == 200
    assert entry.changes["outcome"] == "success"


def test_get_requests_set_request_id_without_writing_audit_log(monkeypatch):
    session = _make_in_memory_db(monkeypatch)
    client = TestClient(app)

    resp = client.get("/api/v1/meta/constants")
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-Id")
    assert list(session.scalars(select(AuditLog))) == []


def test_failed_mutation_is_audited_as_client_error(monkeypatch):
    session = _make_in_memory_db(monkeypatch)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/scal/validate-deck-ascii",
        json={"deck_text": ""},
    )
    assert resp.status_code >= 400
    req_id = resp.headers.get("X-Request-Id")
    assert req_id

    rows = list(session.scalars(select(AuditLog)))
    assert len(rows) == 1
    assert rows[0].changes["request_id"] == req_id
    assert rows[0].changes["status_code"] == resp.status_code
    assert rows[0].changes["outcome"] == "client_error"
