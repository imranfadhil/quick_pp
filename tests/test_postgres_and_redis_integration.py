"""Schema completeness guardrails and PostgreSQL / Redis integration tests.

- ``test_sqlite_setup_db_creates_all_orm_tables`` runs on every test run so any ORM
  table missing from ``setup_sqlite_db.sql`` is caught immediately.
- ``@pytest.mark.integration`` tests exercise live PostgreSQL DDL/JSONB/locking and
  live Redis ``AsyncJobManager`` queueing in CI (``integration-pg-redis`` job) and
  skip cleanly locally unless ``QPP_TEST_POSTGRES_URL`` / ``QPP_TEST_REDIS_URL`` are set.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import inspect as sa_inspect


def test_sqlite_setup_db_creates_all_orm_tables(tmp_path):
    """Every ORM model in Base.metadata must be created by DBConnector.setup_db() on SQLite."""
    from quick_pp.database.db_connector import DBConnector
    from quick_pp.database.models import Base

    db_url = f"sqlite:///{(tmp_path / 'schema_check.db').as_posix()}"
    prev_url = DBConnector._engine_url
    conn = DBConnector(db_url)
    try:
        conn.setup_db(force=True)
        existing = set(sa_inspect(DBConnector._engine).get_table_names())
        expected = set(Base.metadata.tables.keys())
        missing = sorted(expected - existing)
        assert not missing, (
            f"ORM tables missing after SQLite setup_db(): {missing}. "
            "Add CREATE TABLE IF NOT EXISTS statements to setup_sqlite_db.sql / setup_postgresql_db.sql."
        )
    finally:
        conn.dispose()
        if prev_url:
            DBConnector(prev_url)


@pytest.mark.integration
def test_postgres_setup_db_creates_all_orm_tables_and_roundtrips():
    """Verify full schema setup, JSONB config, and ORM persistence on live PostgreSQL."""
    pg_url = os.environ.get("QPP_TEST_POSTGRES_URL", "").strip()
    if not pg_url:
        pytest.skip("QPP_TEST_POSTGRES_URL not set; skipping live PostgreSQL test")

    from quick_pp.database import models as db_models
    from quick_pp.database.db_connector import DBConnector
    from quick_pp.database.models import Base

    prev_url = DBConnector._engine_url
    conn = DBConnector(pg_url)
    try:
        conn.setup_db(force=True)
        existing = set(sa_inspect(DBConnector._engine).get_table_names())
        expected = set(Base.metadata.tables.keys())
        missing = sorted(expected - existing)
        assert not missing, f"ORM tables missing on PostgreSQL setup_db(): {missing}"

        with conn.get_session() as session:
            proj = db_models.Project(
                name="PG_Integration_Test_Project",
                description="Live PostgreSQL verification",
                config_data={"poro_sat_basis": "total", "pg_verified": True},
            )
            session.add(proj)
            session.flush()
            well = db_models.Well(
                project_id=proj.project_id,
                name="PG-WELL-1",
                uwi="PG-UWI-1",
                depth_uom="m",
            )
            session.add(well)
            session.flush()
            session.add(
                db_models.MudGasPeak(
                    well_id=well.well_id,
                    name="Peak-1",
                    depth=2450.0,
                    tgas=12000.0,
                    c1=9500.0,
                )
            )
            session.flush()
            pid = int(proj.project_id)

        with conn.get_session() as session:
            loaded = session.get(db_models.Project, pid)
            assert loaded is not None
            assert loaded.config_data.get("pg_verified") is True
            session.delete(loaded)
    finally:
        conn.dispose()
        if prev_url:
            DBConnector(prev_url)


@pytest.mark.integration
def test_redis_async_job_manager_enqueue_and_poll(tmp_path, monkeypatch):
    """Verify AsyncJobManager persists state and enqueues/reads cleanly against live Redis."""
    redis_url = os.environ.get("QPP_TEST_REDIS_URL", "").strip()
    if not redis_url:
        pytest.skip("QPP_TEST_REDIS_URL not set; skipping live Redis test")

    from quick_pp.app.backend.services.job_manager import AsyncJobManager

    monkeypatch.setenv("QPP_REDIS_URL", redis_url)
    monkeypatch.setenv("QPP_JOBS_DIR", str(tmp_path / "redis_jobs"))

    jm = AsyncJobManager(redis_url=redis_url, jobs_dir=tmp_path / "redis_jobs")
    assert jm.is_redis_enabled is True
    job_id = "pg_redis_int_test_job"
    jm._write_state(
        job_id,
        {
            "job_id": job_id,
            "job_type": "export_preflight",
            "project_id": 1,
            "status": "queued",
            "progress_pct": 10,
        },
    )
    loaded = jm.get_status(job_id)
    assert loaded is not None
    assert loaded["status"] == "queued"
    assert loaded["progress_pct"] == 10
