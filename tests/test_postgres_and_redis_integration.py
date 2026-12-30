"""Schema completeness guardrails and PostgreSQL / Redis integration tests.

- ``test_sqlite_setup_db_creates_all_orm_tables`` runs on every test run so any ORM
  table missing from ``setup_sqlite_db.sql`` is caught immediately.
- ``@pytest.mark.integration`` tests exercise live PostgreSQL DDL/JSONB/locking and
  live Redis ``AsyncJobManager`` queueing in CI (``integration-pg-redis`` job) and
  skip cleanly locally unless ``QPP_TEST_POSTGRES_URL`` / ``QPP_TEST_REDIS_URL`` are set.
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager

import pytest
from sqlalchemy import inspect as sa_inspect


@contextmanager
def _isolated_db_connector(db_url: str):
    """Run a temporary DBConnector without disposing or clobbering the active singleton engine."""
    from quick_pp.database.db_connector import DBConnector

    prev_engine = DBConnector._engine
    prev_session = DBConnector._Session
    prev_pid = DBConnector._engine_pid
    prev_url = DBConnector._engine_url
    prev_setup_key = DBConnector._setup_completed_key
    try:
        DBConnector._engine = None
        DBConnector._Session = None
        DBConnector._engine_pid = None
        DBConnector._engine_url = None
        DBConnector._setup_completed_key = None
        yield DBConnector(db_url)
    finally:
        if DBConnector._engine is not None and DBConnector._engine is not prev_engine:
            DBConnector._engine.dispose()
        DBConnector._engine = prev_engine
        DBConnector._Session = prev_session
        DBConnector._engine_pid = prev_pid
        DBConnector._engine_url = prev_url
        DBConnector._setup_completed_key = prev_setup_key


def test_sqlite_setup_db_creates_all_orm_tables(tmp_path):
    """Every ORM model in Base.metadata must be created by DBConnector.setup_db() on SQLite."""
    from quick_pp.database.db_connector import DBConnector
    from quick_pp.database.models import Base

    db_url = f"sqlite:///{(tmp_path / 'schema_check.db').as_posix()}"
    with _isolated_db_connector(db_url) as conn:
        conn.setup_db(force=True)
        existing = set(sa_inspect(DBConnector._engine).get_table_names())
        expected = set(Base.metadata.tables.keys())
        missing = sorted(expected - existing)
        assert not missing, (
            f"ORM tables missing after SQLite setup_db(): {missing}. "
            "Add CREATE TABLE IF NOT EXISTS statements to setup_sqlite_db.sql / setup_postgresql_db.sql."
        )


@pytest.mark.integration
def test_postgres_setup_db_creates_all_orm_tables_and_roundtrips():
    """Verify full schema setup, JSONB config, and ORM persistence on live PostgreSQL."""
    pg_url = os.environ.get("QPP_TEST_POSTGRES_URL", "").strip()
    if not pg_url:
        pytest.skip("QPP_TEST_POSTGRES_URL not set; skipping live PostgreSQL test")

    from quick_pp.database import models as db_models
    from quick_pp.database.db_connector import DBConnector
    from quick_pp.database.models import Base

    with _isolated_db_connector(pg_url) as conn:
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


@pytest.mark.integration
def test_redis_async_job_manager_enqueue_and_poll(tmp_path, monkeypatch):
    """Verify AsyncJobManager enqueues, inspects, pops, and updates manifests against live Redis."""
    redis_url = os.environ.get("QPP_TEST_REDIS_URL", "").strip()
    if not redis_url:
        pytest.skip("QPP_TEST_REDIS_URL not set; skipping live Redis test")

    from quick_pp.app.backend.services.job_manager import AsyncJobManager

    jobs_dir = tmp_path / "redis_jobs"
    queue_key = f"quick_pp:test_integration:queue:{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("QPP_REDIS_URL", redis_url)
    monkeypatch.setenv("QPP_ASYNC_JOBS_DIR", str(jobs_dir))

    jm = AsyncJobManager(
        root_dir=jobs_dir,
        redis_url=redis_url,
        queue_key=queue_key,
    )
    rcli = None
    try:
        assert jm.uses_redis is True
        rcli = jm.get_redis_client()
        assert rcli is not None
        assert rcli.ping() is True

        submitted = jm.submit_task(
            project_id=1,
            job_type="export_preflight",
            task_name="export_preflight",
            task_payload={"source": "redis_integration_test"},
        )
        job_id = submitted["job_id"]
        assert submitted["status"] == "queued"
        assert submitted["project_id"] == 1
        assert submitted["queue_position"] == 1
        assert jm.get_queue_position(job_id) == 1

        overview = jm.get_system_overview()
        assert overview["backend_mode"] == "redis"
        assert overview["redis_connected"] is True
        assert overview["queue_depth"] == 1

        loaded = jm.read_manifest(1, job_id)
        assert loaded is not None
        assert loaded["status"] == "queued"
        assert loaded["task_payload"] == {"source": "redis_integration_test"}
        assert jm.read_manifest(999, job_id) is None

        popped = jm.pop_next_job(timeout_seconds=2)
        assert popped == (1, job_id)
        assert jm.get_queue_position(job_id) is None

        updated = jm.update_manifest(
            1, job_id, status="running", progress=10, stage="Processing"
        )
        assert updated is not None
        reloaded = jm.read_manifest(1, job_id)
        assert reloaded is not None
        assert reloaded["status"] == "running"
        assert reloaded["progress"] == 10
    finally:
        if rcli is not None:
            rcli.delete(queue_key)
        jm.shutdown(wait=False)
