"""Domain tests for Redis heavy-job worker queue, report dispatch, and production storage hygiene."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp.app.backend.services.job_manager import (
    AsyncJobManager,
    reset_job_manager,
)
from quick_pp.app.backend.services.storage_hygiene import run_storage_cleanup
from quick_pp.app.backend.worker import run_worker_once
from quick_pp.database.parquet_store import ParquetCurveStore


class _FakeRedis:
    """Minimal in-memory Redis list implementation for deterministic worker tests."""

    def __init__(self) -> None:
        self._lists: Dict[str, List[str]] = {}

    def ping(self) -> bool:
        return True

    def rpush(self, key: str, value: str) -> int:
        lst = self._lists.setdefault(key, [])
        lst.append(str(value))
        return len(lst)

    def blpop(self, key: str, timeout: int = 1) -> Optional[Tuple[str, str]]:
        lst = self._lists.get(key)
        if not lst:
            return None
        return key, lst.pop(0)

    def lrange(self, key: str, start: int, end: int) -> List[str]:
        lst = self._lists.get(key, [])
        if end < 0:
            return list(lst[start:])
        return list(lst[start : end + 1])

    def llen(self, key: str) -> int:
        return len(self._lists.get(key, []))


def test_redis_queue_dispatch_position_worker_execution_and_heartbeat_timeout(
    tmp_path, monkeypatch
):
    """Verify Redis enqueue/BLPOP execution, queue_position reporting, and dead-worker recovery."""
    fake_redis = _FakeRedis()
    mgr = AsyncJobManager(
        root_dir=tmp_path / "redis_jobs",
        redis_client=fake_redis,
        heartbeat_timeout_seconds=10.0,
    )
    assert mgr.uses_redis is True

    # Register a lightweight deterministic task handler for the worker test
    from quick_pp.app.backend.services import job_tasks

    def _echo_task(ctx, payload):
        ctx.update_progress(50, "Echoing payload...", force=True)
        return {"echo": payload.get("msg"), "project_id": ctx.project_id}

    monkeypatch.setitem(job_tasks.TASK_REGISTRY, "test_echo", _echo_task)

    s1 = mgr.submit_task(
        project_id=7,
        job_type="test_echo",
        task_name="test_echo",
        task_payload={"msg": "first"},
    )
    s2 = mgr.submit_task(
        project_id=7,
        job_type="test_echo",
        task_name="test_echo",
        task_payload={"msg": "second"},
    )
    assert s1["status"] == "queued"
    assert s1["queue_position"] == 1
    assert s2["queue_position"] == 2
    assert "position 2" in s2["stage"]

    # Worker executes job 1, then job 2
    assert run_worker_once(mgr, timeout_seconds=1) is True
    m1 = mgr.read_manifest(7, s1["job_id"])
    assert m1 is not None and m1["status"] == "completed"
    assert m1["result"] == {"echo": "first", "project_id": 7}

    # Now job 2 is at queue position 1 and no longer shows a stale "position 2" stage
    m2_queued = mgr.read_manifest(7, s2["job_id"])
    assert m2_queued is not None
    s2_pos1 = mgr.serialize_status(m2_queued)
    assert s2_pos1["queue_position"] == 1
    assert "position 2" not in s2_pos1["stage"]

    assert run_worker_once(mgr, timeout_seconds=1) is True
    assert run_worker_once(mgr, timeout_seconds=1) is False
    m2_done = mgr.read_manifest(7, s2["job_id"])
    assert m2_done is not None and m2_done["status"] == "completed"
    assert m2_done["result"] == {"echo": "second", "project_id": 7}

    # Simulate an OOM-killed worker via stale heartbeat on a running manifest
    s3 = mgr.submit_task(
        project_id=7,
        job_type="test_echo",
        task_name="test_echo",
        task_payload={"msg": "oom"},
    )
    mgr.update_manifest(
        7,
        s3["job_id"],
        status="running",
        heartbeat_at=time.time() - 60.0,
    )
    recovered = mgr.read_manifest(7, s3["job_id"])
    assert recovered is not None
    assert recovered["status"] == "failed"
    assert recovered["error_code"] == "WORKER_HEARTBEAT_TIMEOUT"


def test_report_async_job_routes_through_shared_job_manager_and_preserves_prereq_errors(
    tmp_path, monkeypatch
):
    """Verify report generation async_job=True dispatches via AsyncJobManager and preserves prerequisite errors."""
    monkeypatch.setenv("QPP_ASYNC_JOBS_DIR", str(tmp_path / "report_jobs"))
    reset_job_manager()

    from quick_pp.app.backend.schemas.report import ReportGenerationRequest
    from quick_pp.app.backend.services import report as report_svc

    def _fake_report_blocked(_req):
        raise report_svc.ReportPrerequisiteError(
            sat_basis="TOTAL",
            missing=[{"well": "W1", "missing": ["SWT"]}],
        )

    monkeypatch.setattr(
        report_svc, "generate_petrophysical_report_service", _fake_report_blocked
    )

    try:
        req = ReportGenerationRequest(project_id=42, report_type="SINGLE_WELL_CPI")
        start = report_svc.api_generate_project_report(42, req, async_job=True)
        assert start["status"] == "running"
        job_id = start["job_id"]

        deadline = time.time() + 5.0
        polled = None
        while time.time() < deadline:
            polled = report_svc.api_get_report_job_status(42, job_id)
            if polled["status"] in ("completed", "failed"):
                break
            time.sleep(0.03)

        assert polled is not None
        assert polled["status"] == "failed"
        assert polled["error_code"] == "REPORT_PREREQUISITES_MISSING"
        assert polled["sat_basis"] == "TOTAL"
        assert polled["missing"] == [{"well": "W1", "missing": ["SWT"]}]
    finally:
        reset_job_manager()


def test_storage_hygiene_sweeper_prunes_stale_files_and_keeps_fresh_and_saved_reports(
    tmp_path, monkeypatch
):
    """Verify production storage hygiene removes expired temp files while preserving fresh & saved reports."""
    monkeypatch.setenv("QPP_ASYNC_JOBS_DIR", str(tmp_path / "async_jobs"))
    monkeypatch.setenv("QPP_REPORT_TTL_DAYS", "0")
    reset_job_manager()

    now = time.time()
    old_ts = now - 100_000  # > 24h old

    cache_dir = tmp_path / "well_cache"
    cache_dir.mkdir()
    old_pkl = cache_dir / "mem_1_W1.pkl"
    fresh_pkl = cache_dir / "mem_1_W2.pkl"
    old_pkl.write_bytes(b"old")
    fresh_pkl.write_bytes(b"fresh")
    os.utime(old_pkl, (old_ts, old_ts))

    upload_dir = tmp_path / "uploads_staging"
    upload_dir.mkdir()
    old_up = upload_dir / "stale.las"
    fresh_up = upload_dir / "active.las"
    old_up.write_text("old las", encoding="utf-8")
    fresh_up.write_text("new las", encoding="utf-8")
    os.utime(old_up, (old_ts, old_ts))

    rjobs_dir = tmp_path / "reports" / "_jobs"
    rjobs_dir.mkdir(parents=True)
    old_rj = rjobs_dir / "job_old.json"
    old_rj.write_text("{}", encoding="utf-8")
    os.utime(old_rj, (old_ts, old_ts))

    saved_report_dir = tmp_path / "reports" / "rep_keep_me"
    saved_report_dir.mkdir(parents=True)
    (saved_report_dir / "report.html").write_text("<h1>Saved</h1>", encoding="utf-8")
    os.utime(saved_report_dir, (old_ts, old_ts))

    summary = run_storage_cleanup(
        now=now,
        upload_dirs=[upload_dir],
        shared_cache_dir=cache_dir,
        report_jobs_dir=rjobs_dir,
        reports_root_dir=tmp_path / "reports",
    )

    assert summary["well_cache_files_removed"] == 1
    assert summary["upload_files_removed"] == 1
    assert summary["report_job_files_removed"] == 1
    assert summary["expired_reports_removed"] == 0
    assert not old_pkl.exists()
    assert fresh_pkl.exists()
    assert not old_up.exists()
    assert fresh_up.exists()
    assert not old_rj.exists()
    assert saved_report_dir.is_dir()

    # Verify ParquetCurveStore.delete_project_snapshots removes entire project directory
    pstore = ParquetCurveStore(root_dir=tmp_path / "pstore")
    df = pd.DataFrame(
        {"DEPTH": np.array([1000.0, 1001.0]), "GR": np.array([40.0, 50.0])}
    )
    pstore.write_read_cache(55, 10, df, fingerprint="fp1")
    pstore.write_read_cache(55, 11, df, fingerprint="fp2")
    assert pstore.delete_project_snapshots(55) == 2
    assert not (Path(tmp_path / "pstore") / "project_55").exists()
    reset_job_manager()


def test_job_manager_admin_listing_and_system_overview(tmp_path, monkeypatch):
    """Verify admin job listing sorts active tasks first, strips bulky results, and reports Redis overview."""
    fake_redis = _FakeRedis()
    mgr = AsyncJobManager(
        root_dir=tmp_path / "admin_jobs",
        redis_client=fake_redis,
    )

    from quick_pp.app.backend.services import job_tasks

    monkeypatch.setitem(
        job_tasks.TASK_REGISTRY,
        "test_bulky",
        lambda ctx, payload: {"big_blob": "x" * 1024},
    )

    j_done = mgr.submit_task(
        project_id=10,
        job_type="export_preflight",
        task_name="test_bulky",
        task_payload={},
    )
    assert run_worker_once(mgr, timeout_seconds=1) is True

    j_run = mgr.submit_task(
        project_id=11,
        job_type="export_deliverables",
        task_name="test_bulky",
        task_payload={},
    )
    # Pop from Redis and simulate running worker state
    popped = mgr.pop_next_job(timeout_seconds=1)
    assert popped == (11, j_run["job_id"])
    mgr.update_manifest(
        11,
        j_run["job_id"],
        status="running",
        progress=45,
        stage="Streaming well 2/4...",
        worker_id="qpp-worker-1:42",
        heartbeat_at=time.time(),
    )

    j_q1 = mgr.submit_task(
        project_id=12,
        job_type="multi_well_ml_train",
        task_name="test_bulky",
        task_payload={},
    )

    listed = mgr.list_all_jobs(limit=50)
    assert [row["job_id"] for row in listed] == [
        j_run["job_id"],
        j_q1["job_id"],
        j_done["job_id"],
    ]
    assert "result" not in listed[2]
    assert listed[0]["worker_id"] == "qpp-worker-1:42"
    assert listed[1]["queue_position"] == 1
    assert listed[0]["elapsed_seconds"] is not None

    active_only = mgr.list_all_jobs(status_filter="active")
    assert len(active_only) == 2

    overview = mgr.get_system_overview(jobs=listed)
    assert overview["backend_mode"] == "redis"
    assert overview["redis_connected"] is True
    assert overview["queue_depth"] == 1
    assert overview["active_workers"] == ["qpp-worker-1:42"]
    assert overview["counts"] == {
        "queued": 1,
        "running": 1,
        "completed": 1,
        "failed": 0,
        "cancelled": 0,
        "total": 3,
    }
    assert overview["jobs_dir_bytes"] > 0


def test_admin_jobs_monitor_endpoints_enforce_global_admin_rbac(tmp_path, monkeypatch):
    """Verify /api/v1/admin/jobs endpoints reject non-admins (403) and serve live queue telemetry to global admins."""
    from fastapi.testclient import TestClient

    from quick_pp.app.backend.main import app
    from quick_pp.app.backend.utils.auth import (
        get_current_user,
        get_current_user_optional,
    )

    monkeypatch.setenv("QPP_ASYNC_JOBS_DIR", str(tmp_path / "api_admin_jobs"))
    monkeypatch.delenv("QPP_REDIS_URL", raising=False)
    reset_job_manager()

    fake_redis = _FakeRedis()
    from quick_pp.app.backend.services import job_manager as jm_mod

    isolated_mgr = AsyncJobManager(
        root_dir=tmp_path / "api_admin_jobs",
        redis_client=fake_redis,
    )
    monkeypatch.setattr(jm_mod, "_DEFAULT_JOB_MANAGER", isolated_mgr)

    queued = isolated_mgr.submit_task(
        project_id=99,
        job_type="export_deliverables",
        task_name="export_deliverables",
        task_payload={"body": {}},
    )

    viewer_user = {
        "user_id": 2,
        "username": "student1",
        "role": "user",
        "is_active": True,
        "status": "CONFIRMED",
    }
    admin_user = {
        "user_id": 1,
        "username": "lab_admin",
        "role": "admin",
        "is_active": True,
        "status": "CONFIRMED",
    }

    try:
        with TestClient(app) as client:
            # 1. Non-admin user must be blocked with 403 on all admin queue endpoints
            app.dependency_overrides[get_current_user] = lambda: viewer_user
            app.dependency_overrides[get_current_user_optional] = lambda: viewer_user
            assert client.get("/api/v1/admin/jobs").status_code == 403
            assert client.post("/api/v1/admin/jobs/cleanup").status_code == 403
            assert (
                client.post(
                    f"/api/v1/admin/jobs/99/{queued['job_id']}/cancel"
                ).status_code
                == 403
            )

            # 2. Global admin receives full overview, live jobs, cancel, and cleanup
            app.dependency_overrides[get_current_user] = lambda: admin_user
            app.dependency_overrides[get_current_user_optional] = lambda: admin_user

            res_list = client.get("/api/v1/admin/jobs")
            assert res_list.status_code == 200
            body = res_list.json()
            assert body["overview"]["backend_mode"] == "redis"
            assert body["overview"]["redis_connected"] is True
            assert body["overview"]["queue_depth"] == 1
            assert len(body["jobs"]) == 1
            assert body["jobs"][0]["job_id"] == queued["job_id"]
            assert body["jobs"][0]["status"] == "queued"

            res_cancel = client.post(f"/api/v1/admin/jobs/99/{queued['job_id']}/cancel")
            assert res_cancel.status_code == 200
            assert res_cancel.json()["status"] == "cancelled"

            res_cleanup = client.post("/api/v1/admin/jobs/cleanup")
            assert res_cleanup.status_code == 200
            c_body = res_cleanup.json()
            assert "summary" in c_body
            assert isinstance(c_body["total_removed"], int)
            assert c_body["overview"]["counts"]["cancelled"] == 1
    finally:
        app.dependency_overrides.clear()
        reset_job_manager()
