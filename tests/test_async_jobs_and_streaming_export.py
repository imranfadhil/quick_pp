"""Domain tests for AsyncJobManager, streaming disk handover export, and v1 jobs router."""

from __future__ import annotations

import io
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from quick_pp.app.backend.services.job_manager import (
    AsyncJobManager,
    JobContext,
    reset_job_manager,
)
from quick_pp.deliverables import DeliverablesOptions
from quick_pp.handover import (
    build_handover_archive_bytes,
    build_handover_archive_to_path,
)


def test_async_job_manager_bounded_queue_progress_cancel_and_tenant_isolation(tmp_path):
    """Verify bounded concurrency, progress updates, artifact downloads, cancellation, and tenant isolation."""
    mgr = AsyncJobManager(root_dir=tmp_path / "jobs", max_workers=1)
    active = 0
    max_observed_active = 0
    lock = threading.Lock()

    def _work(ctx: JobContext):
        nonlocal active, max_observed_active
        with lock:
            active += 1
            max_observed_active = max(max_observed_active, active)
        try:
            ctx.update_progress(40, "Working...", force=True)
            time.sleep(0.08)
            ctx.check_cancelled()
            out_file = ctx.artifact_path("sample.zip")
            out_file.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            ctx.register_artifact(
                out_file,
                download_filename="Project_Archive.zip",
                media_type="application/zip",
            )
            return {"ok": True}
        finally:
            with lock:
                active -= 1

    try:
        j1 = mgr.submit(project_id=10, job_type="test_export", fn=_work)
        j2 = mgr.submit(project_id=10, job_type="test_export", fn=_work)

        # Wait for both to finish
        deadline = time.time() + 5.0
        while time.time() < deadline:
            m1 = mgr.read_manifest(10, j1["job_id"])
            m2 = mgr.read_manifest(10, j2["job_id"])
            if (
                m1
                and m2
                and m1["status"] == "completed"
                and m2["status"] == "completed"
            ):
                break
            time.sleep(0.02)

        assert max_observed_active == 1
        m1 = mgr.read_manifest(10, j1["job_id"])
        assert m1 is not None and m1["status"] == "completed"
        assert m1["progress"] == 100
        assert m1["result"] == {"ok": True}

        # Tenant isolation: another project cannot read manifest or download artifact
        assert mgr.read_manifest(99, j1["job_id"]) is None
        assert mgr.get_artifact(99, j1["job_id"]) is None
        art = mgr.get_artifact(10, j1["job_id"])
        assert art is not None
        assert art[0].is_file()
        assert art[1] == "Project_Archive.zip"

        # Cooperative cancellation
        gate = threading.Event()

        def _cancellable(ctx: JobContext):
            gate.wait(timeout=2.0)
            ctx.check_cancelled()
            return {"should_not_finish": True}

        jc = mgr.submit(project_id=10, job_type="cancellable", fn=_cancellable)
        cancelled = mgr.request_cancel(10, jc["job_id"])
        gate.set()
        assert cancelled is not None
        assert cancelled["status"] == "cancelled"
    finally:
        mgr.shutdown(wait=True)


def test_streaming_disk_handover_archive_matches_bytes_archive(tmp_path):
    """Streaming disk-backed archive builder must produce the same archive structure as bytes builder."""
    depths = np.linspace(2500.0, 2520.0, 21)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths - 25.0,
            "GR": np.full(21, 55.0),
            "PHIT": np.full(21, 0.21),
            "SWT": np.full(21, 0.30),
            "PERM": np.full(21, 95.0),
            "VSHALE": np.full(21, 0.15),
            "ZONES": ["Zone_A"] * 21,
        }
    )
    bundle = [
        {
            "name": "STREAM-W1",
            "uwi": "STREAM-W1",
            "depth_uom": "m",
            "header": {},
            "config": {},
            "data": df,
            "formation_tops": pd.DataFrame([{"name": "Zone_A", "depth": 2500.0}]),
            "fluid_contacts": pd.DataFrame(columns=["name", "depth"]),
            "perforations": pd.DataFrame(
                columns=["name", "top", "bottom", "description"]
            ),
            "hole_sections": pd.DataFrame(columns=["name", "top", "bottom"]),
            "mud_gas_peaks": pd.DataFrame(columns=["name", "depth"]),
            "well_surveys": pd.DataFrame(columns=["md", "inc", "azim"]),
            "pressure_tests": pd.DataFrame(columns=["depth", "pressure"]),
            "core_data": {},
            "scal_pc": [],
            "relperm_conditions": [],
        }
    ]
    opts = DeliverablesOptions(profile="project_archive", include_excel=False)
    progress_events: list[tuple[int, str]] = []

    disk_path = build_handover_archive_to_path(
        tmp_path / "streamed.zip",
        project_name="StreamProj",
        project_description="stream parity",
        wells_bundle=bundle,
        include_las=True,
        include_excel=False,
        options=opts,
        progress_cb=lambda pct, stage: progress_events.append((pct, stage)),
    )
    mem_bytes = build_handover_archive_bytes(
        project_name="StreamProj",
        project_description="stream parity",
        wells_bundle=bundle,
        include_las=True,
        include_excel=False,
        options=opts,
    )

    assert disk_path.is_file()
    assert len(progress_events) >= 3
    with (
        zipfile.ZipFile(disk_path, "r") as z_disk,
        zipfile.ZipFile(io.BytesIO(mem_bytes), "r") as z_mem,
    ):
        assert sorted(z_disk.namelist()) == sorted(z_mem.namelist())
        las_entries = [n for n in z_disk.namelist() if n.endswith(".las")]
        assert len(las_entries) == 1
        assert z_disk.read(las_entries[0]) == z_mem.read(las_entries[0])


def test_v1_async_jobs_router_export_preflight_download_and_rbac(tmp_path, monkeypatch):
    """End-to-end API test for lightweight preflight, streaming .zip export download, and RBAC."""
    monkeypatch.setenv("QPP_ASYNC_JOBS_DIR", str(tmp_path / "api_jobs"))
    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "api_parquet"))
    reset_job_manager()

    from quick_pp.app.backend.main import app, get_db_connector
    from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password
    from quick_pp.app.backend.utils.db import get_db
    from quick_pp.database import models as db_models
    from quick_pp.database.objects import Project
    from quick_pp.database.parquet_store import reset_parquet_curve_store

    reset_parquet_curve_store()
    get_db_connector()

    now_iso = datetime.now(timezone.utc).isoformat()
    tag = uuid.uuid4().hex[:8]
    with get_db() as session:
        proj = Project(
            db_session=session, name=f"AsyncJobProj_{tag}", description="jobs"
        )
        proj.save()
        depths = np.linspace(2100.0, 2115.0, 16)
        proj.read_dataframe(
            pd.DataFrame(
                {
                    "WELL_NAME": "JOB-W1",
                    "DEPTH": depths,
                    "TVD": depths,
                    "TVDSS": depths - 20.0,
                    "VSHALE": np.full(16, 0.15),
                    "PHIT": np.full(16, 0.22),
                    "PHIE": np.full(16, 0.19),
                    "SWT": np.full(16, 0.30),
                    "SWE": np.full(16, 0.25),
                    "PERM": np.full(16, 75.0),
                    "ZONES": ["Zone_A"] * 16,
                }
            )
        )
        proj.save()
        pid = int(proj.project_id)

        other_proj = db_models.Project(name=f"OtherProj_{tag}", description="other")
        session.add(other_proj)
        session.flush()
        other_pid = int(other_proj.project_id)

        viewer = db_models.User(
            username=f"job_viewer_{tag}",
            email=f"job_viewer_{tag}@example.com",
            full_name="Job Viewer",
            hashed_password=hash_password("TestPass123!"),
            role="user",
            status="CONFIRMED",
            is_active=1,
            created_at=now_iso,
        )
        session.add(viewer)
        session.flush()
        session.add(
            db_models.ProjectMember(
                project_id=pid,
                user_id=viewer.user_id,
                role="viewer",
            )
        )
        viewer_token = create_jwt_token(viewer.user_id)

    headers = {"Authorization": f"Bearer {viewer_token}"}

    def _poll_until_done(client: TestClient, job_id: str) -> dict:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            r = client.get(f"/api/v1/projects/{pid}/jobs/{job_id}", headers=headers)
            assert r.status_code == 200, r.text
            data = r.json()
            if data["status"] in ("completed", "failed", "cancelled"):
                return data
            time.sleep(0.05)
        raise AssertionError(f"Job {job_id} did not finish within timeout")

    try:
        with TestClient(app) as client:
            # 1. Cross-project RBAC / IDOR protection
            r_idor = client.post(
                f"/api/v1/projects/{other_pid}/jobs/export-preflight",
                json={"profile": "project_archive"},
                headers=headers,
            )
            assert r_idor.status_code == 403

            # 2. Viewer cannot invoke multi-well compute with save=True
            r_save_forbid = client.post(
                f"/api/v1/projects/{pid}/jobs/multi-well-compute",
                json={"operation": "shf_compute", "payload": {"save": True}},
                headers=headers,
            )
            assert r_save_forbid.status_code == 403

            # 3. Lightweight archive preflight returns quickly without building heavy deliverables
            r_pre = client.post(
                f"/api/v1/projects/{pid}/jobs/export-preflight",
                json={"profile": "project_archive"},
                headers=headers,
            )
            assert r_pre.status_code == 200, r_pre.text
            pre_done = _poll_until_done(client, r_pre.json()["job_id"])
            assert pre_done["status"] == "completed", pre_done
            assert pre_done["result"]["lightweight_mode"] is True
            assert pre_done["result"]["wells_count"] == 1
            assert pre_done["result"]["well_names"] == ["JOB-W1"]

            # 4. Async streaming Project Archive export + artifact download
            r_exp = client.post(
                f"/api/v1/projects/{pid}/jobs/export-deliverables",
                json={"profile": "project_archive", "include_excel": False},
                headers=headers,
            )
            assert r_exp.status_code == 200, r_exp.text
            exp_done = _poll_until_done(client, r_exp.json()["job_id"])
            assert exp_done["status"] == "completed", exp_done
            assert exp_done["download_ready"] is True

            r_dl = client.get(
                f"/api/v1/projects/{pid}/jobs/{exp_done['job_id']}/download",
                headers=headers,
            )
            assert r_dl.status_code == 200, r_dl.text
            assert r_dl.headers["content-type"].startswith("application/zip")
            with zipfile.ZipFile(io.BytesIO(r_dl.content), "r") as zf:
                names = zf.namelist()
                assert any(n.endswith("JOB-W1.las") for n in names)
                assert any(n.endswith("CPI_Parameters_Manifest.json") for n in names)
    finally:
        reset_job_manager()
        reset_parquet_curve_store()
