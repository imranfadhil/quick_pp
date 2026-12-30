"""Architecture tests: lazy package loading, Apache Parquet curve store,
RFC 7807 domain error responses, router-level tenant RBAC/IDOR, and
isolated ProcessPoolExecutor report/figure offloading.
"""

from __future__ import annotations

import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


def test_top_level_package_lazy_import_avoids_eager_heavy_modules():
    """Importing quick_pp.core.errors in a fresh interpreter must NOT import matplotlib or mlflow."""
    code = (
        "import sys; "
        "import quick_pp.core.errors as e; "
        "assert hasattr(e, 'PetrophysicsDomainError'); "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was eagerly imported'; "
        "assert 'mlflow' not in sys.modules, 'mlflow was eagerly imported'; "
        "from quick_pp import density_porosity, upscale_logs; "
        "assert callable(density_porosity) and callable(upscale_logs)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_parquet_curve_store_atomic_versioning_pushdown_and_speed(tmp_path):
    """ParquetCurveStore writes atomically, increments versions, verifies SHA-256,
    supports selective column pushdown, and reads 10,000 rows rapidly.
    """
    from quick_pp.database.parquet_store import ParquetCurveStore

    store = ParquetCurveStore(root_dir=tmp_path)
    n = 10_000
    df_v1 = pd.DataFrame(
        {
            "DEPTH": np.linspace(1000.0, 6000.0, n),
            "GR": np.random.default_rng(7).uniform(20.0, 120.0, n),
            "RHOB": np.random.default_rng(8).uniform(2.1, 2.7, n),
            "NPHI": np.random.default_rng(9).uniform(0.05, 0.35, n),
            "RT": np.random.default_rng(10).uniform(1.0, 200.0, n),
        }
    )

    meta_v1 = store.write_well_curves(project_id=10, well_id=42, df=df_v1)
    assert meta_v1.curve_version == 1
    assert meta_v1.row_count == n
    assert len(meta_v1.sha256) == 64
    assert meta_v1.size_bytes > 0
    assert set(meta_v1.columns) == {"DEPTH", "GR", "RHOB", "NPHI", "RT"}

    df_v2 = df_v1.assign(PHIT=0.22)
    meta_v2 = store.write_well_curves(project_id=10, well_id=42, df=df_v2)
    assert meta_v2.curve_version == 2
    assert store.list_versions(10, 42) == [1, 2]

    # Warm up PyArrow/filesystem cache once so cold DLL/FS latency doesn't flake wall-clock checks
    _ = store.read_well_curves(
        project_id=10, well_id=42, curve_version=2, columns=["DEPTH", "GR"]
    )
    t0 = time.perf_counter()
    subset = store.read_well_curves(
        project_id=10, well_id=42, curve_version=2, columns=["DEPTH", "GR"]
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert list(subset.columns) == ["DEPTH", "GR"]
    assert len(subset) == n
    assert np.allclose(subset["DEPTH"].to_numpy(), df_v2["DEPTH"].to_numpy())
    assert elapsed_ms < 250.0, (
        f"Parquet column pushdown read too slow: {elapsed_ms:.1f} ms"
    )


def test_report_worker_process_pool_renders_png_and_shuts_down():
    """ProcessPoolExecutor renders a valid Matplotlib PNG in an isolated spawn worker."""
    from quick_pp.app.backend.services.report_worker import (
        _render_matplotlib_png_worker,
        run_in_report_pool,
        shutdown_report_pool,
    )

    try:
        png = run_in_report_pool(
            _render_matplotlib_png_worker,
            "Isolated Worker Check",
            [1.0, 2.0, 3.0, 4.0],
            [0.12, 0.18, 0.21, 0.16],
            96,
            timeout_s=60.0,
        )
        assert isinstance(png, bytes)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(png) > 500
    finally:
        shutdown_report_pool(wait=True)


def test_rfc7807_domain_errors_and_router_rbac_idor(tmp_path, monkeypatch):
    """Verify RFC 7807 application/problem+json responses, GATE-11 strict error,
    correlated volumetrics endpoint, offloaded figure rendering, and router-level
    RBAC + cross-project IDOR enforcement.
    """
    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "parquet"))
    monkeypatch.setenv(
        "QPP_DATABASE_URL", f"sqlite:///{(tmp_path / 'arch_rbac.db').as_posix()}"
    )

    from quick_pp.app.backend import main as backend_main
    from quick_pp.app.backend.main import app, get_db_connector
    from quick_pp.app.backend.services.report_worker import shutdown_report_pool
    from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password
    from quick_pp.app.backend.utils.db import dispose as dispose_db
    from quick_pp.app.backend.utils.db import get_db
    from quick_pp.database import models as db_models
    from quick_pp.database.parquet_store import reset_parquet_curve_store

    reset_parquet_curve_store()
    backend_main._db_connector_instance = None
    get_db_connector()

    now_iso = datetime.now(timezone.utc).isoformat()
    run_tag = uuid.uuid4().hex[:10]
    with get_db() as session:
        proj_a = db_models.Project(name=f"TenantProjA_{run_tag}", description="A")
        proj_b = db_models.Project(name=f"TenantProjB_{run_tag}", description="B")
        session.add_all([proj_a, proj_b])
        session.flush()

        well_a = db_models.Well(
            project_id=proj_a.project_id,
            name="W-ARCH-1",
            uwi=f"UWI-ARCH-{run_tag}",
            depth_uom="m",
        )
        session.add(well_a)
        session.flush()

        depths = [1000.0, 1000.5, 1001.0, 1001.5]
        gr_vals = [42.0, 48.0, 55.0, 61.0]
        rhob_vals = [2.35, 2.38, 2.41, 2.44]
        gr_curve = db_models.Curve(
            well_id=well_a.well_id,
            mnemonic="GR",
            unit="gAPI",
            data_type="numeric",
        )
        rhob_curve = db_models.Curve(
            well_id=well_a.well_id,
            mnemonic="RHOB",
            unit="g/cm3",
            data_type="numeric",
        )
        session.add_all([gr_curve, rhob_curve])
        session.flush()
        for d, g, r in zip(depths, gr_vals, rhob_vals, strict=True):
            session.add(
                db_models.CurveData(
                    curve_id=gr_curve.curve_id, depth=d, value_numeric=g
                )
            )
            session.add(
                db_models.CurveData(
                    curve_id=rhob_curve.curve_id, depth=d, value_numeric=r
                )
            )

        viewer = db_models.User(
            username=f"viewer_arch_{run_tag}",
            email=f"viewer_arch_{run_tag}@quickpp.local",
            full_name="Viewer",
            hashed_password=hash_password("ViewerPass@2026!"),
            role="user",
            status="CONFIRMED",
            is_active=1,
            created_at=now_iso,
        )
        editor = db_models.User(
            username=f"editor_arch_{run_tag}",
            email=f"editor_arch_{run_tag}@quickpp.local",
            full_name="Editor",
            hashed_password=hash_password("EditorPass@2026!"),
            role="user",
            status="CONFIRMED",
            is_active=1,
            created_at=now_iso,
        )
        session.add_all([viewer, editor])
        session.flush()

        session.add_all(
            [
                db_models.ProjectMember(
                    project_id=proj_a.project_id,
                    user_id=viewer.user_id,
                    role="viewer",
                ),
                db_models.ProjectMember(
                    project_id=proj_a.project_id,
                    user_id=editor.user_id,
                    role="editor",
                ),
                db_models.ProjectMember(
                    project_id=proj_b.project_id,
                    user_id=editor.user_id,
                    role="editor",
                ),
            ]
        )

        pid_a = int(proj_a.project_id)
        pid_b = int(proj_b.project_id)
        viewer_token = create_jwt_token(viewer.user_id)
        editor_token = create_jwt_token(editor.user_id)

    try:
        with TestClient(app) as client:
            # 1. RFC 7807 DeckValidationError on broken SWOF deck (strict=True)
            bad_deck = "SWOF\n0.20 0.0 0.90 10.0\n0.20 0.1 0.80 8.0\n/\n"
            r_deck = client.post(
                "/api/v1/scal/validate-deck-ascii",
                json={"deck_text": bad_deck, "strict": True},
            )
            assert r_deck.status_code == 422
            assert r_deck.headers["content-type"].startswith("application/problem+json")
            prob = r_deck.json()
            assert prob["error_code"] == "SIMULATOR_DECK_VALIDATION_FAILED"
            assert prob["status"] == 422
            assert prob["instance"] == "/api/v1/scal/validate-deck-ascii"

            # 2. Router-level RBAC: viewer cannot write Parquet snapshot (RFC 7807 403)
            r_forbid = client.post(
                f"/api/v1/wells/projects/{pid_a}/wells/W-ARCH-1/parquet/snapshot",
                headers={"Authorization": f"Bearer {viewer_token}"},
            )
            assert r_forbid.status_code == 403
            assert r_forbid.headers["content-type"].startswith(
                "application/problem+json"
            )
            assert r_forbid.json()["error_code"] == "TENANT_ACCESS_DENIED"

            # 3. Editor creates Parquet snapshot
            r_snap = client.post(
                f"/api/v1/wells/projects/{pid_a}/wells/W-ARCH-1/parquet/snapshot",
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_snap.status_code == 200, r_snap.text
            snap_meta = r_snap.json()["snapshot"]
            assert snap_meta["curve_version"] == 1
            assert snap_meta["row_count"] == 4

            # 4. Viewer reads Parquet snapshot with selective column pushdown
            r_read = client.get(
                f"/api/v1/wells/projects/{pid_a}/wells/W-ARCH-1/parquet",
                params=[("columns", "DEPTH"), ("columns", "GR")],
                headers={"Authorization": f"Bearer {viewer_token}"},
            )
            assert r_read.status_code == 200, r_read.text
            body = r_read.json()
            assert set(body["curves"].keys()) == {"DEPTH", "GR"}
            assert body["row_count"] == 4

            # 5. Cross-project IDOR blocked: W-ARCH-1 belongs to proj_a, NOT proj_b
            r_idor = client.get(
                f"/api/v1/wells/projects/{pid_b}/wells/W-ARCH-1/parquet",
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_idor.status_code == 404

            # 6. Correlated Iman-Conover volumetrics endpoint (Gas GIIP Bscf)
            r_vol = client.post(
                "/api/v1/ressum/uncertainty/volumetrics",
                json={
                    "fluid_type": "gas",
                    "area_bound": [800.0, 1200.0],
                    "thickness_bound": [80.0, 100.0, 130.0],
                    "porosity_bound": [0.12, 0.24],
                    "water_saturation_bound": [0.15, 0.45],
                    "volume_factor_bound": [0.004, 0.005],
                    "ntg_bound": [0.65, 0.85],
                    "correlations": [
                        {
                            "param_a": "porosity",
                            "param_b": "water_saturation",
                            "spearman_rho": -0.75,
                        }
                    ],
                    "n_try": 1000,
                    "seed": 42,
                },
            )
            assert r_vol.status_code == 200, r_vol.text
            vol = r_vol.json()
            assert vol["unit"] == "Bscf"
            assert vol["mean"] > 0.0
            rho = vol["achieved_correlations"]["porosity__water_saturation"]
            assert rho == pytest.approx(-0.75, abs=0.06)

            # 7. Offloaded Matplotlib rendering endpoint
            r_fig = client.post(
                "/api/v1/reports/render-figure",
                json={
                    "title": "Offloaded Test Track",
                    "x_values": [1.0, 2.0, 3.0],
                    "y_values": [10.0, 20.0, 15.0],
                    "dpi": 96,
                },
            )
            assert r_fig.status_code == 200
            assert r_fig.headers["content-type"] == "image/png"
            assert r_fig.content[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        shutdown_report_pool(wait=True)
        reset_parquet_curve_store()
        dispose_db()
        backend_main._db_connector_instance = None
