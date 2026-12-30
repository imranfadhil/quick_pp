"""Concurrency, scalability, and multi-user guardrails for quick_pp.

Verifies production invariants required for 50+ concurrent users:
- Database URL normalization prevents repeated pool disposal on ``get_db()``.
- Durable batch preview capacity eviction never deletes actively running previews.
- Backend service modules do not declare zero-await ``async def`` handlers that
  would block the asyncio event loop.
- HTTP mutation audit middleware offloads synchronous DB writes off the event loop.
- LLM IPv4 context manager is thread-safe and reference-counted.
- Rock-typing classifiers bound ``n_jobs`` and avoid ``O(N^2 log N)`` ``absolute_error``.
- Uncertainty Monte Carlo helpers enforce realization/trial caps and verify the
  closed-form quadratic Waxman-Smits ($n = 2$) fast path against the governing equation.
- Docker/Nginx deployment templates enable GZip compression, zombie reaping, and
  shared batch preview storage.
"""

from __future__ import annotations

import ast
import asyncio
import socket
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_db_url_normalization_matches_engine_url():
    from quick_pp.database.db_connector import DBConnector

    norm_pg = DBConnector.normalize_db_url("postgres://user:pass@localhost:5432/qpp")
    norm_pg2 = DBConnector.normalize_db_url("postgresql://user:pass@localhost:5432/qpp")
    assert norm_pg == norm_pg2
    assert norm_pg.startswith(("postgresql://", "postgresql+psycopg2://"))
    assert DBConnector.normalize_db_url(norm_pg) == norm_pg


def test_batch_preview_store_never_evicts_running_previews(tmp_path):
    from quick_pp.app.backend.services.batch_preview_store import (
        DurableBatchPreviewStore,
    )

    store = DurableBatchPreviewStore(
        root_dir=tmp_path / "previews",
        ttl_seconds=1800,
        max_previews=3,
        max_bytes=64 * 1024 * 1024,
    )

    store.create(
        preview_id="completed_preview_0001",
        project_id=1,
        request_payload={},
        total=2,
        status="completed",
    )
    store.create(
        preview_id="running_preview_000001",
        project_id=1,
        request_payload={},
        total=2,
        status="running",
    )
    store.create(
        preview_id="running_preview_000002",
        project_id=1,
        request_payload={},
        total=2,
        status="running",
    )
    # Creating a 4th preview exceeds max_previews=3: completed preview may be evicted,
    # but both running previews must remain untouched.
    store.create(
        preview_id="running_preview_000003",
        project_id=1,
        request_payload={},
        total=2,
        status="running",
    )

    assert store.read_manifest(1, "completed_preview_0001") is None
    assert store.read_manifest(1, "running_preview_000001") is not None
    assert store.read_manifest(1, "running_preview_000002") is not None
    assert store.read_manifest(1, "running_preview_000003") is not None


def test_no_zero_await_async_handlers_in_backend_services():
    backend_dir = REPO_ROOT / "quick_pp" / "app" / "backend"
    scan_dirs = [
        backend_dir / "services",
        backend_dir / "api" / "v1" / "routers",
    ]
    offenders: list[str] = []
    for scan_dir in scan_dirs:
        for py_file in sorted(scan_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.AsyncFunctionDef):
                    has_async_op = any(
                        isinstance(child, (ast.Await, ast.AsyncFor, ast.AsyncWith))
                        for child in ast.walk(node)
                    )
                    if not has_async_op:
                        rel = py_file.relative_to(backend_dir).as_posix()
                        offenders.append(f"{rel}:{node.lineno}:{node.name}")
    assert not offenders, (
        "Found zero-await async def handlers in backend services/routers (use plain `def` "
        f"so FastAPI runs them in the threadpool): {offenders}"
    )


def test_mutation_audit_middleware_offloads_sync_audit_to_thread():
    from quick_pp.app.backend.api.v1 import audit

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/projects/1/test",
        "headers": [],
        "query_string": b"",
    }
    req = Request(scope)

    async def _call_next(_request: Request):
        return JSONResponse({"ok": True}, status_code=200)

    called_in_to_thread = {"flag": False}

    async def _fake_to_thread(fn, *args, **kwargs):
        called_in_to_thread["flag"] = fn is audit.record_http_mutation_audit
        return None

    with patch.object(audit.asyncio, "to_thread", side_effect=_fake_to_thread):
        resp = asyncio.run(audit.mutation_audit_middleware(req, _call_next))

    assert resp.status_code == 200
    assert called_in_to_thread["flag"] is True


def test_chat_force_ipv4_context_is_thread_safe():
    from quick_pp.app.backend.services import chat

    orig_getaddrinfo = socket.getaddrinfo
    errors: list[Exception] = []

    def _worker():
        try:
            with chat._force_ipv4_context():
                time.sleep(0.01)
                # Ensure socket.getaddrinfo is callable without recursion
                socket.getaddrinfo("127.0.0.1", 80)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors
    assert socket.getaddrinfo is orig_getaddrinfo


def test_rock_type_bounds_parallelism_and_avoids_quadratic_criterion(monkeypatch):
    from quick_pp.rock_type import _safe_sklearn_n_jobs

    monkeypatch.delenv("QPP_SKLEARN_N_JOBS", raising=False)
    assert _safe_sklearn_n_jobs() == 1

    monkeypatch.setenv("QPP_SKLEARN_N_JOBS", "64")
    assert _safe_sklearn_n_jobs() == 4

    src = (REPO_ROOT / "quick_pp" / "rock_type.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    unbounded_n_jobs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "n_jobs"
                    and isinstance(kw.value, ast.UnaryOp)
                    and isinstance(kw.value.op, ast.USub)
                    and isinstance(kw.value.operand, ast.Constant)
                    and kw.value.operand.value == 1
                ):
                    unbounded_n_jobs.append(node.lineno)
    assert not unbounded_n_jobs, f"Found n_jobs=-1 calls at lines {unbounded_n_jobs}"
    assert '"absolute_error"' not in src


def test_uncertainty_caps_and_waxman_smits_n2_fast_path(monkeypatch):
    from quick_pp.uncertainty import (
        MAX_MC_LOG_REALIZATIONS,
        MAX_MC_VOLUMETRIC_TRIALS,
        _clamp_mc_log_realizations,
        _clamp_mc_volumetric_trials,
        _vectorized_waxman_smits_saturation,
    )

    monkeypatch.delenv("QPP_MAX_MC_VOLUMETRIC_TRIALS", raising=False)
    monkeypatch.delenv("QPP_MAX_MC_LOG_REALIZATIONS", raising=False)
    assert _clamp_mc_volumetric_trials(500_000) == MAX_MC_VOLUMETRIC_TRIALS
    assert _clamp_mc_log_realizations(5_000) == MAX_MC_LOG_REALIZATIONS

    # Analytical benchmark: Sw^2 + Rw * B * Qv * Sw - a * Rw / (phit^m * Rt) = 0
    rt = np.array([2.0, 10.0, 50.0, 200.0])
    rw = np.full_like(rt, 0.05)
    phit = np.array([0.25, 0.20, 0.18, 0.15])
    qv = np.array([0.0, 0.15, 0.35, 0.60])
    b_val = np.full_like(rt, 3.83)
    a_val, m_val = 1.0, 2.0

    sw_fast = _vectorized_waxman_smits_saturation(
        rt=rt,
        rw=rw,
        phit=phit,
        Qv=qv,
        B=b_val,
        a=a_val,
        m=m_val,
        n=2.0,
        clip_upper=None,
    )
    rhs = a_val * (phit ** (-m_val)) * rw / rt
    residual = sw_fast**2 + rw * b_val * qv * sw_fast - rhs
    assert np.allclose(residual, 0.0, atol=1e-12)

    # Clean-sand limit (Qv = 0): reduces to Archie Sw = sqrt(a * Rw / (phit^m * Rt))
    assert sw_fast[0] == pytest.approx(np.sqrt(rhs[0]), rel=1e-12)

    # Wet-rock limit (Rt = Ro = a * Rw / (phit^m * (1 + Rw * B * Qv))): Sw == 1.0
    ro = a_val * rw / ((phit**m_val) * (1.0 + rw * b_val * qv))
    sw_wet = _vectorized_waxman_smits_saturation(
        rt=ro, rw=rw, phit=phit, Qv=qv, B=b_val, a=a_val, m=m_val, n=2.0
    )
    assert np.allclose(sw_wet, 1.0, atol=1e-12)


def test_nginx_and_compose_multi_user_guardrails():
    nginx_src = (REPO_ROOT / "quick_pp" / "app" / "docker" / "nginx.conf").read_text(
        encoding="utf-8"
    )
    assert "gzip on;" in nginx_src
    assert "application/json" in nginx_src

    compose_src = (
        REPO_ROOT / "quick_pp" / "app" / "docker" / "docker-compose.yaml"
    ).read_text(encoding="utf-8")
    assert "init: true" in compose_src
    assert "max_connections=" in compose_src
    assert "QUICK_PP_BATCH_PREVIEW_DIR=/code/tmp_jobs/batch_previews" in compose_src
    assert "QPP_WORKER_REPLICAS" in compose_src


def test_parquet_read_cache_embeds_atomic_footer_fingerprint(tmp_path):
    import pandas as pd

    from quick_pp.database.parquet_store import ParquetCurveStore

    store = ParquetCurveStore(root_dir=tmp_path / "pq_store")
    df = pd.DataFrame(
        {"DEPTH": [1000.0, 1001.0], "GR": [45.0, 52.0], "RHOB": [2.3, 2.4]}
    )
    store.write_read_cache(1, 10, df, fingerprint="fp_v1")

    # Even if the sidecar JSON is removed or corrupted, atomic footer metadata validates freshness.
    store._read_cache_meta_path(1, 10).unlink(missing_ok=True)
    hit = store.read_cache_if_fresh(1, 10, fingerprint="fp_v1", columns=["DEPTH", "GR"])
    assert hit is not None
    assert list(hit.columns) == ["DEPTH", "GR"]
    assert len(hit) == 2

    # Stale fingerprint must miss cleanly.
    miss = store.read_cache_if_fresh(1, 10, fingerprint="fp_v2")
    assert miss is None


def test_merged_cache_uses_true_lru_eviction(monkeypatch):
    import pandas as pd

    from quick_pp.app.backend.services import database as db_svc

    monkeypatch.setattr(db_svc, "_cache_max_entries", 2)
    with db_svc._merged_cache_lock:
        db_svc._merged_data_cache.clear()

    df = pd.DataFrame({"DEPTH": [100.0]})
    db_svc._merged_cache_put("1_W1_0.16", 1.0, df)
    db_svc._merged_cache_put("1_W2_0.16", 2.0, df)
    # Touch W1 so W2 becomes least-recently-used.
    assert db_svc._merged_cache_get("1_W1_0.16") is not None
    db_svc._merged_cache_put("1_W3_0.16", 3.0, df)

    with db_svc._merged_cache_lock:
        keys = list(db_svc._merged_data_cache.keys())
        db_svc._merged_data_cache.clear()
    assert "1_W1_0.16" in keys
    assert "1_W3_0.16" in keys
    assert "1_W2_0.16" not in keys


def test_report_listing_discovers_persisted_worker_reports(tmp_path, monkeypatch):
    import json

    from quick_pp.app.backend.services import report as report_svc

    monkeypatch.setattr(report_svc, "REPORTS_STATIC_ROOT", tmp_path)
    with report_svc._REPORTS_STORE_LOCK:
        report_svc._REPORTS_STORE.clear()

    # Simulate a report persisted to disk by qpp-worker (not in this process's _REPORTS_STORE).
    rpt_dir = tmp_path / "rpt_worker_001"
    rpt_dir.mkdir(parents=True, exist_ok=True)
    (rpt_dir / "report.json").write_text(
        json.dumps(
            {
                "report_id": "rpt_worker_001",
                "project_id": "77",
                "title": "Worker FDP Report",
                "author": "Student 1",
                "report_type": "MULTI_WELL_FDP",
                "well_names": ["W-1"],
                "created_at": "2026-12-23 14:00",
                "updated_at": "2026-12-23 14:01",
            }
        ),
        encoding="utf-8",
    )

    listed = report_svc.api_list_project_reports(77)
    assert len(listed["reports"]) == 1
    assert listed["reports"][0]["report_id"] == "rpt_worker_001"
    latest = report_svc.get_latest_project_report(77)
    assert latest is not None and latest["report_id"] == "rpt_worker_001"


def test_vectorized_json_sanitize_preserves_tristate_semantics():
    import pandas as pd

    from quick_pp.app.backend.utils.json_sanitize import (
        dataframe_to_json_records,
        sanitize_json_value,
    )

    arr = np.array([1.5, np.nan, np.inf, -np.inf, 0.0], dtype=float)
    assert sanitize_json_value(arr) == [1.5, None, None, None, 0.0]

    int_arr = np.array([1, 2, 3], dtype=np.int64)
    assert sanitize_json_value(int_arr) == [1, 2, 3]

    df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0],
            "PHIT": [0.22, np.nan],
            "SW": [np.inf, 0.35],
            "ZONE": ["A", "B"],
        }
    )
    recs = dataframe_to_json_records(df)
    assert recs == [
        {"DEPTH": 1000.0, "PHIT": 0.22, "SW": None, "ZONE": "A"},
        {"DEPTH": 1001.0, "PHIT": None, "SW": 0.35, "ZONE": "B"},
    ]


def test_setup_db_creates_perf_indexes_and_omits_duplicate_curve_data_indexes(tmp_path):
    from sqlalchemy import text

    from quick_pp.database.db_connector import DBConnector

    db_file = tmp_path / "idx_check.db"
    conn = DBConnector(f"sqlite:///{db_file.as_posix()}")
    try:
        conn.setup_db(force=True)
        with conn.get_session() as session:
            indexes = {
                r[0]
                for r in session.execute(
                    text("SELECT name FROM sqlite_master WHERE type='index'")
                ).fetchall()
            }
        assert "idx_wells_project_name" in indexes
        assert "idx_calc_runs_well_ts" in indexes
        assert "idx_parameter_sets_well_mod_ver" in indexes
        assert "idx_audit_log_timestamp" in indexes
        assert "idx_curve_data_curve_id" not in indexes
        assert "idx_curve_data_curve_id_depth" not in indexes
    finally:
        conn.dispose()


def test_vectorized_rock_param_extraction_handles_mixed_flags_and_nans():
    from quick_pp.saturation import _extract_rock_param_arrays

    rf = np.array([1, 2, 1, 0, np.nan, 3], dtype=float)
    a_arr, b_arr, _c_arr, _d_arr, swirr_arr, nr_mask = _extract_rock_param_arrays(
        n=len(rf),
        rock_flag_arr=rf,
        shm_params={
            "1": {"a": 0.8, "b": -0.4, "swirr": 0.08},
            "2": {"a": 1.2, "b": -0.6, "swirr": 0.15},
        },
        model="leverett_j",
        non_reservoir_flags=[0],
    )
    # Median numeric rock key ("2") is selected as default for unmapped/NaN flags;
    # flag 0 is routed to leverett_j poor_rock defaults and marked non-reservoir.
    assert np.allclose(a_arr[[0, 1, 2, 4, 5]], [0.8, 1.2, 0.8, 1.2, 1.2])
    assert np.allclose(b_arr[[0, 1, 2, 4, 5]], [-0.4, -0.6, -0.4, -0.6, -0.6])
    assert np.allclose(swirr_arr[[0, 1, 2, 4, 5]], [0.08, 0.15, 0.08, 0.15, 0.15])
    assert nr_mask.tolist() == [False, False, False, True, False, False]
    assert swirr_arr[3] >= 0.90


def test_upscale_logs_linear_binning_and_step_log_hcpv_conservation():
    import pandas as pd

    from quick_pp.upscaling import upscale_logs, verify_hcpv_conservation

    rng = np.random.default_rng(7)
    n = 4000
    depth = np.linspace(2000.0, 2600.0, n)
    phit = rng.uniform(0.08, 0.28, n)
    swt = rng.uniform(0.15, 0.85, n)
    perm = np.exp(rng.uniform(0.5, 5.0, n))
    zones = np.where(depth < 2300.0, "UPPER", "LOWER")
    df = pd.DataFrame(
        {
            "DEPTH": depth,
            "PHIT": phit,
            "SWT": swt,
            "PERM": perm,
            "ZONES": zones,
        }
    )

    blocked = upscale_logs(
        df,
        cell_size=2.0,
        by_zone=True,
        zone_col="ZONES",
        return_step_log=False,
    )
    step_log = upscale_logs(
        df,
        cell_size=2.0,
        by_zone=True,
        zone_col="ZONES",
        return_step_log=True,
    )
    assert len(blocked) > 200
    assert len(step_log) == n
    assert "PHIT_BLK" in step_log.columns
    assert "SWT_BLK" in step_log.columns
    qc = verify_hcpv_conservation(df, blocked, rtol=1e-4)
    assert qc["conserved"], f"HCPV conservation failed: {qc}"


def test_multi_mineral_vectorized_shaly_sand_bisection_matches_conductivity():
    from scipy.optimize import brentq

    from quick_pp.lithology.multi_mineral import (
        MultiMineral,
        dual_water_conductivity,
        sandsiltclay_waxman_smits_conductivity,
    )

    n = 30
    phit = np.linspace(0.08, 0.28, n)
    sw_true = np.linspace(0.25, 0.95, n)
    vclay = np.linspace(0.05, 0.35, n)
    a, m, n_exp = 1.0, 2.0, 1.8  # n != 2.0 triggers vectorized bisection path
    rw, rwb = 0.05, 0.02
    b_val = 4.5
    qv_scalar = 0.25

    for model_name in ("waxman_smits", "dual_water"):
        if model_name == "waxman_smits":
            ct_true = sandsiltclay_waxman_smits_conductivity(
                phit,
                sw_true,
                vclay,
                rw=rw,
                B=b_val,
                Qv=qv_scalar,
                a=a,
                m=m,
                n=n_exp,
            )
        else:
            ct_true = dual_water_conductivity(
                phit,
                sw_true,
                vclay,
                rw=rw,
                rwb=rwb,
                a=a,
                m=m,
                n=n_exp,
            )
        rt = 1.0 / np.maximum(ct_true, 1e-6)

        v_shale = vclay
        v_quartz = np.clip(1.0 - phit - v_shale, 0.05, 0.95)
        v_water = phit * sw_true
        v_oil = phit * (1.0 - sw_true)
        rhob = 2.65 * v_quartz + 2.45 * v_shale + 1.0 * v_water + 0.80 * v_oil
        nphi = -0.02 * v_quartz + 0.35 * v_shale + 1.0 * v_water + 0.95 * v_oil
        gr = 15.0 * v_quartz + 130.0 * v_shale

        solver = MultiMineral(
            minerals=["QUARTZ", "SHALE"],
            fluids=["WATER", "OIL"],
            conductivity_model=model_name,
            conductivity_params={
                "a": a,
                "m": m,
                "n": n_exp,
                "rw": rw,
                "rwb": rwb,
                "B": b_val,
                "Qv": qv_scalar,
            },
            two_stage=True,
        )
        res = solver.estimate_lithology(
            rhob=rhob,
            nphi=nphi,
            gr=gr,
            rt=rt,
        )
        sw_col = "SWT" if "SWT" in res else "SW"
        sw_out = np.asarray(res[sw_col], dtype=float)
        phit_out = np.asarray(res["PHIT_CONSTRUCTED"], dtype=float)
        vsh_out = np.asarray(res["VCLAY"], dtype=float)
        assert np.all(np.isfinite(sw_out))
        assert np.all((sw_out >= 0.0) & (sw_out <= 1.0))

        # Interior non-clamped samples must satisfy the Stage 2 conductivity equation
        # identically to scalar brentq (< 1e-6 Sw difference).
        interior = (sw_out > 1e-3) & (sw_out < 0.999)
        assert np.any(interior)
        for idx in np.flatnonzero(interior)[:5]:
            target_ct = 1.0 / float(rt[idx])
            if model_name == "waxman_smits":
                sw_ref = brentq(
                    lambda s, p=float(phit_out[idx]), vc=float(vsh_out[idx]), t=target_ct: (
                        float(
                            sandsiltclay_waxman_smits_conductivity(
                                p,
                                s,
                                vc,
                                rw=rw,
                                B=b_val,
                                Qv=qv_scalar,
                                a=a,
                                m=m,
                                n=n_exp,
                            )
                        )
                        - t
                    ),
                    1e-4,
                    1.0,
                )
            else:
                sw_ref = brentq(
                    lambda s, p=float(phit_out[idx]), vc=float(vsh_out[idx]), t=target_ct: (
                        float(
                            dual_water_conductivity(
                                p,
                                s,
                                vc,
                                rw=rw,
                                rwb=rwb,
                                a=a,
                                m=m,
                                n=n_exp,
                            )
                        )
                        - t
                    ),
                    1e-4,
                    1.0,
                )
            assert abs(float(sw_out[idx]) - sw_ref) < 1e-5


def test_zone_resolver_vectorized_cascade_preserves_precedence_and_provenance():
    from quick_pp.core.zone_resolver import resolve_parameter_cascade

    depths = np.array([1000.0, 1050.0, 1150.0, 1250.0, 1350.0, 1450.0])
    tops = [
        {"name": "ZoneA", "depth": 1000.0, "pressure_system": "PS1"},
        {"name": "ZoneB", "depth": 1200.0, "pressure_system": "PS2"},
        {"name": "ZoneC", "depth": 1300.0},
    ]
    res = resolve_parameter_cascade(
        depths,
        "m",
        tops=tops,
        depth_overrides=[{"top": 1040.0, "bottom": 1060.0, "enabled": True, "m": 2.45}],
        electrical_zones=[{"zone_name": "ZoneA", "m": 2.20}],
        fluid_systems=[{"name": "PS2", "m": 1.95}],
        stratigraphic_zones={"ZoneC": {"m": 1.85}},
        well_config={"m": 1.75},
        project_defaults={"m": 1.70},
        global_default=2.0,
    )
    assert np.allclose(res.values, [2.20, 2.45, 2.20, 1.95, 1.85, 1.85])
    assert res.origins[0] == "electrical_zone"
    assert res.origins[1] == "depth_override"
    assert res.origins[3] == "fluid_system"
    assert res.origins[4] == "stratigraphic_zone"
    assert "ZoneA" in res.zone_provenance
    assert res.zone_provenance["ZoneA"]["sample_count"] == 3


def test_las_mmap_linear_concatenation_parses_sections(tmp_path):
    from quick_pp.las_handler import read_las_file_mmap

    las_path = tmp_path / "synthetic.las"
    lines = [
        "~Version Information",
        " VERS. 2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
        " WRAP. NO : ONE LINE PER DEPTH STEP",
        "~Well Information",
        " STRT.M 1000.00 : START DEPTH",
        " STOP.M 1002.00 : STOP DEPTH",
        " STEP.M 0.50 : STEP",
        " NULL. -999.25 : NULL VALUE",
        " WELL. TEST-W1 : WELL",
        "~Curve Information",
        " DEPT.M : DEPTH",
        " GR.GAPI : GAMMA RAY",
        " RHOB.G/C3 : BULK DENSITY",
        "~ASCII",
    ]
    for i in range(5):
        lines.append(f" {1000.0 + 0.5 * i:.2f} {45.0 + i:.2f} {2.35 + 0.01 * i:.3f}")
    las_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(las_path, "rb") as fh:
        curves_raw, header, _well = read_las_file_mmap(fh)
    df = curves_raw[0] if isinstance(curves_raw, tuple) else curves_raw
    assert len(df) == 5
    assert "DEPTH" in df.columns or "DEPT" in df.columns
    assert "GR" in df.columns and "RHOB" in df.columns
    assert header is not None


def test_geostatistics_batched_local_kriging_honors_dense_conditioning():
    from quick_pp.geostatistics import simulate_pfield_1d

    rng = np.random.default_rng(123)
    depths = np.linspace(1500.0, 2100.0, 1200)
    # 600 conditioning points triggers the local 32-NN batched Simple Kriging branch (> 500)
    cond_idx = np.arange(0, 1200, 2)
    cond_depths = depths[cond_idx]
    cond_y = np.sin(cond_depths / 40.0) + 0.1 * rng.standard_normal(len(cond_idx))

    p_out, y_out = simulate_pfield_1d(
        depths=depths,
        variogram_model="spherical",
        vertical_range=25.0,
        nugget=0.0,
        n_realizations=12,
        seed=42,
        cond_depths=cond_depths,
        cond_scores=cond_y,
    )
    assert p_out.shape == (12, 1200)
    assert y_out.shape == (12, 1200)
    assert np.all(np.isfinite(p_out))
    assert np.all(np.isfinite(y_out))
    assert np.all((p_out > 0.0) & (p_out < 1.0))
    # Conditioning samples with nugget=0 must closely honor cond_y across all realizations
    max_err = float(np.max(np.abs(y_out[:, cond_idx] - cond_y[None, :])))
    assert max_err < 1e-2, f"Conditioning mismatch in local 32-NN kriging: {max_err}"
