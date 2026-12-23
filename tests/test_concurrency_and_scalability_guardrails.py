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
    services_dir = REPO_ROOT / "quick_pp" / "app" / "backend" / "services"
    offenders: list[str] = []
    for py_file in sorted(services_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.AsyncFunctionDef):
                has_async_op = any(
                    isinstance(child, (ast.Await, ast.AsyncFor, ast.AsyncWith))
                    for child in ast.walk(node)
                )
                if not has_async_op:
                    offenders.append(f"{py_file.name}:{node.lineno}:{node.name}")
    assert not offenders, (
        "Found zero-await async def handlers in backend services (use plain `def` "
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
