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
