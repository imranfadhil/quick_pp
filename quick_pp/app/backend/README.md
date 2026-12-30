# `quick_pp` Backend (`quick_pp/app/backend`)

FastAPI web backend wrapping the core `quick_pp` petrophysics library with modular `/api/v1/` routers, router-level tenant RBAC & IDOR protection, automatic HTTP mutation auditing, RFC 7807 error responses, Apache Parquet curve snapshots, Redis-backed async workers, and the built-in Petrophysical MCP Server.

> **Full documentation:** See [Backend Architecture Guide](../../../docs/architecture/backend-guide.md), [System Overview](../../../docs/architecture/system-overview.md), [Anatomy of a Feature](../../../docs/architecture/anatomy-of-a-feature.md), and [Student Code Tour](../../../docs/architecture/student-code-tour.md).

---

## Folder Map

| Path | Responsibility |
| :--- | :--- |
| `main.py` | FastAPI app factory, lifespan startup/shutdown, CORS/GZip/audit/demo middleware, RFC 7807 exception handlers. |
| `api/v1/routers/` | **Add all new REST endpoints here** (registered in `api/v1/routers/__init__.py`). Clean examples: `wells.py`, `kh_parity.py`. |
| `api/v1/deps.py` | FastAPI `Depends(...)` helpers for project RBAC & well-ownership verification (`require_project_role`, `require_well_read_access`, `require_well_write_access`). |
| `api/v1/audit.py` | `mutation_audit_middleware` — correlates `X-Request-Id` and logs API mutations to `audit_log`. |
| `router.py` & `services/` | Legacy `/quick_pp/*` routes (ratcheted in CI so route count cannot grow) plus shared compute/report/job services (`services/workspace/`, `services/report/`, `services/job_manager.py`, `services/report_worker.py`). |
| `worker.py` | Standalone `qpp-worker` process consuming Redis-backed `AsyncJobManager` queues. |
| `schemas/` | Shared Pydantic request/response models. |
| `fastapi_mlflow/` | MLflow model serving with allowlist checks in `safe_loader.py` (raw `pickle`/`joblib` loading is forbidden). |
| `mcp_server.py` | In-process Petrophysical MCP tools and JSON-RPC endpoint. |
| `utils/` | JWT/RBAC (`auth.py`), SQLAlchemy session manager (`db.py`), NaN-safe JSON serialization (`json_sanitize.py`). |

Relational ORM models and versioned Apache Parquet storage live in `quick_pp/database/` (`models.py`, `objects.py`, `db_connector.py`, `parquet_store.py`).

---

## Running & Testing Locally

Run commands from the repository root:

```bash
# Start FastAPI backend with auto-reload on http://localhost:6312
python main.py backend --debug
# Interactive Swagger UI: http://localhost:6312/docs

# Run fast pre-PR checks (Ruff + Bandit security + architecture guardrails + Svelte check)
python scripts/qpp_dev.py check

# Run architecture & provenance guardrails
pytest -q tests/test_repository_guardrails.py

# Run full offline backend test suite
QPP_DATABASE_URL=sqlite:///:memory: pytest -q tests/

# REQUIRED after adding or changing any FastAPI route or Pydantic schema:
python scripts/qpp_dev.py sync-api   # or: make sync-api
```

---

## Non-Negotiable Conventions

1. **New routes go in `api/v1/routers/`** — never add new routes to legacy `services/*.py`.
2. **Enforce RBAC via `api/v1/deps.py`** on every project- or well-scoped endpoint.
3. **Use plain `def` (not `async def`)** for handlers executing synchronous SQLAlchemy, Pandas/NumPy, or Parquet I/O so they run in FastAPI's threadpool.
4. **Preserve `NaN` as `null`** via `utils/json_sanitize.py` (`sanitize_json_value`) and raise typed `PetrophysicsDomainError` subclasses (`quick_pp/core/errors.py`) instead of silent `except Exception: pass`.
5. **Sync the OpenAPI TypeScript contract** with `python scripts/qpp_dev.py sync-api` before committing route/schema changes.
