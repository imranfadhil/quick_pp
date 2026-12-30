# Backend Architecture Guide

The web backend lives in `quick_pp/app/backend/` and pairs with the persistence layer in `quick_pp/database/`. It wraps the core `quick_pp` scientific library in a multi-user FastAPI application with tenant RBAC, structured RFC 7807 errors, HTTP mutation auditing, columnar Parquet snapshots, and Redis-backed background workers.

---

## Directory Map

```text
quick_pp/
├── database/
│   ├── db_connector.py          # SQLAlchemy engine & session lifecycle (SQLite / PostgreSQL)
│   ├── models.py                # Relational ORM tables (Project, Well, Curve, ParameterSet, CalcRun, AuditLog, ...)
│   ├── objects.py               # Domain-level Project/Well DB helpers & serialization
│   ├── parquet_store.py         # Versioned Apache Parquet columnar curve snapshots (v1.parquet, v2.parquet, ...)
│   └── project_clone.py         # Deep project cloning (used for cohorts & demo sandboxes)
└── app/backend/
    ├── main.py                  # FastAPI app factory, lifespan hooks, middleware, exception handlers
    ├── router.py                # Legacy /quick_pp/* router aggregator
    ├── worker.py                # Standalone qpp-worker process consuming Redis job queues
    ├── mcp_server.py            # Petrophysical MCP Server & tool registry
    ├── api/v1/
    │   ├── deps.py              # Router-level RBAC & IDOR well-ownership FastAPI dependencies
    │   ├── audit.py             # HTTP mutation audit middleware + X-Request-Id correlation
    │   ├── depth_interval_service.py  # Service helper for v1 depth-interval preview/apply/restore
    │   └── routers/             # Modular /api/v1/* domain routers (ADD NEW ENDPOINTS HERE)
    │       ├── __init__.py      # api_v1_router registry
    │       ├── wells.py         # Parquet snapshots & depth-interval trim/nullify/restore
    │       ├── kh_parity.py     # Multi-well Static-Dynamic kh parity
    │       ├── batch_evaluation.py, choo_shf.py, conditioning_audit.py, ...
    │       ├── jobs.py          # Async job submission, polling, cancellation & admin queue view
    │       └── admin_cohorts.py, admin_projects.py  # University lab & tenant governance
    ├── services/                # Legacy /quick_pp/* endpoints + shared backend services
    │   ├── workspace/           # Modularized workspace compute services
    │   ├── report/              # Modularized FDP / Single-Well CPI report generator
    │   ├── job_manager.py       # Redis-backed AsyncJobManager (with local thread fallback)
    │   ├── report_worker.py     # Isolated ProcessPoolExecutor for Matplotlib/PDF rendering
    │   └── ssot_reference.py    # Live Two-Tier SSOT technical reference loader
    ├── schemas/                 # Shared Pydantic request/response schemas
    ├── fastapi_mlflow/          # MLflow serving + safe_loader.py allowlist (no raw pickle/joblib)
    └── utils/
        ├── auth.py              # JWT auth, RBAC checks, demo-mode helpers
        ├── db.py                # get_db() SQLAlchemy context manager
        └── json_sanitize.py     # NaN / ±Inf -> JSON null sanitizer
```

---

## Two Route Trees: Legacy `/quick_pp/*` vs. Modular `/api/v1/*`

Newcomers are often surprised to see two URL prefixes mounted in `quick_pp/app/backend/main.py`:

1. **Legacy `/quick_pp/*` (`router.py` → `services/*.py`)**: Earlier endpoints grew organically inside `services/*.py`. Existing routes remain supported for backward compatibility, and **CI ratchets their route count** in `tests/test_repository_guardrails.py` so legacy service files cannot grow new endpoints.
2. **Modular `/api/v1/*` (`api/v1/routers/*.py`)**: **All new backend endpoints belong here.** Each router focuses on a single domain, declares explicit Pydantic request/response schemas, uses `Depends(...)` from `api/v1/deps.py`, and is registered in `quick_pp/app/backend/api/v1/routers/__init__.py`.

Good small examples to read first:

- `quick_pp/app/backend/api/v1/routers/kh_parity.py` (~186 lines) — project-scoped read/compute route.
- `quick_pp/app/backend/api/v1/routers/wells.py` (~244 lines) — well-scoped Parquet & depth-interval routes.

---

## End-to-End Request Lifecycle

```mermaid
sequenceDiagram
    participant C as Client /<br/>Browser
    participant M as Middleware<br/>(main.py)
    participant D as RBAC Deps<br/>(deps.py)
    participant R as v1 Router<br/>(def handler)
    participant P as Core Physics +<br/>DB / Parquet

    C->>M: POST /api/v1/wells/projects/1/wells/W1/depth-interval/apply
    M->>M: Assign/validate X-Request-Id (audit.py)
    M->>D: Depends(require_well_write_access)
    D->>D: Decode JWT + check project RBAC +<br/>verify W1 belongs to Project 1
    alt Unauthorized or wrong project (IDOR)
        D-->>C: 401 / 403 application/problem+json<br/>(TenantAccessDeniedError)
    else Authorized
        D->>R: AuthorizedWellContext<br/>(project, well, user, role)
        R->>P: Validate units, run physics,<br/>snapshot Parquet, update SQL + lineage
        alt PetrophysicsDomainError raised
            P-->>M: Typed domain error<br/>(UnitConversionError, PhysicalBoundsError, ...)
            M-->>C: 400 / 422 application/problem+json<br/>(RFC 7807)
        else Success
            P-->>R: Result dict
            R-->>M: sanitize_json_value(result)<br/>(NaN → null)
            M->>M: Record AuditLog row asynchronously
            M-->>C: 200 OK + X-Request-Id header
        end
    end
```

Key architectural invariants along this path:

- **Router-Level RBAC & IDOR Protection (`api/v1/deps.py`)**: Never trust a raw `well_name` or `project_id` in a route handler. Always inject `require_project_role("viewer" | "editor" | "admin")`, `require_well_read_access`, or `require_well_write_access`. Each dependency resolves the user, verifies project membership, and confirms well ownership inside a **single DB session**.
- **Automatic Mutation Auditing (`api/v1/audit.py`)**: `mutation_audit_middleware` intercepts every `POST`/`PUT`/`PATCH`/`DELETE` under `/api/v1/` and `/quick_pp/` (excluding auth/demo endpoints), attaches `X-Request-Id`, and writes a non-blocking row to `audit_log`.
- **Structured RFC 7807 Errors (`quick_pp/core/errors.py`)**: Raise typed subclasses of `PetrophysicsDomainError` (e.g., `UnitConversionError`, `PhysicalBoundsError`, `DepthAlignmentError`, `InsufficientDataError`) rather than bare `except Exception: pass` or unstructured strings. Exception handlers in `main.py` serialize them as `application/problem+json`.
- **NaN-Safe JSON Serialization (`utils/json_sanitize.py`)**: Python floats include `NaN` and `±Infinity`, which are invalid in strict JSON. Every numeric payload passes through `sanitize_json_value(...)` so missing petrophysical samples serialize cleanly as JSON `null` (never `0`).

---

## Persistence: Relational SQL + Columnar Apache Parquet

`quick_pp` intentionally splits storage by access pattern:

- **SQLAlchemy (`quick_pp/database/models.py` — SQLite locally, PostgreSQL 17 in Docker)**: Stores structured relational metadata—users, cohorts, projects, wells, ancillary tables (tops, surveys, core plugs, SCAL, FPT pressure stations), append-only `ParameterSet` / `CalcRun` calculation lineage, curve staleness flags (`quick_pp/core/lineage_dag.py`), and `AuditLog`.
- **Apache Parquet (`quick_pp/database/parquet_store.py`)**: Stores immutable, zstd-compressed, monotonically versioned curve snapshots (`v1.parquet`, `v2.parquet`, ...) keyed by `(project_id, well_id, curve_version)` with atomic write-to-temp-and-rename and SHA-256 digests. Reading `columns=["DEPTH", "GR", "RHOB"]` uses Parquet column pushdown instead of loading every curve in a wide well table.

---

## Concurrency & Background Execution

FastAPI runs on an `asyncio` event loop, while SQLAlchemy, Pandas, NumPy, and Matplotlib are synchronous and CPU/I/O-heavy. `quick_pp` follows three strict rules so one user's calculation never freezes the server for everyone else:

1. **Use plain `def` (not `async def`) for synchronous routes**: FastAPI automatically executes plain `def` handlers in its worker threadpool instead of blocking the event loop.
2. **Offload multi-second workloads to Redis + `qpp-worker`**: Batch multi-well evaluation, ML training, deliverables packaging, and report generation are enqueued through `quick_pp/app/backend/services/job_manager.py` (`AsyncJobManager`) and executed by `quick_pp/app/backend/worker.py`.
3. **Isolate Matplotlib/PDF rendering in `report_worker.py`**: Matplotlib relies on non-thread-safe global state; `quick_pp/app/backend/services/report_worker.py` runs plotting/PDF jobs inside a bounded `spawn` `ProcessPoolExecutor` (`async_run_in_report_pool` / `run_in_report_pool`).
4. **Stay multi-worker safe**: Never store cross-request state in module-level Python globals when running multiple Gunicorn workers—use PostgreSQL or Redis.

---

## Security Highlights

- **Safe ML Artifact Loading (`quick_pp/app/backend/fastapi_mlflow/safe_loader.py`)**: Raw `pickle.load`, `joblib.load`, and `cloudpickle.load` are prohibited in `fastapi_mlflow/` (statically checked in CI). All MLflow URIs and artifacts pass allowlist and extension checks.
- **No silent exception swallows**: `tests/test_repository_guardrails.py` ratchets silent `except` blocks and Bandit (`ruff --select S`) security rules across `api/v1/`, `core/`, `fastapi_mlflow/`, `json_sanitize.py`, and `parquet_store.py`.

---

## Checklist: Adding a New Backend Endpoint

1. Put the pure physics/domain logic in `quick_pp/` (with Google docstrings, `References:`, `Assumptions:`, and unit tests).
2. Add a modular router (or route) under `quick_pp/app/backend/api/v1/routers/` and register it in `api/v1/routers/__init__.py`.
3. Use explicit Pydantic models, plain `def`, `Depends(...)` from `api/v1/deps.py`, `sanitize_json_value`, and typed `PetrophysicsDomainError` exceptions.
4. Sync the frontend TypeScript OpenAPI contract:
   ```bash
   python scripts/qpp_dev.py sync-api   # or: make sync-api
   ```
5. Verify locally:
   ```bash
   python scripts/qpp_dev.py check
   pytest -q tests/test_repository_guardrails.py
   ```

Live interactive API docs are always available at `http://localhost:6312/docs` (Swagger UI) and `http://localhost:6312/redoc` when the backend is running.
