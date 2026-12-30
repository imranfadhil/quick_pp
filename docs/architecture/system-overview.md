# System Architecture Overview

`quick_pp` is both a standalone **scientific Python package** (usable in scripts and Jupyter notebooks) and a **full-stack petrophysical web workstation**. Understanding how the repository separates pure subsurface physics from web plumbing, persistence, and UI rendering is the fastest way to navigate the codebase.

---

## High-Level Architecture

```mermaid
flowchart TB
    User["User / Student Browser"] --> Nginx["Nginx Reverse Proxy<br/>(:8080)"]

    subgraph AppTier["Web & API Tier"]
        direction LR
        FE["SvelteKit 5 Frontend<br/>(:5469 / :5173)"]
        BE["FastAPI Backend<br/>(:6312)"]
        BE -. "make sync-api<br/>(OpenAPI → TS)" .-> FE
    end

    Nginx -- "/ (GET/HEAD)" --> FE
    Nginx -- "/api/v1/*, /quick_pp/*, /docs" --> BE

    subgraph ComputeTier["Async & Report Compute"]
        direction LR
        ReportPool["Report Worker Pool<br/>(ProcessPoolExecutor)"]
        Redis["Redis 7<br/>Broker & Job State"]
        Worker["qpp-worker<br/>Replicas"]
        Redis <--> Worker
    end

    BE --> ReportPool
    BE <--> Redis

    subgraph DataTier["Core Physics & Persistence"]
        direction LR
        Core["Core Physics & Contracts<br/>(pure Python + NumPy/SciPy)"]
        DB["PostgreSQL 17 / SQLite<br/>(SQLAlchemy ORM)"]
        Parquet["Apache Parquet<br/>Curve Store"]
    end

    BE --> Core
    BE --> DB
    BE --> Parquet
    Worker --> Core
    Worker --> DB
    Worker --> Parquet
```

---

## The Four Layers & Dependency Direction

Dependencies flow **inward toward pure Python physics**—never outward from core math into web or plotting frameworks:

| Layer | Location | Responsibilities | Forbidden Dependencies |
| :--- | :--- | :--- | :--- |
| **1. Core Contracts & SSOT** | `quick_pp/constants.py`, `quick_pp/core/` | Physical constants, Energistics-aligned Units of Measure (`units.py`), RFC 7807 domain errors (`errors.py`), curve dependency DAG (`lineage_dag.py`), depth-interval math (`depth_interval.py`). | Never imports `fastapi`, `matplotlib`, `mlflow`, `welly`, `lasio`, `dlisio`, or `scikit-learn`. |
| **2. Subsurface Physics & ML** | `quick_pp/*.py`, `quick_pp/machine_learning/`, `quick_pp/deliverables/` | Deterministic/probabilistic petrophysics, SCAL, FPT/SHF, rock physics, uncertainty, upscaling, handover & simulator decks, conformal ML. | Never imports FastAPI routes or frontend code; exposed lazily via PEP 562 `__getattr__` in `quick_pp/__init__.py`. |
| **3. Persistence & Web Backend** | `quick_pp/database/`, `quick_pp/app/backend/` | SQLAlchemy ORM (`models.py`, `objects.py`), versioned Apache Parquet snapshots (`parquet_store.py`), FastAPI routers (`/api/v1/*` and legacy `/quick_pp/*`), tenant RBAC, HTTP mutation audit trail, Redis async jobs, MCP/AI assistant. | Must not duplicate physical constants or bypass `quick_pp.core.units` / `PetrophysicsDomainError`. |
| **4. Interactive Workstation UI** | `quick_pp/app/frontend/` | SvelteKit 5 + TypeScript workbench, reactive `$state` stores, OpenAPI-typed client (`openapi-fetch`), Canvas/SVG log tracks, Plotly crossplots, Admin Console. | Must not duplicate authoritative petrophysics math (preview helpers are locked to `tests/golden/*.json`). |

!!! tip "Why this separation matters"
    Because Layer 1 and Layer 2 have zero web dependencies, a student or researcher can `pip install "quick-pp[core]"` and run every petrophysical calculation in a notebook or batch script—and get the **exact same numbers** produced by the web application.

---

## Local Development vs. Docker Runtime

| Service | Local Dev Port | Docker Internal Port | Entrypoint |
| :--- | :--- | :--- | :--- |
| **SvelteKit Frontend** | `:5173` (dev) / `:5469` (prod) | `qpp-frontend:5469` | `quick_pp frontend --dev` or `npm run dev` |
| **FastAPI Backend** | `:6312` | `qpp-backend:6312` | `quick_pp backend --debug` or `python main.py backend --debug` |
| **Nginx Unified Proxy** | — | `:80` (mapped to host `:8080`) | `quick_pp/app/docker/docker-compose.yaml` |
| **Async Job Worker** | Optional (in-process fallback) | `qpp-worker` | `quick_pp/app/backend/worker.py` |
| **MLflow Tracking UI** | `:5015` | — | `quick_pp mlflow_server` |

In `quick_pp/app/frontend/src/lib/api/client.ts`, `resolveApiBase()` automatically handles both modes:

- When opened directly on port `:5173` or `:5469`, the browser calls `http://<host>:6312`.
- When served behind Nginx (`quick_pp/app/docker/nginx.conf`), the browser uses relative paths (`""`), and Nginx forwards `/api/v1/*`, `/quick_pp/*`, `/docs`, `/redoc`, `/openapi.json`, `/static`, and `/qpp_assistant` to `qpp-backend:6312`.

---

## Cross-Stack Contracts That Keep Everything Aligned

1. **OpenAPI TypeScript Contract Lock (`make sync-api`)**: FastAPI generates the OpenAPI schema; `openapi-typescript` writes `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts`, which `schema.d.ts` and `client.ts` import directly. Renaming or breaking a backend endpoint fails frontend type-checking in CI.
2. **Cross-Language Golden Vectors (`tests/golden/*.json`)**: Any lightweight frontend preview helper (e.g., `rw_arps`, `trajectory`, `geothermal`, `bulk_volumes`, `perm_transform`) is verified against the exact same JSON vectors in both `tests/test_golden_vectors.py` (Python) and `quick_pp/app/frontend/tests/goldenVectors.test.mjs` (Node).
3. **Executable Architecture Guardrails (`tests/test_repository_guardrails.py`)**: Architectural invariants—featherlight `quick_pp/core/`, no `|| 0` null coercion in frontend utils, no `connectgaps: true` on plots, RBAC/audit middleware presence, and legacy route count ratchets—are enforced automatically by `pytest`.

---

## Where to Go Next

- [**Backend Architecture Guide**](backend-guide.md) — FastAPI request lifecycle, `api/v1` vs. legacy `services/`, RBAC, SQL + Parquet storage, and workers.
- [**Frontend Architecture Guide**](frontend-guide.md) — SvelteKit 5 state stores, OpenAPI client, null safety, Canvas/Plotly rendering, and accessibility.
- [**Anatomy of a Feature**](anatomy-of-a-feature.md) — One complete vertical slice (*Depth-Interval Trimming*) traced from pure Python to browser pixels.
- [**Why We Built It This Way (ADRs)**](why-we-built-it-this-way.md) — The engineering trade-offs behind `quick_pp`'s strictest rules.
- [**Student Code Tour**](student-code-tour.md) — A 4-level progressive reading and exercise guide for students learning real-world scientific software engineering.
