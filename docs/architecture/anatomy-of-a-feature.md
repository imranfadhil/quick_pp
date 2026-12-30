# Anatomy of a Feature: From Core Python to Browser Pixels

The easiest way to understand how `quick_pp` works as a full-stack system is to trace **one real feature** all the way through the codebase.

Below, we follow **Depth-Interval Trimming & Nullification**—the workflow that lets a petrophysicist preview, safely delete or nullify bad log intervals (with an automatic pre-trim Apache Parquet backup), and restore from any snapshot.

---

## End-to-End Flow

```mermaid
sequenceDiagram
    actor U as Petrophysicist / Student
    participant UI as DepthIntervalTrimPanel.svelte
    participant Store as wellData.svelte.ts
    participant API as api/v1/routers/wells.py
    participant Svc as depth_interval_service.py
    participant Core as quick_pp/core/depth_interval.py
    participant StoreIO as SQL + ParquetCurveStore

    U->>UI: Choose mode ("trim_well"), condition ("below"), cutoff & unit (ft/m)
    UI->>UI: computeTrimPreviewBandsM() draws red shaded band on LogTrackCanvas
    U->>UI: Click "Preview Impact"
    UI->>Store: wellData.previewDepthInterval(...)
    Store->>API: POST /api/v1/wells/projects/{pid}/wells/{well}/depth-interval/preview
    API->>Svc: preview_depth_interval(...) [RBAC: require_well_read_access]
    Svc->>Core: resolve_depth_interval_bounds_m() + build_depth_interval_mask()
    Core-->>Svc: Canonical metres + boolean mask (NaN-safe)
    Svc-->>API: Affected curves & sample counts
    API-->>Store: sanitize_json_value(result)
    Store-->>UI: Render dry-run impact table

    U->>UI: Confirm checkbox + click "Apply"
    UI->>Store: wellData.applyDepthInterval(..., confirm=true)
    Store->>API: POST .../depth-interval/apply [RBAC: require_well_write_access]
    API->>Svc: apply_depth_interval(...)
    Svc->>StoreIO: Write immutable vN.parquet backup BEFORE mutating SQL curves
    Svc->>StoreIO: Trim/nullify curves + mark downstream lineage stale
    API-->>Store: Updated summary + snapshot version (logged to audit_log)
    Store-->>UI: Reload well curves & refresh snapshots list
```

---

## Layer 1 — Pure Core Logic (`quick_pp/core/depth_interval.py`)

Everything starts in a featherlight Python module that imports **only NumPy, stdlib, and `quick_pp.core`**:

- `resolve_depth_interval_bounds_m(...)` converts user-supplied bounds (`m`, `ft`, etc.) to canonical metres via `quick_pp/core/units.py` (`convert_values_to_canonical`). An unknown unit raises `UnitConversionError` (a `PetrophysicsDomainError` subclass)—never silently assuming metres or feet.
- `build_depth_interval_mask(depths_m, condition, top_m, bottom_m, inclusive=...)` returns a vectorized NumPy boolean mask where `NaN` depths are always `False`.
- `gap_safe_depth_shift(...)` and `detect_stray_depth_islands(...)` ensure curves are never linearly interpolated across unlogged depth gaps.

**Why here?** Any script, notebook, or test can call these functions without starting FastAPI or a database.

---

## Layer 2 — Service & Safe Persistence (`quick_pp/app/backend/api/v1/depth_interval_service.py`)

The service layer orchestrates database reads/writes while delegating math and unit validation to Layer 1:

1. **`preview_depth_interval(...)`**: Non-destructive dry run—computes affected sample counts, curves, and depth bounds without touching the database.
2. **`apply_depth_interval(...)`**:
   - Enforces `confirm=True` before mutating data.
   - Protects index columns (`PROTECTED_COLUMNS = {"DEPTH", "DEPT", "WELL_NAME", "ZONES", "TOP_NAME"}`).
   - Writes an atomic, zstd-compressed, versioned backup via `quick_pp/database/parquet_store.py` (`ParquetCurveStore.write_well_curves`) **before** deleting or nullifying SQL rows.
   - Updates curve provenance and marks downstream derived curves stale (`_sync_well_curve_provenance_and_staleness`).
3. **`list_depth_snapshots(...)` & `restore_depth_snapshot(...)`**: Allows one-click rollback to any recorded Parquet snapshot version.

---

## Layer 3 — Modular FastAPI Router (`quick_pp/app/backend/api/v1/routers/wells.py`)

The HTTP router stays thin and declarative:

- **Explicit Pydantic schemas**: `DepthIntervalPreviewRequest`, `DepthIntervalApplyRequest`, and `DepthSnapshotRestoreRequest` validate types, enums (`Literal["nullify_curves", "trim_well"]`), and field descriptions (which flow directly into Swagger `/docs` and generated TypeScript types).
- **Declarative RBAC & IDOR protection**:
  - Read-only routes (`preview`, `snapshots`) use `ctx: AuthorizedWellContext = Depends(require_well_read_access)`.
  - Mutating routes (`apply`, `restore`) use `ctx: AuthorizedWellContext = Depends(require_well_write_access)`.
- **Plain `def` handlers**: Run in FastAPI's threadpool so SQLAlchemy/Parquet I/O never stalls the event loop.
- **NaN-safe output**: Every return payload passes through `sanitize_json_value(...)`.
- **Automatic audit trail**: `mutation_audit_middleware` in `quick_pp/app/backend/api/v1/audit.py` automatically records `apply` and `restore` calls to `audit_log` with `X-Request-Id`.
- **Registration**: `wells_v1_router` is mounted under `/api/v1` via `quick_pp/app/backend/api/v1/routers/__init__.py`.

---

## Layer 4 — OpenAPI Contract Sync

Whenever a route or Pydantic model in `wells.py` changes, we run:

```bash
python scripts/qpp_dev.py sync-api   # or: make sync-api
```

This regenerates `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts`, keeping the backend and frontend request/response contracts locked at compile time.

---

## Layer 5 — Frontend State, Pure Utils & Svelte 5 UI

The frontend mirrors the backend's clean separation of concerns:

1. **Pure Utilities (`quick_pp/app/frontend/src/lib/utils/depthIntervalUtils.ts`)**:
   - `computeTrimPreviewBandsM(...)` computes the exact metre depth bands to highlight on the log plot *before* calling the server.
   - Uses `toFiniteOrNull` from `quick_pp/app/frontend/src/lib/utils/numericGuards.ts` so blank inputs never silently turn into `0 m`.
2. **Reactive State Store (`quick_pp/app/frontend/src/lib/state/wellData.svelte.ts`)**:
   - Exposes `previewDepthInterval(...)`, `applyDepthInterval(...)`, and `restoreDepthSnapshot(...)` calling `/api/v1/wells/projects/{pid}/wells/{wid}/depth-interval/*` through `src/lib/api/client.ts`.
   - Reloads the well's curves and refreshes UI state once an `apply` or `restore` completes.
3. **Inspector UI (`quick_pp/app/frontend/src/lib/components/modules/DepthIntervalTrimPanel.svelte`)**:
   - Uses Svelte 5 `$state` for form fields and `$effect` to convert displayed cutoffs cleanly whenever the user toggles `m ↔ ft` in `depthDisplay.svelte.ts`.
   - Enforces a **two-step preview → explicit confirmation** UX before destructive edits, and displays a snapshot history list for one-click restore.

---

## Layer 6 — Multi-Layer Verification

Every layer has its own fast, offline test suite:

| Layer | Test File | What It Verifies |
| :--- | :--- | :--- |
| **Core + Backend API** | `tests/test_depth_interval_trim_and_shift.py` | Unit conversions, `NaN` mask safety, gap-safe shifting, RBAC enforcement, Parquet snapshot creation & full restore round-trip. |
| **Frontend Pure Utils** | `quick_pp/app/frontend/tests/depthIntervalUtils.test.mjs` | Preview band math, stray-island detection, gap-safe shift client helper. |
| **TypeScript + A11y** | `npm run check` (in `quick_pp/app/frontend`) | OpenAPI contract compatibility, TypeScript strictness, zero Svelte `a11y_*` warnings. |
| **Repo Invariants** | `tests/test_repository_guardrails.py` | Featherlight `quick_pp/core/`, no `|| 0` null coercion, audit middleware wiring, file size limits. |

---

## Replicating This Pattern for Your Own Feature

When adding any new capability to `quick_pp`, follow the exact same order:

1. **Core math first** (`quick_pp/`) + analytical/boundary unit tests (`tests/`).
2. **Golden vector** (`tests/golden/*.json`) *only* if the frontend needs a live preview helper.
3. **v1 FastAPI router** (`quick_pp/app/backend/api/v1/routers/`) with Pydantic schemas, `deps.py` RBAC, and `sanitize_json_value`.
4. **Sync API types** (`python scripts/qpp_dev.py sync-api`).
5. **Pure TS util + state method + Svelte component** (`src/lib/utils/`, `src/lib/state/`, `src/lib/components/`).
6. **Verify end-to-end** (`python scripts/qpp_dev.py check` and `python scripts/qpp_dev.py test-fast`).
