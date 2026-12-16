# Repository Engineering & Petrophysics Guardrails (`AGENTS.md`)

This file is the authoritative instruction contract for AI coding agents, vibe coders, and human contributors working in `quick_pp`. Every rule below corresponds to a production invariant and/or an automated CI gate.

---

## 1. Python Single Source of Truth (SSOT) & Cross-Language Parity
- **Physical constants live ONLY in `quick_pp/constants.py`** (exposed via `GET /quick_pp/meta/constants` and `/api/v1/meta/constants`). Do not hardcode competing physical constants (e.g., matrix densities, geothermal defaults, unit conversion factors) in services or TypeScript.
- **Units of Measure live ONLY in `quick_pp/core/units.py`** (Energistics-aligned UoM registry). Reject unrecognized/incompatible units with `UnrecognizedUnitError` / `UnitConversionError` rather than silently assuming `ft`, `m`, `v/v`, or `%`.
- **Do not duplicate new petrophysics math in TypeScript.** Authoritative subsurface calculations belong in Python. Any lightweight frontend helper that mirrors Python math (e.g., `rw_arps`, `trajectory`, `hc_corr`, `geothermal`, `continuous_m`, `perm_transform`, `bulk_volumes`) MUST be locked to a shared JSON vector in `tests/golden/*.json` verified by BOTH `tests/test_golden_vectors.py` and `quick_pp/app/frontend/tests/goldenVectors.test.mjs`.
- **Never coerce missing/null/NaN petrophysical values to `0`.** In TypeScript, use `quick_pp/app/frontend/src/lib/utils/numericGuards.ts` (`toFiniteNumber` / `toFiniteOrNull`) instead of `Number(x || 0)` or `x || 0`. In Python, preserve `np.nan` and serialize via `quick_pp/app/backend/utils/json_sanitize.py` (`sanitize_json_value`).

---

## 2. Subsurface Physics & Data Integrity Non-Negotiables
- **Nulls & Depth Gaps:** Never interpolate straight lines across unlogged depth gaps or `-999.25` sentinels. Thickness integration (`ressum.py`, `upscaling.py`) must cap step thickness (`<= 1.5 * median_step`) and preserve `VALID_H` so HCPV is conserved. Frontend plotting (`curveDecimation.ts`) must split segments on nulls/gaps (`connectgaps: false`).
- **Elevation Datum (`TVDSS`):** Fluid pressure / gradient / FWL calculations (`fpt.py`) and overburden integration (`geomechanics.py`) require an explicit KB/DFE elevation datum (plus `water_depth_m` / `air_gap_m` offshore). Never substitute MD for TVDSS silently.
- **Core Analysis & Depth Alignment:** Guard core tie-points against depth inversions (`DepthInversionError`) and excessive stretch/squeeze (`depth_alignment.py`). Enforce API RP 40 stress/permeability basis homogeneity (`InvalidCoreBasisError` / `MixedCoreBasisError`) — never silently mix ambient air permeability with NOBP Klinkenberg permeability.
- **Uncertainty & Volumetrics:** Preserve parameter correlation (e.g., negative $\phi$–$S_w$ rank correlation via Iman-Conover in `uncertainty.py`) and distinguish oil STOIIP (`MMbbl`) vs gas GIIP (`Bscf`).
- **Simulator Deliverables (`GATE-11`):** Every Eclipse/CMG ASCII table (`SWOF`, `SGOF`, `JFUNC`) must pass `validate_simulator_deck_ascii(...)` post-formatting for strict monotonicity, endpoint bounds, and no duplicate knots.
- **Multi-Well ML:** Multi-well training and conformal calibration (`train_pipeline.py`, `rock_type.py`) must use blind-well `GroupKFold` (`build_blind_well_groups`), never random row splits across wells.

---

## 3. Architecture, Security & API Contracts
- **Modular v1 Routers:** Add new backend endpoints under `quick_pp/app/backend/api/v1/routers/` (registered in `api/v1/routers/__init__.py`) rather than growing monolithic service files.
- **Router-Level Tenant RBAC & IDOR Protection:** Every project- or well-scoped route under `api/v1/routers/` MUST use FastAPI dependencies from `quick_pp/app/backend/api/v1/deps.py` (`require_project_role`, `require_well_read_access`, `require_well_write_access`). Never trust raw `well_id`/`well_name` without verifying project ownership.
- **Structured RFC 7807 Errors:** Do not swallow failures with bare `except:` or broad `except Exception: pass`. Raise typed subclasses of `PetrophysicsDomainError` (`quick_pp/core/errors.py`) so FastAPI returns machine-readable `application/problem+json`.
- **Keep `quick_pp/core/` & `quick_pp/__init__.py` Featherlight:**
  - `quick_pp/core/` must NEVER import `matplotlib`, `mlflow`, `fastapi`, `welly`, `lasio`, `dlisio`, or `scikit-learn`.
  - Keep `quick_pp/__init__.py` lazy (PEP 562 `__getattr__`); do not re-introduce eager heavy imports at package top level.
- **Safe ML Model Loading:** Never call `pickle.load`, `pickle.loads`, `joblib.load`, or `cloudpickle.load` in `quick_pp/app/backend/fastapi_mlflow/`. All MLflow URIs and artifacts must pass `safe_loader.py` allowlist and extension checks.
- **Heavy Report / Matplotlib Rendering:** Offload CPU-bound Matplotlib/PDF generation out of the FastAPI event loop via `quick_pp/app/backend/services/report_worker.py` (`async_run_in_report_pool`).
- **Bulk Curve Storage:** Use `quick_pp/database/parquet_store.py` (`ParquetCurveStore`) for versioned columnar snapshots and selective column pushdown.
- **Provenance & Lineage:** Keep `ParameterSet` append-only, stamp `CalcRun` IDs on derived curves, and mark downstream curves stale via `quick_pp/core/lineage_dag.py`. AI/MCP mutations must remain preview-first and require explicit confirmation.
- **Docker / Nginx Proxy Paths:** `quick_pp/app/docker/nginx.conf` proxies both `/quick_pp` and `/api/v1`. Ensure any new route prefix is consistent with `nginx.conf` and `client.ts`.

---

## 4. OpenAPI Contract Lock
Whenever you add, rename, or modify any FastAPI route or Pydantic request/response schema, regenerate the frontend TypeScript contract and commit the update:

```bash
QPP_DATABASE_URL=sqlite:///:memory: .venv/bin/python scripts/export_openapi.py --output /tmp/quick_pp_openapi.json
npx --prefix quick_pp/app/frontend openapi-typescript /tmp/quick_pp_openapi.json -o quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts
```

CI (`openapi-contract` job) fails if `openapi.generated.d.ts` is out of date.

---

## 5. Testing & Code Hygiene Rules
- **Domain-named tests ONLY:** Never name test files, functions, or docstrings with `sprint*`, `phase*`, or `step*` prefixes (e.g., use `test_units_and_las_hygiene.py`, never `test_sprint2.py`). This is statically enforced by `tests/test_repository_guardrails.py`.
- **Ruff clean:** Zero unused imports (`F401`), unused locals (`F841`), or redundant `sorted(list(...))` (`C414`).
- **Required verification before finishing any task:**
  ```bash
  # 1. Python lint & tests (with in-memory DB + CI Hypothesis profile)
  uvx ruff check quick_pp tests
  QPP_DATABASE_URL=sqlite:///:memory: QPP_HYPOTHESIS_PROFILE=ci pytest -q tests/test_repository_guardrails.py

  # 2. Frontend unit/golden tests, Svelte type-check, and production build (Node 22)
  cd quick_pp/app/frontend
  npm test
  npm run check
  npm run build
  ```
