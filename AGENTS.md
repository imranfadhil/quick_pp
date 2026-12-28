# Repository Engineering & Petrophysics Guardrails (`AGENTS.md`)

This file is the authoritative instruction contract for AI coding agents, vibe coders, and human contributors working in `quick_pp`. Every rule below corresponds to a production invariant, an automated CI gate, or a mandatory technical verification standard.

---

## 1. Python Single Source of Truth (SSOT) & Cross-Language Parity
- **Physical constants live ONLY in `quick_pp/constants.py`** (exposed via `GET /quick_pp/meta/constants` and `/api/v1/meta/constants`). Do not hardcode competing physical constants (e.g., matrix densities, geothermal defaults, unit conversion factors) in services or TypeScript.
- **Units of Measure live ONLY in `quick_pp/core/units.py`** (Energistics-aligned UoM registry). Reject unrecognized/incompatible units with `UnrecognizedUnitError` / `UnitConversionError` rather than silently assuming `ft`, `m`, `v/v`, or `%`.
- **Do not duplicate new petrophysics math in TypeScript.** Authoritative subsurface calculations belong in Python. Any lightweight frontend helper that mirrors Python math (e.g., `rw_arps`, `trajectory`, `hc_corr`, `geothermal`, `continuous_m`, `perm_transform`, `bulk_volumes`) MUST be locked to a shared JSON vector in `tests/golden/*.json` verified by BOTH `tests/test_golden_vectors.py` and `quick_pp/app/frontend/tests/goldenVectors.test.mjs`.
- **Never coerce missing/null/NaN petrophysical values to `0`.** In TypeScript, use `quick_pp/app/frontend/src/lib/utils/numericGuards.ts` (`toFiniteNumber` / `toFiniteOrNull`) instead of `Number(x || 0)` or `x || 0`. In Python, preserve `np.nan` and serialize via `quick_pp/app/backend/utils/json_sanitize.py` (`sanitize_json_value`).

---

## 2. Subsurface Physics, Literature Provenance & Data Integrity Non-Negotiables
- **Literature-Backed Formulations Only:** Every petrophysical equation, empirical correlation, saturation-height function, permeability transform, or rock-physics model added or modified in `quick_pp` MUST trace to a verifiable primary publication or formal industry specification (e.g., Archie 1942; Waxman & Smits 1968; Clavier et al. 1984; Thomas & Stieber 1975; Timur 1968; Coates & Dumanoir 1974; Leverett 1941; Brooks & Corey 1964; API RP 40). Never invent undocumented algebraic blends or arbitrary "tuning" multipliers.
- **Mandatory Docstring Provenance (`References:` & `Assumptions:`):** Public calculation functions in `quick_pp/` physics modules (enforced via `tests/test_petrophysics_provenance_guardrails.py` / `tests/test_repository_guardrails.py`) and user-facing report/methodology generators must document in their docstring:
  1. **Primary Citation (`References:`):** Author(s), year, title/venue (or formal standard ID). Never fabricate citations, DOIs, or equation numbers—if an exact bibliographic detail cannot be verified from the repo or provided sources, mark it `[CITATION NEEDED]` (which fails CI merge until resolved) and ask.
  2. **Unit & Variable Basis:** Exact expected units and physical basis for every term (e.g., $\phi$ in `v/v` vs. `%`, $R_w$ at formation temperature $T_f$, $V_{cl}$ dry clay vs. $V_{sh}$ wet shale).
  3. **Validity Envelope (`Assumptions:`):** Lithology, salinity, fluid, or stress assumptions where the correlation breaks down.
- **Thermodynamic & Physical Output Invariants:** Enforce physical bounds explicitly (e.g., $0 \le \phi < 1$, $0 \le V_{sh} \le 1$, $0 \le S_w \le 1$, $k \ge 0$, $\sum V_i = 1$ in multi-mineral/bulk-volume solvers). When noisy logs or uncalibrated endpoints push raw analytical solutions outside physical bounds, preserve diagnostic visibility (or flag out-of-bounds quality) separately from clamped physical outputs rather than silently masking bad matrix/fluid parameters.
- **Nulls & Depth Gaps:** Never interpolate straight lines across unlogged depth gaps or `-999.25` sentinels. Thickness integration (`ressum.py`, `upscaling.py`) must cap step thickness (`<= 1.5 * median_step`) and preserve `VALID_H` so HCPV is conserved. Frontend plotting (`curveDecimation.ts`) must split segments on nulls/gaps (`connectgaps: false`).
- **Elevation Datum (`TVDSS`):** Fluid pressure / gradient / FWL calculations (`fpt.py`) and overburden integration (`geomechanics.py`) require an explicit KB/DFE elevation datum (plus `water_depth_m` / `air_gap_m` offshore). Never substitute MD for TVDSS silently.
- **Core Analysis & Depth Alignment:** Guard core tie-points against depth inversions (`DepthInversionError`) and excessive stretch/squeeze (`depth_alignment.py`). Enforce API RP 40 stress/permeability basis homogeneity (`InvalidCoreBasisError` / `MixedCoreBasisError`) — never silently mix ambient air permeability with NOBP Klinkenberg permeability.
- **Uncertainty & Volumetrics:** Preserve parameter correlation (e.g., negative $\phi$–$S_w$ rank correlation via Iman-Conover in `uncertainty.py`) and distinguish oil STOIIP (`MMbbl`) vs gas GIIP (`Bscf`).
- **Simulator Deliverables (`GATE-11`):** Every Eclipse/CMG ASCII table (`SWOF`, `SGOF`, `JFUNC`) must pass `validate_simulator_deck_ascii(...)` (`quick_pp/deliverables/validators.py`) post-formatting for strict monotonicity, endpoint bounds, and no duplicate knots.
- **Multi-Well ML:** Multi-well training and conformal calibration (`train_pipeline.py`, `rock_type.py`) must use blind-well `GroupKFold` (`build_blind_well_groups`), never random row splits across wells.

---

## 3. Architecture, Security & API Contracts
- **Modular v1 Routers (Legacy Ratchet Enforced):** Add new backend endpoints under `quick_pp/app/backend/api/v1/routers/` (registered in `api/v1/routers/__init__.py`) rather than growing monolithic `services/*.py` files. CI ratchets both route count and silent exception swallows in `services/`.
- **Router-Level Tenant RBAC & IDOR Protection:** Every project- or well-scoped route under `api/v1/routers/` MUST use FastAPI dependencies from `quick_pp/app/backend/api/v1/deps.py` (`require_project_role`, `require_well_read_access`, `require_well_write_access`). Never trust raw `well_id`/`well_name` without verifying project ownership.
- **Structured RFC 7807 Errors:** Do not swallow failures with bare `except:` or broad `except Exception: pass`. Raise typed subclasses of `PetrophysicsDomainError` (`quick_pp/core/errors.py`) so FastAPI returns machine-readable `application/problem+json`.
- **Keep `quick_pp/core/` & `quick_pp/__init__.py` Featherlight:**
  - `quick_pp/core/` must NEVER import `matplotlib`, `mlflow`, `fastapi`, `welly`, `lasio`, `dlisio`, or `scikit-learn`.
  - Keep `quick_pp/__init__.py` lazy (PEP 562 `__getattr__`); do not re-introduce eager heavy imports at package top level (enforced both statically and at runtime).
- **Safe ML Model Loading:** Never call `pickle.load`, `pickle.loads`, `joblib.load`, or `cloudpickle.load` in `quick_pp/app/backend/fastapi_mlflow/`. All MLflow URIs and artifacts must pass `safe_loader.py` allowlist and extension checks.
- **Multi-User Concurrency & Event-Loop Hygiene:**
  - Use plain `def` (not `async def`) for FastAPI route handlers that execute synchronous SQLAlchemy (`get_db()`), Pandas/NumPy, or disk/Parquet I/O so requests run in FastAPI's threadpool instead of stalling the event loop for concurrent users.
  - Keep HTTP handlers multi-worker safe: never store cross-request user, preview, or job state in process-local Python globals (use PostgreSQL or Redis), and explicitly bound any per-worker in-memory cache.
  - Offload heavy multi-second workloads (exports, ML training, multi-well batch compute, FDP/CPI reports) through the Redis-backed `AsyncJobManager` (`quick_pp/app/backend/services/job_manager.py` + `qpp-worker`) and CPU-bound Matplotlib/PDF rendering via `quick_pp/app/backend/services/report_worker.py` (`async_run_in_report_pool`).
- **Bulk Curve Storage & Payload Budgets:** Use `quick_pp/database/parquet_store.py` (`ParquetCurveStore`) for versioned columnar snapshots with selective column pushdown (`columns=[...]`) instead of reading full wide well tables, and decimate/window log-plot payloads (`curveDecimation.ts`) rather than shipping raw unwindowed curve arrays on every request.
- **Provenance, Lineage & Mutation Auditability:**
  - Keep `ParameterSet` append-only, stamp `CalcRun` IDs on derived curves, and mark downstream curves stale via `quick_pp/core/lineage_dag.py`. AI/MCP mutations must remain preview-first and require explicit confirmation.
  - All HTTP API mutations (`POST`/`PUT`/`PATCH`/`DELETE` under `/api/v1/` and `/quick_pp/`) are automatically correlated with `X-Request-Id` and recorded to `audit_log` by `quick_pp/app/backend/api/v1/audit.py` (`mutation_audit_middleware`). Never disable or bypass this middleware.
- **Docker / Nginx Proxy Paths:** `quick_pp/app/docker/nginx.conf` proxies both `/quick_pp` and `/api/v1`. Ensure any new route prefix is consistent with `nginx.conf` and `client.ts`.
- **Backward Compatibility:** Preserve compatibility for persisted project data (DB schema migrations, `ParquetCurveStore` snapshots) and existing `/api/v1/` contracts unless a breaking change is explicitly requested.

---

## 4. OpenAPI Contract Lock
`quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts` is live-wired into `src/lib/api/schema.d.ts` (including a compile-time `VerifiedLegacyPaths` subset assertion) and `src/lib/api/client.ts`. Whenever you add, rename, or modify any FastAPI route or Pydantic request/response schema, regenerate the frontend TypeScript contract and commit the update with one command:

```bash
make sync-api   # cross-platform: python scripts/qpp_dev.py sync-api
```

CI (`openapi-contract` and `frontend` jobs, path-filtered to backend/API PRs) fails if `openapi.generated.d.ts` drifts or breaks frontend type-checking.

---

## 5. UI/UX, Accessibility & Visualization Standards
- **Zero-Warning Svelte & A11y Gate:** `npm run check` runs `svelte-check --fail-on-warnings`, turning all TypeScript diagnostics and Svelte accessibility warnings (`a11y_*`) into hard CI failures.
- **Keyboard & Semantic Accessibility (WCAG 2.1 AA):** Use native `<button>`/`<a>` elements (not clickable `<div>`s without keyboard handlers and roles), associate `<label for=...>` with form inputs, add `aria-label` on icon-only controls, and preserve visible focus states.
- **Scientific Clarity & Units:** Display explicit Units of Measure (aligned with `quick_pp/core/units.py`) on every numeric input, KPI card, table column, and plot axis. Render missing/null values clearly (`—` / `N/A`) rather than `0`, and never set `connectgaps: true` on log plots (statically enforced).
- **Transparent State & Provenance:** Clearly surface loading, empty, stale-lineage, QC gate status, model citation/basis metadata, and RFC 7807 remediation messages. Require explicit confirmation before destructive deletes, manual overrides, or AI/MCP writes.
- **Design System & Surface Hierarchy:** Reuse `shadcn-svelte` / `bits-ui` primitives under `quick_pp/app/frontend/src/lib/components/ui/` and the semantic shade ladder in `quick_pp/app/frontend/src/routes/layout.css`:
  - **Chrome vs. Canvas Separation:** Keep the global app bar (`TopContextBar.svelte`) on dark slate chrome (`--bg-chrome` / `--bg-chrome-elevated` with `--text-chrome`, resetting popovers/menus to `--bg-surface` and `--text-primary`), the workflow stepper and pane toolbars on `--bg-subtle`, the left parameter inspector backdrop on `--bg-inspector`, and reserve pure white (`--bg-surface`) strictly for data canvases (log tracks, crossplots, data grids), open parameter cards, and editable form inputs. Use `--border-strong` for pane dividers, inputs, and sticky bars; keep `--border-hairline` for internal row dividers.
  - **Scope & Workflow Flow Distinction:** Use scope-aware accents (`--scope-accent`: blue `--accent-primary` for Single-Well, teal `--accent-multi` for Multi-Well Field via `data-scope` in `+layout.svelte`), directional workflow connectors, explicit step states (active, done, stale), and active left-accent bars on open `ParameterSection` accordions.
  - **Scroll & Overflow Affordances:** Never let dense scrollable panes, horizontal track strips, or steppers clip silently. Use `quick_pp/app/frontend/src/lib/utils/scrollAffordance.ts` (`use:scrollAffordance`) to surface edge-fade shadows and clickable overflow cues ("More options ↓", "More tracks →", stepper chevrons) alongside high-contrast scrollbars.
  - **Colorblind-Safe Data Encoding:** Pair color encodings on plots with secondary visual cues (line style, markers, hover readouts) for colorblind legibility.

---

## 6. Testing & Code Hygiene Rules
- **Domain-named tests ONLY:** Never name test files, functions, or docstrings with `sprint*`, `phase*`, or `step*` milestone prefixes (e.g., use `test_units_and_las_hygiene.py`, never `test_sprint2.py`). Both filenames and function names are statically enforced by `tests/test_repository_guardrails.py`.
- **Analytical & Boundary-Condition Benchmarks:** Unit tests for new or modified petrophysics math must verify against published worked examples, limiting analytical cases (e.g., $V_{sh} \to 0$ reducing shaly-sand $S_w$ to clean-sand Archie; $S_w = 1.0$ in 100% wet rock when $R_t = R_o$; `NaN` propagation), and dimensional consistency—not just snapshot regression against the agent's own output.
- **Ruff & Security Lint Clean:** Zero unused imports (`F401`), unused locals (`F841`), redundant `sorted(list(...))` (`C414`), or Bandit/security findings (`--select S`) in `quick_pp/core/`, `quick_pp/constants.py`, `quick_pp/app/backend/api/v1/`, `quick_pp/app/backend/fastapi_mlflow/`, `json_sanitize.py`, and `parquet_store.py`.
- **Verification honesty:** Never claim tests, checks, or standard compliance passed without actually running/verifying them; explicitly report anything skipped or blocked.
- **Required verification before finishing any code change:**
  ```bash
  # Fast one-command guardrail check (Ruff + security + guardrails + Svelte zero-warning/a11y)
  make check          # Windows / no-make: python scripts/qpp_dev.py check

  # Auto-fix Ruff lint issues (add --sync-api when backend routes/schemas changed)
  make fix            # Windows / no-make: python scripts/qpp_dev.py fix

  # Fast parity suite (guardrails + golden vectors + frontend unit tests)
  make test-fast      # Windows / no-make: python scripts/qpp_dev.py test-fast

  # Full CI parity suite (all backend pytest + OpenAPI sync + frontend test/check/build)
  make test           # Windows / no-make: python scripts/qpp_dev.py test
  ```

---

## 7. Engineering Judgment & Critical Evaluation
- **Evaluate against named standards and primary literature, not hype:** Check non-trivial changes for material gaps against formal standards (CWLS LAS 2.0/3.0, Energistics UoM/WITSML, API RP 40, SPE-PRMS, RFC 7807, OWASP, WCAG 2.1 AA) and foundational petrophysical literature (SPWLA / SPE / *Petrophysics* / *Geophysics*) — only where relevant to the task.
- **Distinguish formal standards from established methods:** Do not label an empirical correlation or interpretation workflow an "industry standard" unless citing an actual standards body specification. Refer to peer-reviewed formulations and field heuristics accurately as *established methods*, *published correlations*, or *industry best practices*, stating any simplifying assumptions openly.
- **Be candid, not agreeable:** Do not over-boost or rubber-stamp proposals. If an idea conflicts with subsurface physics, violates a correlation's validity envelope, adds unjustified complexity, or solves the wrong problem, say so directly with the trade-off and a simpler alternative.
- **Gate scope pragmatically:** Include correctness, physics, and security fixes in-scope. Report optional or future improvements concisely as follow-ups rather than silently expanding the diff.
- **Ask instead of guessing on ambiguous inputs:** When a required petrophysical input, datum, citation, or standard basis is missing or ambiguous, stop and ask (or raise a typed domain error) rather than inventing a convenient default.
- **Minimal-diff discipline:** Avoid drive-by refactors, speculative wrappers, or unrelated edits to legacy `services/*.py` files.
- **Module & Component Size Discipline:** Keep new Python modules, Svelte components, and TypeScript files cohesive and under **2,500 lines** (excluding generated contracts like `openapi.generated.d.ts`). When adding a new plot type, inspector section, report builder, or compute mode to an existing file that already exceeds **3,000 lines**, extract it into a sibling submodule or helper rather than appending inline (enforced by a new-file cap and grandfathered high-water-mark ratchet in `tests/test_repository_guardrails.py`).
- **Prefer evidence over opinion:** Back critiques and gap claims with code paths, test results, measurements, primary citations, or specific standard clauses; distinguish hard defects from judgment calls.