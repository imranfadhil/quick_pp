# Why We Built It This Way (Architecture Decisions)

Textbooks rarely show *why* production scientific codebases have strict guardrails. Each decision below documents a real engineering trade-off in `quick_pp`, the bug or scaling wall it prevents, and where it is enforced in the repository.

---

## ADR-1: Missing Petrophysical Values Are Never Coerced to `0`

- **The Problem:** In well logs, `-999.25` or `NaN` means *"tool did not measure here."* In JavaScript, `Number(null)` is `0` and `x || 0` turns missing data into `0.0`. Treating a missing porosity or saturation sample as `0` silently biases net-pay thickness, crossplot regressions, and hydrocarbon pore volume (HCPV).
- **The Decision:**
  - Python preserves `np.nan` everywhere and serializes JSON responses via `quick_pp/app/backend/utils/json_sanitize.py` (`sanitize_json_value`), converting `NaN`/`±Inf` to JSON `null`.
  - TypeScript utility modules use `quick_pp/app/frontend/src/lib/utils/numericGuards.ts` (`toFiniteOrNull`, `isFiniteLogValue`, `filterValidLogPairs`) and render missing values as `—` / `N/A`.
  - Log plots never bridge unlogged depth gaps (`connectgaps: false`, enforced statically).
- **Enforcement:** `tests/test_repository_guardrails.py` fails CI on `|| 0` in frontend utils or `connectgaps: true` anywhere in `src/`.

---

## ADR-2: Featherlight `quick_pp/core/` & Lazy Package Imports (PEP 562)

- **The Problem:** A full petrophysics platform touches Matplotlib, scikit-learn, MLflow, LAS/DLIS parsers, and FastAPI. Importing all of those eagerly on `import quick_pp` adds seconds of startup latency and forces heavy dependencies onto lightweight scripts, workers, and unit tests.
- **The Decision:**
  - `quick_pp/constants.py` and `quick_pp/core/` stay pure Python + NumPy/SciPy—zero web, plotting, or ML imports.
  - `quick_pp/__init__.py` uses PEP 562 module-level `__getattr__` so submodules load lazily only when accessed.
  - Optional dependency extras (`[core]`, `[ml]`, `[app]`, `[all]`) in `pyproject.toml` match these boundaries.
- **Enforcement:** `tests/test_repository_guardrails.py` checks both static AST imports and runtime `sys.modules` cleanliness.

---

## ADR-3: Relational SQL for Metadata + Versioned Apache Parquet for Bulk Curves

- **The Problem:** A single multi-well project can hold millions of floating-point curve samples. Storing raw curve arrays in relational rows or wide JSON blobs makes reads slow, bloats database backups, and makes safe rollback after destructive edits (like depth trimming) painful.
- **The Decision:**
  - Structured relational metadata (users, projects, wells, tops, core plugs, `ParameterSet`, `CalcRun`, `AuditLog`) lives in PostgreSQL/SQLite (`quick_pp/database/models.py`).
  - Bulk numeric curve arrays are snapshotted into zstd-compressed, immutable Apache Parquet files (`v1.parquet`, `v2.parquet`, ...) via `quick_pp/database/parquet_store.py`, supporting atomic write-then-rename, SHA-256 checksums, and selective column pushdown (`columns=["DEPTH", "GR", "RHOB"]`).
- **Trade-off:** Two storage systems to coordinate instead of one—mitigated by deterministic `(project_id, well_id, curve_version)` paths and automatic pre-mutation snapshots.

---

## ADR-4: Python Single Source of Truth + Cross-Language Golden Vectors

- **The Problem:** Interactive UI sliders (like adjusting $R_w$ temperature or inspecting a Pickett line) feel sluggish if every drag event waits for a server round-trip. Yet rewriting petrophysical formulas in TypeScript creates silent formula drift between Python outputs and UI previews.
- **The Decision:**
  - Physical constants live only in `quick_pp/constants.py` (served via `/api/v1/meta/constants`).
  - Authoritative subsurface calculations always execute in Python.
  - Any lightweight preview helper mirrored in `quick_pp/app/frontend/src/lib/utils/` must be locked to shared deterministic JSON fixtures in `tests/golden/*.json`.
- **Enforcement:** Both `tests/test_golden_vectors.py` (`pytest`) and `quick_pp/app/frontend/tests/goldenVectors.test.mjs` (`node --test`) assert numerical agreement against the exact same JSON files.

---

## ADR-5: OpenAPI Contract Lock (`make sync-api`)

- **The Problem:** In full-stack repositories, backend engineers routinely rename a JSON field or change a route path and forget to update the frontend—producing runtime `undefined` bugs that slip past unit tests.
- **The Decision:**
  - FastAPI's OpenAPI schema is the single API contract.
  - `python scripts/qpp_dev.py sync-api` regenerates `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts`, which `schema.d.ts` and `client.ts` import directly.
- **Enforcement:** CI regenerates the schema on backend PRs and fails if `openapi.generated.d.ts` drifts or breaks `npm run check`.

---

## ADR-6: Plain `def` Routes + Redis `qpp-worker` + Isolated Report Process Pool

- **The Problem:** Putting synchronous SQLAlchemy/Pandas/NumPy calls inside FastAPI `async def` handlers blocks the single `asyncio` event loop—freezing the entire backend for 50 concurrent university lab students whenever one student runs a heavy calculation. Meanwhile, Matplotlib is not thread-safe.
- **The Decision:**
  - Synchronous FastAPI endpoints use plain `def` (so FastAPI runs them in its threadpool).
  - Long-running jobs (batch evaluation, ML training, deliverables export, reports) run out-of-process on Redis-backed `qpp-worker` replicas (`quick_pp/app/backend/services/job_manager.py`, `quick_pp/app/backend/worker.py`).
  - CPU-bound Matplotlib/PDF rendering is isolated inside a `spawn` `ProcessPoolExecutor` (`quick_pp/app/backend/services/report_worker.py`).

---

## ADR-7: Executable Guardrails Over Wiki Rules

- **The Problem:** Written style guides and architecture wikis are read once and forgotten during busy sprints—leading to gradual decay (growing monoliths, silent `except` blocks, missing RBAC checks, `test_sprint2.py` filenames, or uncited equations).
- **The Decision:**
  - Every non-negotiable invariant in `AGENTS.md` is backed by a fast automated test in `tests/test_repository_guardrails.py` or `tests/test_petrophysics_provenance_guardrails.py` (including ratchets on legacy `services/` route growth and source-file line counts).
  - Contributors run one fast command (`python scripts/qpp_dev.py check` or `make check`) before opening a PR to get immediate feedback.
