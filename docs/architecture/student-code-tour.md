# Student Code Tour: From Script to Full-Stack Platform

Most engineering and geoscience programming courses stop at standalone scripts or isolated Jupyter notebooks. `quick_pp` is an open-source codebase where you can study **how real scientific software evolves from a single textbook equation into a tested, multi-user web platform**.

!!! note "Who this tour is for"
    This guide is designed for **petrophysics/geoscience/engineering students** who know basic Python and want to understand software engineering, and **intermediate CS/SE students** studying how domain-heavy full-stack apps are structured. If you are completely new to Python syntax, start with the [Visual Tutorials (Notebooks)](../tutorials/index.md) (`01`–`03` series) before diving into the web stack.

---

## Prerequisites: Get Your Local Environment Running

Follow [Contributing](../community/contributing.md) to set up Python 3.11+ (`uv`) and Node.js, then confirm your test tools work:

```bash
# Fast sanity check: Ruff lint + security + repository guardrails + Svelte type/a11y check
python scripts/qpp_dev.py check

# Fast parity suite: guardrails + Python/TS golden vectors + frontend unit tests
python scripts/qpp_dev.py test-fast
```

---

## Level 1 — Pure Python & Subsurface Math

**Goal:** See how physical constants and textbook equations become clean, vectorized, citation-backed Python functions.

**Read these files in order:**

1. `quick_pp/constants.py` — Single Source of Truth for physical constants (matrix densities, geothermal defaults, unit factors).
2. `quick_pp/porosity.py` — Clean NumPy functions with Google docstrings, `References:`, `Assumptions:`, and physical bounds.
3. `notebooks/01_1_volve_data_loading.ipynb` & `notebooks/03_2_clastic_sand_silt_clay.ipynb` — See how the same functions are called in an interactive evaluation.

**Hands-on exercise:**

- Run one module's tests:
  ```bash
  pytest -q tests/test_porosity_nmr_trend_shale_density.py tests/test_saturation_core_physics.py
  ```
- Pick an equation in `quick_pp/porosity.py` or `quick_pp/saturation.py` and verify two limiting analytical cases in a Python REPL:
  1. What happens when inputs contain `np.nan`? (It should propagate `NaN`, never become `0`.)
  2. What happens at physical boundaries (e.g., $V_{sh} \to 0$ reducing shaly-sand $S_w$ to clean-sand Archie, or $\rho_b = \rho_{ma}$ giving $\phi_D = 0$)?

---

## Level 2 — Defensive Scientific Engineering & Cross-Language Parity

**Goal:** Learn how production scientific software prevents silent unit bugs, bad data, and Python-vs-JavaScript drift.

**Read these files in order:**

1. `quick_pp/core/units.py` — Energistics-aligned Units of Measure registry (`UnrecognizedUnitError` instead of silently guessing `ft` vs. `m`).
2. `quick_pp/core/errors.py` — Typed RFC 7807 `PetrophysicsDomainError` hierarchy.
3. `tests/golden/rw_arps.json` — A language-neutral JSON test vector.
4. `tests/test_golden_vectors.py` and `quick_pp/app/frontend/tests/goldenVectors.test.mjs` — Notice how both Python (`pytest`) and JavaScript (`node --test`) assert against the exact same fixture!

**Hands-on exercise:**

- Run both sides of the golden parity suite and watch them validate the same JSON fixtures:
  ```bash
  pytest -q tests/test_golden_vectors.py
  node --test quick_pp/app/frontend/tests/goldenVectors.test.mjs
  ```
- Inspect `tests/test_repository_guardrails.py` to see how architectural rules (like keeping `quick_pp/core/` free of FastAPI/Matplotlib) are turned into automated unit tests.

---

## Level 3 — Backend API, Security & Contracts

**Goal:** See how pure Python physics gets wrapped in a safe, auditable HTTP API.

**Read these files in order:**

1. [Backend Architecture Guide](backend-guide.md) — Understand the request lifecycle and `api/v1` vs. legacy `services/`.
2. `quick_pp/app/backend/api/v1/deps.py` — How router-level RBAC and well-ownership checks prevent cross-project IDOR bugs.
3. `quick_pp/app/backend/api/v1/routers/kh_parity.py` — A compact, clean v1 compute router (~186 lines).
4. `quick_pp/app/backend/api/v1/routers/wells.py` — A well-scoped router combining Parquet snapshots and dry-run/apply depth trimming.

**Hands-on exercise:**

1. Start the backend locally with auto-reload:
   ```bash
   python main.py backend --debug
   ```
2. Open `http://localhost:6312/docs` in your browser and inspect the Pydantic schemas for `/api/v1/wells/...` and `/api/v1/qaqc/...`.
3. Run the depth-interval API tests offline:
   ```bash
   pytest -q tests/test_depth_interval_trim_and_shift.py
   ```
4. Run `python scripts/qpp_dev.py sync-api` and `git status` to see how the OpenAPI contract generator keeps the frontend types in sync.

---

## Level 4 — Frontend Engineering & Scientific Visualization

**Goal:** Understand reactive Svelte 5 state, null-safe TypeScript utilities, and accessible scientific UI design.

**Read these files in order:**

1. [Frontend Architecture Guide](frontend-guide.md) & [Anatomy of a Feature](anatomy-of-a-feature.md).
2. `quick_pp/app/frontend/src/lib/utils/numericGuards.ts` — 63 lines showing why defensive numeric guards matter in JavaScript.
3. `quick_pp/app/frontend/src/lib/utils/depthIntervalUtils.ts` + `quick_pp/app/frontend/tests/depthIntervalUtils.test.mjs` — Pure TypeScript logic paired with fast Node tests.
4. `quick_pp/app/frontend/src/lib/components/modules/DepthIntervalTrimPanel.svelte` — Svelte 5 `$props`, `$state`, `$effect`, unit conversion (`m ↔ ft`), and preview-then-confirm UX.

**Hands-on exercise:**

```bash
cd quick_pp/app/frontend
npm test        # Run all frontend unit + golden parity tests
npm run check   # Verify zero TypeScript and Svelte a11y warnings
npm run dev     # Launch interactive UI at http://localhost:5173
```

---

## For Instructors & University Labs

`quick_pp` was built with petrophysics education in mind (see Fadhil, 2025, *Petrophysics* 66(5), 807–838, in [Citation & Publications](../community/citation.md)), and includes multi-tenant cohort provisioning in `quick_pp/app/backend/api/v1/routers/admin_cohorts.py` plus sizing guidance for 50+ concurrent students in `deploy/README.md`.

Great scoped assignment or starter-PR ideas mapped to the 4 levels:

- **Level 1:** Add a published worked-example or limiting-case benchmark test to `tests/` for an existing petrophysical correlation.
- **Level 2:** Add a new unit conversion edge case to `tests/test_units_and_las_hygiene.py` or a cross-language golden vector to `tests/golden/`.
- **Level 3:** Add a read-only diagnostic endpoint under `quick_pp/app/backend/api/v1/routers/` with Pydantic models, `Depends(require_project_role("viewer"))`, and `make sync-api`.
- **Level 4:** Extract a pure calculation/formatting helper into `src/lib/utils/`, cover it with a `.test.mjs` suite, and verify `npm run check` passes with zero warnings.
