# Frontend Architecture Guide

The web workstation lives in `quick_pp/app/frontend/` and is built with **SvelteKit 5 (Svelte 5 runes)**, **TypeScript**, **Tailwind CSS v4**, **`shadcn-svelte` / `bits-ui`**, **Canvas/SVG log tracks**, and **Plotly** crossplots.

---

## Directory Map

```text
quick_pp/app/frontend/
├── package.json                 # Scripts: dev, build, check, test, lint, gen:api
├── src/
│   ├── routes/
│   │   ├── +layout.svelte       # Global app shell, theme/scope attribute (data-scope)
│   │   ├── +page.svelte         # Main workstation entry (Single-Well & Multi-Well workspace)
│   │   ├── layout.css           # Semantic surface & color tokens (chrome vs. canvas hierarchy)
│   │   └── login/+page.svelte   # Authentication screen
│   └── lib/
│       ├── api/
│       │   ├── openapi.generated.d.ts  # Auto-generated from FastAPI OpenAPI (NEVER edit by hand)
│       │   ├── schema.d.ts      # Live-wired contract + VerifiedLegacyPaths compile-time lock
│       │   ├── client.ts        # openapi-fetch client, API_BASE resolution, auth/status hooks
│       │   └── adminClient.ts   # Admin & University Cohort governance API calls
│       ├── state/               # Svelte 5 reactive state stores (*.svelte.ts)
│       │   ├── auth.svelte.ts, demoSession.svelte.ts, status.svelte.ts
│       │   ├── projectData.svelte.ts, projectParams.svelte.ts, wellData.svelte.ts
│       │   ├── workbench.svelte.ts, moduleParams.svelte.ts, depthDisplay.svelte.ts
│       │   └── fpt.svelte.ts, viewportState.svelte.ts
│       ├── components/
│       │   ├── shell/           # TopContextBar, workflow stepper, navigation chrome
│       │   ├── workbench/       # Center-pane canvases (LogTrackCanvas, wellSection/WellSectionCanvas, crossplots, modals)
│       │   ├── modules/         # Left-pane workflow inspectors (InspectorQaqc, DepthIntervalTrimPanel, MultiWell*, ...)
│       │   ├── admin/           # Admin & cohort governance views
│       │   └── ui/              # Reusable shadcn-svelte / bits-ui primitives
│       └── utils/               # Pure TypeScript helpers (unit-tested with node --test)
│           ├── numericGuards.ts # Null/NaN-safe guards (NEVER coerce null -> 0)
│           ├── curveDecimation.ts, depthIntervalUtils.ts, depthUnits.ts
│           ├── scrollAffordance.ts  # Edge-fade & overflow scroll cues
│           └── ... (lightweight parity helpers locked to tests/golden/*.json)
└── tests/                       # 60+ Node native test suites (*.test.mjs)
    └── goldenVectors.test.mjs   # Verifies TS math helpers against shared tests/golden/*.json
```

---

## State Management (Svelte 5 Runes)

Shared reactive state lives in `src/lib/state/*.svelte.ts` using Svelte 5 runes (`$state`, `$derived`, `$effect`):

```mermaid
flowchart TB
    API["src/lib/api/client.ts<br/>(openapi-fetch + auth headers)"]
    State["src/lib/state/*.svelte.ts<br/>(projectData, wellData, workbench,<br/>depthDisplay, moduleParams)"]
    Inspector["components/modules/Inspector*.svelte<br/>(left parameter pane)"]
    Canvas["components/workbench/*Canvas.svelte<br/>(center log tracks & crossplots)"]
    Utils["src/lib/utils/*.ts<br/>(pure TS helpers + numericGuards)"]

    API <--> State
    State <--> Inspector
    State --> Canvas
    Inspector --> Utils
    Canvas --> Utils
```

- **Keep domain calculations out of `.svelte` markup**: Put pure data transformations, unit conversions, and preview math into `src/lib/utils/*.ts` so they can be tested directly under `node --test` without needing a DOM.
- **Canonical internal units**: Depths in state and utilities are stored in **canonical metres (`m`)** and converted to/from user display units (`m` or `ft`) via `src/lib/utils/depthUnits.ts` and `depthDisplay.svelte.ts`.

---

## Contract-First API Layer (`make sync-api`)

`quick_pp` locks frontend API calls to the backend's OpenAPI specification:

1. FastAPI exposes its route and Pydantic schema definitions.
2. Running `python scripts/qpp_dev.py sync-api` (or `make sync-api`) generates `src/lib/api/openapi.generated.d.ts`.
3. `src/lib/api/schema.d.ts` imports `GeneratedPaths` from `openapi.generated.d.ts` and compile-time checks `LegacyNarrowedPaths` against it.
4. `src/lib/api/client.ts` wraps `openapi-fetch`, resolves `API_BASE` automatically (direct `:6312` in dev vs. relative paths behind Nginx), injects JWT / `X-Demo-Session-Id` headers, and surfaces progress/error notifications through `status.svelte.ts`.

If a backend endpoint is renamed or changes its request/response fields without updating the frontend, `npm run check` fails immediately.

---

## Null Safety & Python-to-TypeScript Math Parity

Two petrophysical invariants are statically enforced across `src/lib/`:

### 1. Never Coerce Missing Log Values to `0`
In JavaScript, `Number(null)` and `Number("")` evaluate to `0`—which silently corrupts porosity, saturation, and regression averages.

- **Always use** `src/lib/utils/numericGuards.ts` (`isFiniteLogValue`, `toFiniteOrNull`, `filterValidLogValues`, `filterValidLogPairs`).
- **Never write** `Number(x || 0)` or `x || 0` in `src/lib/utils/*.ts` (`tests/test_repository_guardrails.py` fails CI on `|| 0` in utility modules).
- Render missing values clearly as `—` or `N/A` in tables and KPI cards.

### 2. Python Single Source of Truth + Golden Vectors
Authoritative subsurface calculations run in Python. Only lightweight interactive preview helpers (e.g., Arps $R_w$ temperature shift, geothermal profile, minimum-curvature trajectory, empirical $m(\phi)$, bulk volumes, permeability transform preview) live in `src/lib/utils/`.

Every mirrored helper is locked to a deterministic JSON fixture in `tests/golden/*.json` verified by **both**:

- Python: `pytest -q tests/test_golden_vectors.py`
- TypeScript/Node: `npm test` (`quick_pp/app/frontend/tests/goldenVectors.test.mjs`)

---

## Scientific Visualization: Canvas/SVG vs. Plotly

- **Log Tracks & Multi-Well Sections** (`LogTrackCanvas.svelte`, `wellSection/WellSectionCanvas.svelte`): Rendered on HTML5 Canvas (with vector SVG export via `svgCanvasRecorder.ts`) for smooth 60 FPS scrolling across thousands of depth samples, progressive LOD tiering, and crisp lithology/saturation shading.
- **Crossplots, Histograms & QC Charts** (`components/workbench/crossplot/`): Rendered with `plotly.js-dist-min`.
- **Gap Integrity**: `curveDecimation.ts` splits curve segments on nulls and unlogged depth gaps. Setting `connectgaps: true` anywhere in `src/` is forbidden and fails CI (`test_frontend_plots_never_bridge_null_depth_gaps`).

---

## Design System, Overflow Affordances & Accessibility

- **Surface Hierarchy (`src/routes/layout.css`)**: Dark slate global chrome (`TopContextBar.svelte`, `--bg-chrome`), subtle toolbars/steppers (`--bg-subtle`), inspector backdrop (`--bg-inspector`), and pure white (`--bg-surface`) reserved for data canvases, open parameter cards, and editable inputs. Scope-aware accents (`data-scope` in `+layout.svelte`) distinguish Single-Well (blue) from Multi-Well Field (teal).
- **No Silent Clipping (`src/lib/utils/scrollAffordance.ts`)**: Dense inspectors, track strips, and steppers use `use:scrollAffordance` to show edge fades and overflow cues.
- **Zero-Warning TypeScript & WCAG 2.1 AA Gate**:
  ```bash
  cd quick_pp/app/frontend
  npm run check   # runs: svelte-kit sync && svelte-check --tsconfig ./tsconfig.json --fail-on-warnings
  ```
  Both TypeScript diagnostics and Svelte accessibility warnings (`a11y_*`) are hard CI failures. Always use native `<button>`/`<a>` elements, explicit `<label for=...>`, `aria-label` on icon buttons, and Units of Measure on numeric inputs and axes.

---

## Daily Frontend Commands

```bash
cd quick_pp/app/frontend

npm ci            # Install exact lockfile dependencies
npm run dev       # Start Vite dev server on http://localhost:5173
npm test          # Run 60+ pure-TS unit tests + goldenVectors.test.mjs
npm run check     # Zero-warning TypeScript + Svelte a11y verification
npm run build     # Production SSR + client build
```
